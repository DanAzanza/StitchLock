"""Pure Qwen3-VL prompt templates, JSON parsing, and defect action inference."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from src.models import (
    CriticIssueType,
    DefectAction,
    DefectTarget,
    NormalizedBox,
    ReferenceType,
    VLMCriticVerdict,
)

LOGGER = logging.getLogger("garment_fix.vlm_parsing")

DEFAULT_INSPECTION_PROMPT = (
    "Compare Image 1 (generated On-Model photo) and Image 2 "
    "(authentic full-garment Product Reference).\n"
    "1. Identify ALL distinct garment defects where a logo, emblem, embroidery, patch, or text "
    "in Image 1 is hallucinated, misspelled, wrong scale, or in the WRONG POSITION compared to "
    "Image 2 (0 if accurate, 1 for an in-place defect, up to 4 separated regions).\n"
    "   - GROUPING RULE: Keep one emblem together with any text/signature directly beneath it "
    "as ONE single defect box. ONLY split into multiple entries in 'defects' when errors sit "
    "on separated parts of the garment.\n"
    "   - MISPLACED LOGO RULE: If a logo/patch on Image 1 sits on the WRONG garment zone compared "
    "to Image 2 (for example, low mid-thigh on Image 1 instead of high near the hip pocket in "
    "Image 2, so the true position in Image 1 is blank fabric), emit TWO SEPARATED defect "
    "entries:\n"
    '     (a) ERASE entry (`"action": "erase"`): model_bbox_2d = tight around the misplaced logo '
    "in Image 1, ref_bbox_2d = empty plain fabric at the matching zone in Image 2, edit_prompt = "
    "'Edit <image1>: Remove and erase the misplaced logo completely, leaving clean seamless "
    "plain garment fabric matching <image2>.'\n"
    '     (b) INSERT entry (`"action": "insert"`): model_bbox_2d = tight box on the EMPTY garment '
    "location in Image 1 corresponding anatomically to where the detail sits in Image 2 "
    "(e.g., upper thigh below pocket), ref_bbox_2d = tight box around the authentic detail in "
    "Image 2, edit_prompt = 'Edit <image1>: Add ONLY the authentic <graphic, colors, count> from "
    "Image 2 onto this spot, matching <image2> in position and size.'\n"
    "2. For each defect entry, provide two INDEPENDENT 2D bounding boxes [xmin, ymin, xmax, ymax] "
    "(scale 0 to 1000):\n"
    "   - model_bbox_2d: TIGHT box enclosing ONLY that defective/target spot in Image 1 "
    "(never touching hands/skin or spanning unrelated intact logos).\n"
    "   - ref_bbox_2d: TIGHT box in Image 2 measured strictly in Image 2's own pixel space.\n"
    '3. For in-place defects (`"action": "replace"`), write ONE direct imperative edit_prompt '
    "starting with 'Replace':\n"
    "'Edit <image1>: Replace <the defective graphic and any text beneath it> with ONLY "
    "<the exact authentic graphic, emblem count, colors, and text from Image 2>, erasing the old "
    "shape completely and matching <image2> in position and size.'\n"
    "IMPORTANT rules for edit_prompt:\n"
    "- NEVER say 'left chest', 'right chest', 'left leg', or 'right thigh' (viewer vs. wearer "
    "perspective swaps sides); refer directly to the visible graphic or garment pocket/seam.\n"
    "- State exact emblem count and clear details matching <image2> directly.\n"
    "Respond ONLY with valid JSON:\n"
    '{"has_defect": true, "defect_summary": "...", "defects": ['
    '{"defect_summary": "...", "action": "replace|erase|insert", '
    '"model_bbox_2d": [xmin, ymin, xmax, ymax], '
    '"ref_bbox_2d": [xmin, ymin, xmax, ymax], '
    '"edit_prompt": "Edit <image1>: Replace ... with ..."}]}'
)

POST_CHECK_PROMPT = (
    "Compare Image 1 (repaired On-Model detail) and Image 2 (authentic Product Reference).\n"
    "Comparison focus: {target_detail}\n"
    "Read ONLY what is currently visible pixel-for-pixel in Image 1 and Image 2; do not assume "
    "any defect unless directly visible right now.\n"
    "Verify STRICTLY whether the repaired garment logo, typography, colors, and emblem shapes "
    "in Image 1 match Image 2 accurately without misspelled letters, extra shapes, or "
    "un-erased remnants.\n"
    'Respond ONLY with valid JSON: {{"passed": true, "reason": "..."}} '
    'or {{"passed": false, "reason": "..."}}'
)

CRITIC_DIAGNOSTIC_PROMPT = (
    "Compare Image 1 (repaired On-Model detail) and Image 2 (authentic Product Reference).\n"
    "Comparison focus: {target_detail}\n"
    "Inspect ONLY what is currently visible pixel-for-pixel in Image 1 and Image 2; do not assume "
    "any prior defect unless still visually present.\n"
    "Diagnose STRICTLY whether the repaired logo, typography, scale, colors, lighting, "
    "and alignment in Image 1 match Image 2 without errors or un-erased remnants.\n"
    "If defective, classify the primary failure into one of: "
    '"typography", "scale", "remnant", "color_lighting", or "alignment", and write a short '
    "actionable corrective_instruction for the next diffusion pass.\n"
    "Respond ONLY with valid JSON:\n"
    '{{"passed": true, "issue_type": "ok", "reason": "...", "corrective_instruction": ""}} '
    "or "
    '{{"passed": false, "issue_type": "typography|scale|remnant|color_lighting|alignment", '
    '"reason": "...", "corrective_instruction": "..."}}'
)

LOGO_POST_CHECK_PROMPT = (
    "Image 1 shows a repaired On-Model garment detail. Image 2 is a standalone digital logo "
    "artwork reference (NOT a garment photo).\n"
    "Comparison focus: {target_detail}\n"
    "Inspect ONLY what is visible right now in Image 1 and Image 2. Verify that the repaired "
    "logo in Image 1 matches the exact brand typography/spelling, emblem shapes, and core colors "
    "from Image 2 without misspelled letters, leftover print remnants, or background rectangles. "
    "Natural matte screen-print fabric texture, cloth folds, 3D perspective foreshortening, and "
    "garment lighting adaptation (without glowing digital effects) are EXPECTED and correct.\n"
    'Respond ONLY with valid JSON: {{"passed": true, "reason": "..."}} '
    'or {{"passed": false, "reason": "..."}}'
)

LOGO_CRITIC_DIAGNOSTIC_PROMPT = (
    "Image 1 shows a repaired On-Model garment detail. Image 2 is a standalone digital logo "
    "artwork reference (NOT a garment photo).\n"
    "Comparison focus: {target_detail}\n"
    "Inspect ONLY what is visible right now in Image 1 and Image 2; do not assume any prior "
    "defect unless still visually present.\n"
    "Evaluate STRICTLY whether the printed/embroidered logo in Image 1 reproduces Image 2's "
    "exact brand spelling/typography, emblem geometry, core colors, clean placement, and leaves "
    "zero un-erased remnants of any old logo.\n"
    "CRITICAL DOMAIN RULE: Because Image 2 is flat digital artwork, matte fabric ink look, "
    "natural garment lighting, cloth folds, perspective curvature, and absence of Image 2's "
    "backdrop card or digital glow are EXPECTED and desirable — do NOT flag matte screen-print "
    "adaptation on cloth as a 'color_lighting' failure.\n"
    "If defective, classify the primary failure into one of: "
    '"typography", "scale", "remnant", "color_lighting", or "alignment", and write a short '
    "actionable corrective_instruction for the next diffusion pass.\n"
    "Respond ONLY with valid JSON:\n"
    '{{"passed": true, "issue_type": "ok", "reason": "...", "corrective_instruction": ""}} '
    "or "
    '{{"passed": false, "issue_type": "typography|scale|remnant|color_lighting|alignment", '
    '"reason": "...", "corrective_instruction": "..."}}'
)


def build_neutral_verification_focus(garment_category: str, target_detail: str) -> str:
    """Return a neutral post-repair focus string without leaking pre-repair defect complaints."""
    cleaned = target_detail.strip()
    lowered = cleaned.lower()
    pre_repair_markers = (
        "hallucinat",
        "misspell",
        "incorrect",
        "wrong",
        "instead of",
        "defective",
        "missing",
        "replace ",
        "erase ",
        "auto-detected",
    )
    if not cleaned or any(marker in lowered for marker in pre_repair_markers):
        category = garment_category.strip() or "garment"
        return f"Repaired {category} logo, emblem, typography, colors, and placement"
    return cleaned


REFERENCE_CLASSIFICATION_PROMPT = (
    "Look at Image 1. Is it a photo of a clothing garment or apparel item "
    "(such as a shirt, hoodie, jacket, sweatshirt, dress, or pants), OR is it a standalone "
    "logo, emblem, badge, or graphic artwork (with no clothing garment visible)?\n"
    'Respond ONLY with valid JSON: {"reference_type": "garment"} or {"reference_type": "logo"}'
)

LOGO_REFERENCE_INSPECTION_PROMPT = (
    "Image 1 is an On-Model garment photo. Image 2 is a standalone replacement LOGO graphic "
    "(the entire foreground graphic in Image 2 is the replacement logo).\n"
    "Locate the ONE primary/main logo, wordmark, or graphic on the main body (back or "
    "chest/front) of the garment in Image 1 that should be replaced by the logo in Image 2.\n"
    "Rules:\n"
    "1. Choose the single most prominent central/primary logo or text graphic on the main body "
    "(back or chest/front) of the garment in Image 1. IGNORE secondary smaller sleeve patches, "
    "shoulder badges, or sleeve stripes unless no main body graphic exists.\n"
    '2. Emit exactly ONE entry in "defects" with "has_defect": true (emit "has_defect": false '
    "ONLY if the exact logo from Image 2 is already accurately printed on Image 1).\n"
    "3. Provide model_bbox_2d [xmin, ymin, xmax, ymax] (scale 0 to 1000): a TIGHT box "
    "enclosing ONLY the existing primary target graphic on the garment in Image 1 so the "
    "replacement stays centered on that exact spot (never include empty side panels, "
    "unrelated sleeve graphics, stripes, hair, or skin).\n"
    "4. Write ONE direct imperative edit_prompt:\n"
    '   "Edit <image1>: Replace ONLY <the target graphic/wordmark on the garment in Image 1> '
    "with the exact <logo text, emblem shapes, and colors from Image 2>, centered at the exact "
    "position of the old graphic and warped in 3D perspective to match the angled surface, "
    "curvature, and foreshortening of the garment back/front (tapering naturally toward the "
    "receding edge), with realistic matte screen-print texture, fabric grain, folds, and "
    "shadows matching the garment's existing prints, keeping any overlapping foreground hood, "
    "collar, hair, or folds cleanly in front of the logo, keeping the garment color and all "
    "other graphics completely unchanged, without copying any background rectangle from "
    '<image2>."\n'
    "Respond ONLY with valid JSON:\n"
    '{"has_defect": true, "defect_summary": "...", "defects": ['
    '{"defect_summary": "...", "action": "replace", "model_bbox_2d": [xmin, ymin, xmax, ymax], '
    '"edit_prompt": "Edit <image1>: Replace ONLY ..."}]}'
)


def infer_defect_action(edit_prompt: str) -> DefectAction:
    """Infer DefectAction when no explicit action field was provided in JSON/manifest."""
    lower = edit_prompt.lower()
    has_erase = any(tok in lower for tok in ("remove", "erase", "delete"))
    has_replace = any(tok in lower for tok in ("replace", "restore", "correct", "fix", "swap"))
    has_insert = any(tok in lower for tok in ("add ", "insert"))
    if has_erase and not has_replace and not has_insert:
        return DefectAction.ERASE
    if has_insert and not has_replace and not has_erase:
        return DefectAction.INSERT
    return DefectAction.REPLACE


def parse_single_defect_action(entry: dict[str, Any], edit_prompt: str) -> DefectAction:
    """Resolve explicit JSON 'action' field if valid, falling back to prompt inference."""
    raw_action = entry.get("action")
    if isinstance(raw_action, str):
        cleaned = raw_action.strip().lower()
        for member in DefectAction:
            if cleaned == member.value:
                return member
    return infer_defect_action(edit_prompt)


def parse_reference_type_json(raw_text: str) -> ReferenceType:
    """Parse standalone-logo vs. full-garment reference classification safely."""
    match = re.search(r"\{.*\}", raw_text.strip(), flags=re.DOTALL)
    if not match:
        LOGGER.warning("Missing JSON in reference classification output: %r", raw_text)
        return ReferenceType.GARMENT
    try:
        data: Any = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        LOGGER.warning("Malformed JSON in reference classification output: %s", exc)
        return ReferenceType.GARMENT
    if not isinstance(data, dict):
        return ReferenceType.GARMENT
    raw_type = str(data.get("reference_type", "")).strip().lower()
    if raw_type == ReferenceType.LOGO.value:
        return ReferenceType.LOGO
    if raw_type == ReferenceType.GARMENT.value:
        return ReferenceType.GARMENT
    LOGGER.warning("Unknown reference_type %r; defaulting to 'garment'.", raw_type)
    return ReferenceType.GARMENT


def parse_post_check_json(raw_text: str) -> tuple[bool, str]:
    """Parse Qwen3-VL semantic/OCR post-check JSON with strict fail-closed validation."""
    match = re.search(r"\{.*\}", raw_text.strip(), flags=re.DOTALL)
    if not match:
        return False, "Malformed VLM post-check response: missing JSON object."
    try:
        data: Any = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        return False, f"Malformed VLM post-check JSON: {exc}"
    if not isinstance(data, dict):
        return False, "Malformed VLM post-check JSON: expected object."
    passed_val = data.get("passed")
    if not isinstance(passed_val, bool):
        return False, "Malformed VLM post-check JSON: 'passed' must be a boolean."
    reason = str(data.get("reason", "")).strip() or (
        "VLM semantic post-check passed." if passed_val else "VLM semantic post-check failed."
    )
    return passed_val, reason


def parse_critic_verdict_json(raw_text: str) -> VLMCriticVerdict:
    """Parse structured Qwen3-VL critic verdict JSON with strict fail-closed validation."""
    match = re.search(r"\{.*\}", raw_text.strip(), flags=re.DOTALL)
    if not match:
        return VLMCriticVerdict(
            passed=False,
            issue_type=CriticIssueType.UNKNOWN,
            reason="Malformed VLM critic response: missing JSON object.",
        )
    try:
        data: Any = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        return VLMCriticVerdict(
            passed=False,
            issue_type=CriticIssueType.UNKNOWN,
            reason=f"Malformed VLM critic JSON: {exc}",
        )
    if not isinstance(data, dict):
        return VLMCriticVerdict(
            passed=False,
            issue_type=CriticIssueType.UNKNOWN,
            reason="Malformed VLM critic JSON: expected object.",
        )
    passed_val = data.get("passed")
    if not isinstance(passed_val, bool):
        return VLMCriticVerdict(
            passed=False,
            issue_type=CriticIssueType.UNKNOWN,
            reason="Malformed VLM critic JSON: 'passed' must be a boolean.",
        )

    raw_issue = str(data.get("issue_type", "")).strip().lower()
    issue_type = CriticIssueType.OK if passed_val else CriticIssueType.UNKNOWN
    for member in CriticIssueType:
        if raw_issue == member.value:
            issue_type = member
            break
    if passed_val:
        issue_type = CriticIssueType.OK

    raw_reason = data.get("reason")
    reason = (
        raw_reason.strip()
        if isinstance(raw_reason, str)
        else ("" if raw_reason is None else str(raw_reason).strip())
    ) or ("VLM critic passed." if passed_val else "VLM critic failed.")
    raw_corr = data.get("corrective_instruction")
    corrective = (
        raw_corr.strip()
        if isinstance(raw_corr, str)
        else ("" if raw_corr is None else str(raw_corr).strip())
    )
    return VLMCriticVerdict(
        passed=passed_val,
        issue_type=issue_type,
        reason=reason,
        corrective_instruction=corrective,
    )


def extract_raw_defect_entries(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalize either `defects` list schema or legacy top-level defect fields."""
    raw_list = data.get("defects")
    if isinstance(raw_list, list):
        return [item for item in raw_list if isinstance(item, dict)]
    if data.get("has_defect", True):
        return [data]
    return []


def normalize_edit_prompt(raw_prompt: str, fallback_prompt: str | None) -> str:
    """Enforce unambiguous `Edit <image1>: ... <image2>` instruction format."""
    cleaned = raw_prompt.strip()
    if not cleaned:
        return fallback_prompt or (
            "Edit <image1>: Replace the hallucinated graphic with the exact "
            "authentic logo from <image2>, matching <image2> in size and position."
        )
    body = (
        cleaned[len("Edit <image1>:") :].strip()
        if cleaned.startswith("Edit <image1>:")
        else cleaned
    )
    action_verbs = (
        "replace",
        "change",
        "fix",
        "restore",
        "correct",
        "swap",
        "add",
        "remove",
        "erase",
        "delete",
        "insert",
    )
    if not any(v in body.lower() for v in action_verbs):
        body = f"Replace the defective graphic in <image1> with {body}"
    body = re.sub(
        r"\bon the (?:viewer's |wearer's )?(?:left|right) (?:chest|thigh|leg|side)\b",
        "",
        body,
        flags=re.IGNORECASE,
    )
    body = re.sub(r"\s{2,}", " ", body).strip()
    formatted = f"Edit <image1>: {body}"
    if "<image2>" not in formatted:
        formatted = f"{formatted.rstrip('. ')}, matching <image2> exactly."
    return formatted


def parse_box_1000(coords: Any, fallback: NormalizedBox | None) -> NormalizedBox:
    """Parse [xmin, ymin, xmax, ymax] in 0..1000 or 0..1 coordinates safely."""
    if isinstance(coords, list) and len(coords) == 4:
        vals = [float(v) for v in coords]
        scale = 1000.0 if max(vals) > 1.0 else 1.0
        x1, y1, x2, y2 = vals[0] / scale, vals[1] / scale, vals[2] / scale, vals[3] / scale
        xmin, xmax = max(0.0, min(x1, x2)), min(1.0, max(x1, x2))
        ymin, ymax = max(0.0, min(y1, y2)), min(1.0, max(y1, y2))
        if xmax - xmin >= 0.02 and ymax - ymin >= 0.02:
            return NormalizedBox(xmin, ymin, xmax, ymax)
    if fallback is not None:
        return fallback
    return NormalizedBox(0.30, 0.30, 0.70, 0.70)


def boxes_overlap_strongly(a: NormalizedBox, b: NormalizedBox) -> bool:
    """Return True when two normalized boxes have high IoU or mutual containment."""
    ix1 = max(a.x_min, b.x_min)
    iy1 = max(a.y_min, b.y_min)
    ix2 = min(a.x_max, b.x_max)
    iy2 = min(a.y_max, b.y_max)
    if ix2 <= ix1 or iy2 <= iy1:
        return False
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(1e-9, (a.x_max - a.x_min) * (a.y_max - a.y_min))
    area_b = max(1e-9, (b.x_max - b.x_min) * (b.y_max - b.y_min))
    iou = inter / (area_a + area_b - inter)
    containment = inter / min(area_a, area_b)
    return iou >= 0.35 or containment >= 0.65


def combine_defect_pair(first: DefectTarget, second: DefectTarget) -> DefectTarget:
    """Merge two overlapping DefectTarget instances into their union bounding boxes."""
    m_union = NormalizedBox(
        min(first.model_target_box.x_min, second.model_target_box.x_min),
        min(first.model_target_box.y_min, second.model_target_box.y_min),
        max(first.model_target_box.x_max, second.model_target_box.x_max),
        max(first.model_target_box.y_max, second.model_target_box.y_max),
    )
    r_union = NormalizedBox(
        min(first.reference_detail_box.x_min, second.reference_detail_box.x_min),
        min(first.reference_detail_box.y_min, second.reference_detail_box.y_min),
        max(first.reference_detail_box.x_max, second.reference_detail_box.x_max),
        max(first.reference_detail_box.y_max, second.reference_detail_box.y_max),
    )
    use_first = len(first.edit_prompt) >= len(second.edit_prompt)
    primary_prompt = first.edit_prompt if use_first else second.edit_prompt
    primary_action = first.action if use_first else second.action
    combined_summary = (
        first.defect_summary
        if second.defect_summary in first.defect_summary
        else f"{first.defect_summary}; {second.defect_summary}"
    )
    return DefectTarget(
        defect_summary=combined_summary,
        model_target_box=m_union,
        reference_detail_box=r_union,
        edit_prompt=primary_prompt,
        action=primary_action,
    )


def merge_overlapping_defects(defects: list[DefectTarget]) -> list[DefectTarget]:
    """Merge strongly overlapping model defect boxes unless erase vs. non-erase differ."""
    merged: list[DefectTarget] = []
    for candidate in defects:
        cand_erase = candidate.action == DefectAction.ERASE
        overlap_idx = next(
            (
                i
                for i, existing in enumerate(merged)
                if (existing.action == DefectAction.ERASE) == cand_erase
                and boxes_overlap_strongly(existing.model_target_box, candidate.model_target_box)
            ),
            None,
        )
        if overlap_idx is None:
            merged.append(candidate)
            continue
        merged[overlap_idx] = combine_defect_pair(merged[overlap_idx], candidate)
    return merged
