"""Stage 0: Qwen3-VL-8B Automated Garment Defect Inspector & Visual Grounding Engine.

Uses ComfyUI's built-in `TextGenerateV2` node running on the shared `qwen3vl_8b_int8_convrot`
checkpoint (0 MB extra VRAM) to automatically:
  1. Verify whether a garment logo, embroidery, or text on the On-Model image is defective.
  2. Localize the 2D bounding box of the defective logo (`model_bbox_2d`) and the authentic
     reference detail (`ref_bbox_2d`) without manual user coordinates.
  3. Formulate the targeted edit instruction for `Qwen-Image 2.1`.
"""

from __future__ import annotations

import copy
import json
import logging
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests
import websocket
from numpy.typing import NDArray

from src.comfy_client import encode_png_rgb, execute_comfy_prompt, upload_png_bytes
from src.emblem_scanner import (
    detect_micro_emblem_defect,
    find_salient_emblem_box,
)
from src.models import (
    ComfyConfig,
    ComfyExecutionError,
    DefectAction,
    DefectTarget,
    HeuristicConfig,
    NormalizedBox,
    ReferenceType,
    VLMCriticVerdict,
)
from src.vlm_heuristics import (
    has_graphic_contrast,
    refine_connected_graphic_box,
    split_misplaced_defect_if_shifted,
    tighten_ref_box_to_salient,
    tighten_standalone_logo_box,
    tighten_target_graphic_box,
)
from src.vlm_parsing import (
    CRITIC_DIAGNOSTIC_PROMPT,
    DEFAULT_INSPECTION_PROMPT,
    LOGO_CRITIC_DIAGNOSTIC_PROMPT,
    LOGO_POST_CHECK_PROMPT,
    LOGO_REFERENCE_INSPECTION_PROMPT,
    POST_CHECK_PROMPT,
    REFERENCE_CLASSIFICATION_PROMPT,
    boxes_overlap_strongly,
    combine_defect_pair,
    extract_raw_defect_entries,
    infer_defect_action,
    merge_overlapping_defects,
    normalize_edit_prompt,
    parse_box_1000,
    parse_critic_verdict_json,
    parse_post_check_json,
    parse_reference_type_json,
    parse_single_defect_action,
)

LOGGER = logging.getLogger("garment_fix.vlm_inspector")
_DEFAULT_HEURISTICS = HeuristicConfig()
MAX_DEFECTS_PER_IMAGE = 4

_LOOKUP_FALLBACK_ERRORS = (
    ComfyExecutionError,
    requests.RequestException,
    websocket.WebSocketException,
    json.JSONDecodeError,
    KeyError,
    ValueError,
    OSError,
)


def _resize_for_vlm(image_rgb: NDArray[np.uint8], max_side: int = 1024) -> NDArray[np.uint8]:
    """Downscale oversized images cleanly before VLM inspection to prevent ViT VRAM spikes."""
    h, w = image_rgb.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return image_rgb
    scale = max_side / float(longest)
    new_w = max(32, int(round(w * scale)))
    new_h = max(32, int(round(h * scale)))
    return np.asarray(
        cv2.resize(image_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA), dtype=np.uint8
    )


@dataclass(frozen=True)
class VLMInspectionResult:
    """Structured multi-defect output from Qwen3-VL-8B garment inspection."""

    has_defect: bool
    defect_summary: str
    model_target_box: NormalizedBox
    reference_detail_box: NormalizedBox
    edit_prompt: str
    inspector_source: str
    defects: tuple[DefectTarget, ...] = ()
    reference_type: ReferenceType = ReferenceType.GARMENT

    @property
    def resolved_defects(self) -> tuple[DefectTarget, ...]:
        """Return ordered defect targets (falls back cleanly to primary fields)."""
        if not self.has_defect:
            return ()
        if self.defects:
            return self.defects
        return (
            DefectTarget(
                defect_summary=self.defect_summary,
                model_target_box=self.model_target_box,
                reference_detail_box=self.reference_detail_box,
                edit_prompt=self.edit_prompt,
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        targets = self.resolved_defects
        return {
            "has_defect": self.has_defect,
            "defect_count": len(targets),
            "defect_summary": self.defect_summary,
            "model_target_box": [
                round(self.model_target_box.x_min, 4),
                round(self.model_target_box.y_min, 4),
                round(self.model_target_box.x_max, 4),
                round(self.model_target_box.y_max, 4),
            ],
            "reference_detail_box": [
                round(self.reference_detail_box.x_min, 4),
                round(self.reference_detail_box.y_min, 4),
                round(self.reference_detail_box.x_max, 4),
                round(self.reference_detail_box.y_max, 4),
            ],
            "edit_prompt": self.edit_prompt,
            "defects": [item.to_dict() for item in targets],
            "reference_type": self.reference_type.value,
            "inspector_source": self.inspector_source,
        }


class Qwen3VLInspector:
    """Executes zero-shot garment defect detection and localization via Qwen3-VL-8B in ComfyUI."""

    def __init__(
        self,
        comfy_config: ComfyConfig,
        inspector_workflow_path: Path,
        heuristics: HeuristicConfig = _DEFAULT_HEURISTICS,
    ) -> None:
        self._config = comfy_config
        self._workflow_path = inspector_workflow_path
        self._heuristics = heuristics
        with inspector_workflow_path.open("r", encoding="utf-8") as handle:
            self._workflow_template: dict[str, Any] = json.load(handle)

    def inspect_garment_pair(
        self,
        model_rgb: NDArray[np.uint8],
        ref_rgb: NDArray[np.uint8],
        case_id: str,
        server_url: str | None = None,
    ) -> VLMInspectionResult:
        """Run live Qwen3-VL-8B inspection on ComfyUI; fail fast if ComfyUI is offline."""
        if server_url is None:
            raise ComfyExecutionError(
                f"Cannot run Qwen3-VL inspection for case '{case_id}': ComfyUI server is offline. "
                f"Root cause: No active ComfyUI server responded at {self._config.server_url} "
                f"or fallback ports {list(self._config.fallback_ports)}. "
                "Recovery: Start the ComfyUI server and retry."
            )

        reference_type = self._classify_reference_type(server_url, ref_rgb, case_id)
        raw_text = (
            self._run_logo_vlm(server_url, model_rgb, ref_rgb, case_id)
            if reference_type == ReferenceType.LOGO
            else self._run_comfy_vlm(server_url, model_rgb, ref_rgb, case_id)
        )
        parsed = self.parse_vlm_json_response(
            raw_text=raw_text,
            model_rgb=model_rgb,
            ref_rgb=ref_rgb,
            source_label=f"qwen3_vl_8b ({server_url})",
            heuristics=self._heuristics,
            reference_type=reference_type,
        )
        if not parsed.has_defect:
            return parsed

        refined_defects: list[DefectTarget] = []
        for idx, defect in enumerate(parsed.resolved_defects, start=1):
            ref_box = defect.reference_detail_box
            if reference_type == ReferenceType.LOGO:
                ref_box = tighten_standalone_logo_box(ref_rgb, ref_box, heuristics=self._heuristics)
            elif defect.action != DefectAction.ERASE and not has_graphic_contrast(
                ref_rgb, ref_box, heuristics=self._heuristics
            ):
                located = self._locate_ref_detail_single_image(
                    server_url=server_url,
                    ref_rgb=ref_rgb,
                    target_description=defect.edit_prompt,
                    case_id=f"{case_id}_d{idx}",
                )
                if located is not None:
                    ref_box = located
            refined_defects.append(
                DefectTarget(
                    defect_summary=defect.defect_summary,
                    model_target_box=defect.model_target_box,
                    reference_detail_box=ref_box,
                    edit_prompt=defect.edit_prompt,
                    action=defect.action,
                )
            )

        primary = refined_defects[0]
        return VLMInspectionResult(
            has_defect=True,
            defect_summary=parsed.defect_summary,
            model_target_box=primary.model_target_box,
            reference_detail_box=primary.reference_detail_box,
            edit_prompt=primary.edit_prompt,
            inspector_source=parsed.inspector_source,
            defects=tuple(refined_defects),
            reference_type=reference_type,
        )

    @staticmethod
    def parse_reference_type_json(raw_text: str) -> ReferenceType:
        """Parse standalone-logo vs. full-garment reference classification safely."""
        return parse_reference_type_json(raw_text)

    def _classify_reference_type(
        self,
        server_url: str,
        ref_rgb: NDArray[np.uint8],
        case_id: str,
    ) -> ReferenceType:
        """Classify whether Image 2 is a full garment photo or a standalone logo."""
        run_token = uuid.uuid4().hex[:8]
        r_scaled = _resize_for_vlm(ref_rgb, max_side=512)
        r_name = upload_png_bytes(
            server_url, f"vlm_cls_{case_id}_{run_token}.png", encode_png_rgb(r_scaled)
        )
        workflow = copy.deepcopy(self._workflow_template)
        workflow.pop("2", None)
        workflow["1"]["inputs"]["image"] = r_name
        inputs_4 = workflow["4"]["inputs"]
        inputs_4.pop("images.image2", None)
        inputs_4["max_length"] = 48
        inputs_4["prompt"] = REFERENCE_CLASSIFICATION_PROMPT
        raw = self._execute_vlm_workflow(server_url, workflow, f"{case_id}_cls")
        return self.parse_reference_type_json(raw)

    def _run_dual_vlm(
        self,
        server_url: str,
        model_rgb: NDArray[np.uint8],
        ref_rgb: NDArray[np.uint8],
        case_id: str,
        prompt: str,
    ) -> str:
        """Upload VLM-sized image pair and execute TextGenerateV2 on Qwen3-VL-8B."""
        run_token = uuid.uuid4().hex[:8]
        m_scaled = _resize_for_vlm(model_rgb, max_side=1024)
        r_scaled = _resize_for_vlm(ref_rgb, max_side=1024)
        m_name = upload_png_bytes(
            server_url, f"vlm_model_{case_id}_{run_token}.png", encode_png_rgb(m_scaled)
        )
        r_name = upload_png_bytes(
            server_url, f"vlm_ref_{case_id}_{run_token}.png", encode_png_rgb(r_scaled)
        )

        workflow = copy.deepcopy(self._workflow_template)
        workflow["1"]["inputs"]["image"] = m_name
        workflow["2"]["inputs"]["image"] = r_name
        workflow["4"]["inputs"]["prompt"] = prompt
        return self._execute_vlm_workflow(server_url, workflow, case_id)

    def _run_comfy_vlm(
        self,
        server_url: str,
        model_rgb: NDArray[np.uint8],
        ref_rgb: NDArray[np.uint8],
        case_id: str,
    ) -> str:
        """Upload garment pair and execute standard garment defect inspection."""
        return self._run_dual_vlm(
            server_url, model_rgb, ref_rgb, case_id, DEFAULT_INSPECTION_PROMPT
        )

    def _run_logo_vlm(
        self,
        server_url: str,
        model_rgb: NDArray[np.uint8],
        ref_rgb: NDArray[np.uint8],
        case_id: str,
    ) -> str:
        """Upload garment + standalone logo and localize primary replacement target."""
        return self._run_dual_vlm(
            server_url, model_rgb, ref_rgb, case_id, LOGO_REFERENCE_INSPECTION_PROMPT
        )

    def _locate_ref_detail_single_image(
        self,
        server_url: str,
        ref_rgb: NDArray[np.uint8],
        target_description: str,
        case_id: str,
    ) -> NormalizedBox | None:
        """Locate graphic inside Image 2 solo when dual-view ref_box points at plain fabric."""
        run_token = uuid.uuid4().hex[:8]
        try:
            r_scaled = _resize_for_vlm(ref_rgb, max_side=1024)
            r_name = upload_png_bytes(
                server_url, f"vlm_ref_solo_{case_id}_{run_token}.png", encode_png_rgb(r_scaled)
            )
            workflow = copy.deepcopy(self._workflow_template)
            workflow.pop("2", None)
            workflow["1"]["inputs"]["image"] = r_name
            inputs_4 = workflow["4"]["inputs"]
            inputs_4.pop("images.image2", None)
            inputs_4["prompt"] = (
                f"Look at this garment photo and locate ONLY the target graphic described here: "
                f"{target_description}\n"
                "Return the tight 2D bounding box [xmin, ymin, xmax, ymax] on a 0 to 1000 scale "
                "enclosing that graphic on this image.\n"
                'Respond ONLY with JSON: {"bbox_2d": [xmin, ymin, xmax, ymax]}'
            )
            raw = self._execute_vlm_workflow(server_url, workflow, f"{case_id}_ref_solo")
            match = re.search(r"\{.*\}", raw.strip(), flags=re.DOTALL)
            if not match:
                return None
            data: dict[str, Any] = json.loads(match.group(0))
            coords = data.get("bbox_2d") or data.get("ref_bbox_2d") or data.get("model_bbox_2d")
            candidate = self._parse_box_1000(coords, None)
            if has_graphic_contrast(ref_rgb, candidate, heuristics=self._heuristics):
                return tighten_ref_box_to_salient(ref_rgb, candidate, heuristics=self._heuristics)
        except _LOOKUP_FALLBACK_ERRORS as exc:
            LOGGER.warning(
                "Single-image reference lookup fallback failed for '%s': %s", case_id, exc
            )
            return None
        return None

    def _execute_vlm_workflow(self, server_url: str, workflow: dict[str, Any], case_id: str) -> str:
        """Execute a prepared TextGenerateV2 workflow graph using shared ComfyUI transport."""
        outputs = execute_comfy_prompt(
            server_url=server_url,
            workflow=workflow,
            timeout_s=self._config.timeout_seconds,
            case_id=case_id,
        )
        for node_out in outputs.values():
            if "text" in node_out and node_out["text"]:
                return str(node_out["text"][0])
        raise ComfyExecutionError(f"No text output from Qwen3-VL for case '{case_id}'.")

    @staticmethod
    def parse_post_check_json(raw_text: str) -> tuple[bool, str]:
        """Parse Qwen3-VL semantic/OCR post-check JSON with strict fail-closed validation."""
        return parse_post_check_json(raw_text)

    @staticmethod
    def parse_critic_verdict_json(raw_text: str) -> VLMCriticVerdict:
        """Parse structured Qwen3-VL critic verdict JSON with fail-closed validation."""
        return parse_critic_verdict_json(raw_text)

    def _run_post_pair_prompt(
        self,
        *,
        repaired_rgb: NDArray[np.uint8],
        ref_rgb: NDArray[np.uint8],
        prompt: str,
        case_id: str,
        server_url: str | None,
        suffix: str,
    ) -> str:
        if server_url is None:
            raise ComfyExecutionError(
                f"Cannot run Qwen3-VL post-check for case '{case_id}': ComfyUI server is offline."
            )
        run_token = uuid.uuid4().hex[:8]
        m_name = upload_png_bytes(
            server_url,
            f"vlm_post_rep_{case_id}_{run_token}.png",
            encode_png_rgb(_resize_for_vlm(repaired_rgb, max_side=1024)),
        )
        r_name = upload_png_bytes(
            server_url,
            f"vlm_post_ref_{case_id}_{run_token}.png",
            encode_png_rgb(_resize_for_vlm(ref_rgb, max_side=1024)),
        )
        workflow = copy.deepcopy(self._workflow_template)
        workflow["1"]["inputs"]["image"] = m_name
        workflow["2"]["inputs"]["image"] = r_name
        workflow["4"]["inputs"]["prompt"] = prompt
        return self._execute_vlm_workflow(server_url, workflow, f"{case_id}_{suffix}")

    def verify_repaired_detail(
        self,
        repaired_rgb: NDArray[np.uint8],
        ref_rgb: NDArray[np.uint8],
        target_detail: str,
        case_id: str,
        server_url: str | None = None,
        *,
        reference_type: ReferenceType = ReferenceType.GARMENT,
    ) -> tuple[bool, str]:
        """Verify repaired garment detail semantically against reference using Qwen3-VL."""
        template = (
            LOGO_POST_CHECK_PROMPT if reference_type == ReferenceType.LOGO else POST_CHECK_PROMPT
        )
        raw_text = self._run_post_pair_prompt(
            repaired_rgb=repaired_rgb,
            ref_rgb=ref_rgb,
            prompt=template.format(target_detail=target_detail),
            case_id=case_id,
            server_url=server_url,
            suffix="post_check",
        )
        return self.parse_post_check_json(raw_text)

    def critique_repaired_detail(
        self,
        repaired_rgb: NDArray[np.uint8],
        ref_rgb: NDArray[np.uint8],
        target_detail: str,
        case_id: str,
        server_url: str | None = None,
        *,
        reference_type: ReferenceType = ReferenceType.GARMENT,
    ) -> VLMCriticVerdict:
        """Run structured Qwen3-VL diagnostic critique to guide adaptive self-refinement."""
        template = (
            LOGO_CRITIC_DIAGNOSTIC_PROMPT
            if reference_type == ReferenceType.LOGO
            else CRITIC_DIAGNOSTIC_PROMPT
        )
        raw_text = self._run_post_pair_prompt(
            repaired_rgb=repaired_rgb,
            ref_rgb=ref_rgb,
            prompt=template.format(target_detail=target_detail),
            case_id=case_id,
            server_url=server_url,
            suffix="critic",
        )
        return self.parse_critic_verdict_json(raw_text)

    @classmethod
    def parse_vlm_json_response(
        cls,
        raw_text: str,
        model_rgb: NDArray[np.uint8],
        ref_rgb: NDArray[np.uint8],
        fallback_model_box: NormalizedBox | None = None,
        fallback_ref_box: NormalizedBox | None = None,
        fallback_prompt: str | None = None,
        source_label: str = "qwen3_vl_8b",
        heuristics: HeuristicConfig = _DEFAULT_HEURISTICS,
        reference_type: ReferenceType = ReferenceType.GARMENT,
    ) -> VLMInspectionResult:
        """Parse multi-defect or single-defect Qwen3-VL JSON and refine target boxes."""
        cleaned = raw_text.strip()
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise ComfyExecutionError(f"Qwen3-VL output did not contain JSON: {raw_text!r}")

        data: dict[str, Any] = json.loads(match.group(0))
        has_defect = bool(data.get("has_defect", True))
        defect_summary = str(data.get("defect_summary", "Garment logo/detail mismatch detected."))

        raw_entries = cls._extract_raw_defect_entries(data)
        if not has_defect or not raw_entries:
            if reference_type == ReferenceType.GARMENT:
                micro = cls._detect_micro_emblem_defect(
                    model_rgb, ref_rgb, source_label, heuristics=heuristics
                )
                if micro is not None:
                    return micro
            empty_box = fallback_model_box or NormalizedBox(0.30, 0.30, 0.70, 0.70)
            empty_ref = fallback_ref_box or NormalizedBox(0.30, 0.30, 0.70, 0.70)
            return VLMInspectionResult(
                has_defect=False,
                defect_summary=defect_summary,
                model_target_box=empty_box,
                reference_detail_box=empty_ref,
                edit_prompt=fallback_prompt or "",
                inspector_source=source_label,
                defects=(),
                reference_type=reference_type,
            )

        parsed_defects = [
            cls._parse_single_defect(
                entry=entry,
                default_summary=defect_summary,
                model_rgb=model_rgb,
                ref_rgb=ref_rgb,
                fallback_model_box=fallback_model_box if idx == 0 else None,
                fallback_ref_box=fallback_ref_box if idx == 0 else None,
                fallback_prompt=fallback_prompt if idx == 0 else None,
                heuristics=heuristics,
                reference_type=reference_type,
            )
            for idx, entry in enumerate(raw_entries[: MAX_DEFECTS_PER_IMAGE * 2])
        ]
        deduped = cls._merge_overlapping_defects(parsed_defects)
        if (
            reference_type == ReferenceType.GARMENT
            and len(deduped) == 1
            and deduped[0].action != DefectAction.ERASE
        ):
            deduped = cls._split_misplaced_defect_if_shifted(
                model_rgb, ref_rgb, deduped, heuristics=heuristics
            )
        ordered = sorted(
            deduped[:MAX_DEFECTS_PER_IMAGE],
            key=lambda d: (
                0 if d.action == DefectAction.ERASE else 1,
                d.model_target_box.y_min,
                d.model_target_box.x_min,
            ),
        )
        primary = ordered[0]
        combined_summary = (
            defect_summary if len(ordered) == 1 else "; ".join(d.defect_summary for d in ordered)
        )
        return VLMInspectionResult(
            has_defect=True,
            defect_summary=combined_summary,
            model_target_box=primary.model_target_box,
            reference_detail_box=primary.reference_detail_box,
            edit_prompt=primary.edit_prompt,
            inspector_source=source_label,
            defects=tuple(ordered),
            reference_type=reference_type,
        )

    @staticmethod
    def _extract_raw_defect_entries(data: dict[str, Any]) -> list[dict[str, Any]]:
        """Normalize either `defects` list schema or legacy top-level defect fields."""
        return extract_raw_defect_entries(data)

    @classmethod
    def _parse_single_defect(
        cls,
        *,
        entry: dict[str, Any],
        default_summary: str,
        model_rgb: NDArray[np.uint8],
        ref_rgb: NDArray[np.uint8],
        fallback_model_box: NormalizedBox | None,
        fallback_ref_box: NormalizedBox | None,
        fallback_prompt: str | None,
        heuristics: HeuristicConfig = _DEFAULT_HEURISTICS,
        reference_type: ReferenceType = ReferenceType.GARMENT,
    ) -> DefectTarget:
        raw_m_box = entry.get("model_bbox_2d") or entry.get("model_bbox_1000")
        m_box = cls._parse_box_1000(raw_m_box, fallback_model_box)

        if reference_type == ReferenceType.LOGO:
            if fallback_model_box is None:
                m_box = tighten_target_graphic_box(model_rgb, m_box, heuristics=heuristics)
            r_box = fallback_ref_box or tighten_standalone_logo_box(ref_rgb, heuristics=heuristics)
        else:
            raw_r_box = entry.get("ref_bbox_2d") or entry.get("ref_bbox_1000")
            r_box = cls._parse_box_1000(raw_r_box, fallback_ref_box)
            m_box = cls._refine_connected_graphic_box(
                model_rgb, m_box, fallback_model_box, heuristics=heuristics
            )
            if fallback_ref_box is not None:
                r_box = fallback_ref_box
            elif has_graphic_contrast(ref_rgb, r_box, heuristics=heuristics):
                r_box = tighten_ref_box_to_salient(ref_rgb, r_box, heuristics=heuristics)

        summary = str(entry.get("defect_summary") or default_summary).strip()
        prompt = cls._normalize_edit_prompt(str(entry.get("edit_prompt", "")), fallback_prompt)
        action = parse_single_defect_action(entry, prompt)
        return DefectTarget(
            defect_summary=summary,
            model_target_box=m_box,
            reference_detail_box=r_box,
            edit_prompt=prompt,
            action=action,
        )

    @staticmethod
    def _is_erase_defect(edit_prompt: str) -> bool:
        """Return True when the defect only removes/erases a misplaced graphic."""
        return infer_defect_action(edit_prompt) == DefectAction.ERASE

    @staticmethod
    def _normalize_edit_prompt(raw_prompt: str, fallback_prompt: str | None) -> str:
        """Enforce unambiguous `Edit <image1>: ... <image2>` instruction format."""
        return normalize_edit_prompt(raw_prompt, fallback_prompt)

    @classmethod
    def _merge_overlapping_defects(cls, defects: list[DefectTarget]) -> list[DefectTarget]:
        """Merge strongly overlapping model defect boxes unless erase vs. non-erase differ."""
        return merge_overlapping_defects(defects)

    @staticmethod
    def _boxes_overlap_strongly(a: NormalizedBox, b: NormalizedBox) -> bool:
        return boxes_overlap_strongly(a, b)

    @staticmethod
    def _combine_defect_pair(first: DefectTarget, second: DefectTarget) -> DefectTarget:
        return combine_defect_pair(first, second)

    @staticmethod
    def _parse_box_1000(coords: Any, fallback: NormalizedBox | None) -> NormalizedBox:
        return parse_box_1000(coords, fallback)

    # Delegating CV heuristic wrappers preserved for test/caller compatibility
    @staticmethod
    def _refine_connected_graphic_box(
        image_rgb: NDArray[np.uint8],
        vlm_box: NormalizedBox,
        prior_box: NormalizedBox | None,
        heuristics: HeuristicConfig = _DEFAULT_HEURISTICS,
    ) -> NormalizedBox:
        return refine_connected_graphic_box(image_rgb, vlm_box, prior_box, heuristics=heuristics)

    @staticmethod
    def _split_misplaced_defect_if_shifted(
        model_rgb: NDArray[np.uint8],
        ref_rgb: NDArray[np.uint8],
        defects: list[DefectTarget],
        heuristics: HeuristicConfig = _DEFAULT_HEURISTICS,
    ) -> list[DefectTarget]:
        return split_misplaced_defect_if_shifted(model_rgb, ref_rgb, defects, heuristics=heuristics)

    @staticmethod
    def _find_salient_emblem_box(
        image_rgb: NDArray[np.uint8], hint_box: NormalizedBox
    ) -> NormalizedBox | None:
        return find_salient_emblem_box(image_rgb, hint_box)

    @staticmethod
    def _detect_micro_emblem_defect(
        model_rgb: NDArray[np.uint8],
        ref_rgb: NDArray[np.uint8],
        source_label: str,
        heuristics: HeuristicConfig = _DEFAULT_HEURISTICS,
    ) -> VLMInspectionResult | None:
        res = detect_micro_emblem_defect(model_rgb, ref_rgb, source_label, heuristics=heuristics)
        if res is None:
            return None
        summary, model_box, ref_box, prompt = res
        defect = DefectTarget(
            defect_summary=summary,
            model_target_box=model_box,
            reference_detail_box=ref_box,
            edit_prompt=prompt,
        )
        return VLMInspectionResult(
            has_defect=True,
            defect_summary=summary,
            model_target_box=model_box,
            reference_detail_box=ref_box,
            edit_prompt=prompt,
            inspector_source=source_label,
            defects=(defect,),
        )
