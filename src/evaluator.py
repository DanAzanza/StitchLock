"""Reproducible Evaluation Harness & Baseline Ratchet for StitchLocker."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from src.auto_masker import (
    AutoMasker,
    discover_case_paths,
    has_manifest_roi,
    load_case_manifest,
)
from src.models import (
    CaseManifest,
    DefectTarget,
    DefectVerificationRegion,
    PipelineConfig,
    PipelineError,
    PixelBBox,
    ReferenceType,
    VerificationMetrics,
    VerificationStatus,
    load_pipeline_config,
    resolve_safe_path,
)
from src.pipeline import REPORTS_SUBDIR, convert_reference_image_to_rgb, save_json_atomic
from src.restoration import extract_reference_detail_crop
from src.verifier import PixelLockVerifier
from src.vlm_parsing import parse_box_1000, parse_single_defect_action


@dataclass(frozen=True)
class CaseEvalResult:
    """Evaluation outcome and quality deltas for a single case."""

    case_id: str
    status: VerificationStatus
    passed: bool
    pixel_locked: bool
    unmasked_max_abs_diff: int
    unmasked_ssim: float
    defect_count: int
    before_similarity: float | None
    after_similarity: float | None
    similarity_delta: float | None
    per_defect_similarities: tuple[float, ...]
    template_ncc: float | None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "case_id": self.case_id,
            "status": self.status.value,
            "passed": self.passed,
            "pixel_locked": self.pixel_locked,
            "unmasked_max_abs_diff": self.unmasked_max_abs_diff,
            "unmasked_ssim": round(self.unmasked_ssim, 6),
            "defect_count": self.defect_count,
            "before_similarity": (
                round(self.before_similarity, 4) if self.before_similarity is not None else None
            ),
            "after_similarity": (
                round(self.after_similarity, 4) if self.after_similarity is not None else None
            ),
            "similarity_delta": (
                round(self.similarity_delta, 4) if self.similarity_delta is not None else None
            ),
            "per_defect_similarities": [round(s, 4) for s in self.per_defect_similarities],
            "template_ncc": round(self.template_ncc, 4) if self.template_ncc is not None else None,
        }
        return payload


@dataclass(frozen=True)
class EvalSummary:
    """Aggregated evaluation metrics across all evaluated cases."""

    total_discovered: int
    evaluated_cases: int
    missing_outputs: tuple[str, ...]
    passed_cases: int
    pixel_locked_cases: int
    pass_rate: float
    pixel_lock_rate: float
    mean_after_similarity: float | None
    min_after_similarity: float | None
    mean_similarity_delta: float | None
    mean_template_ncc: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_discovered": self.total_discovered,
            "evaluated_cases": self.evaluated_cases,
            "missing_outputs": list(self.missing_outputs),
            "passed_cases": self.passed_cases,
            "pixel_locked_cases": self.pixel_locked_cases,
            "pass_rate": round(self.pass_rate, 4),
            "pixel_lock_rate": round(self.pixel_lock_rate, 4),
            "mean_after_similarity": (
                round(self.mean_after_similarity, 4)
                if self.mean_after_similarity is not None
                else None
            ),
            "min_after_similarity": (
                round(self.min_after_similarity, 4)
                if self.min_after_similarity is not None
                else None
            ),
            "mean_similarity_delta": (
                round(self.mean_similarity_delta, 4)
                if self.mean_similarity_delta is not None
                else None
            ),
            "mean_template_ncc": (
                round(self.mean_template_ncc, 4) if self.mean_template_ncc is not None else None
            ),
        }


@dataclass(frozen=True)
class EvalReport:
    """Complete evaluation report across a dataset directory."""

    cases: tuple[CaseEvalResult, ...]
    summary: EvalSummary

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": self.summary.to_dict(),
            "cases": [case.to_dict() for case in self.cases],
        }


@dataclass(frozen=True)
class RatchetResult:
    """Comparison result against a saved evaluation baseline."""

    passed: bool
    regressions: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "regressions": list(self.regressions),
        }


def compute_template_ncc(
    patch_final: NDArray[np.uint8],
    patch_ref: NDArray[np.uint8],
) -> float:
    """Compute normalized grayscale template correlation on salient-cropped 128x128 patches."""
    if patch_final.size == 0 or patch_ref.size == 0:
        return 0.0
    crop_f = PixelLockVerifier.crop_salient_graphic(patch_final)
    crop_r = PixelLockVerifier.crop_salient_graphic(patch_ref)
    pf_128 = PixelLockVerifier.resize_adaptive(crop_f, (128, 128))
    pr_128 = PixelLockVerifier.resize_adaptive(crop_r, (128, 128))
    gray_f = np.asarray(cv2.cvtColor(pf_128, cv2.COLOR_RGB2GRAY), dtype=np.float32)
    gray_r = np.asarray(cv2.cvtColor(pr_128, cv2.COLOR_RGB2GRAY), dtype=np.float32)
    if float(np.std(gray_f)) <= 1e-3 or float(np.std(gray_r)) <= 1e-3:
        return 0.0
    match = cv2.matchTemplate(gray_f, gray_r, cv2.TM_CCOEFF_NORMED)
    score = float(match[0, 0])
    if not np.isfinite(score):
        return 0.0
    return float(np.clip(score, -1.0, 1.0))


def _load_rgb(path: Path) -> NDArray[np.uint8]:
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def _load_ref_rgb(path: Path) -> NDArray[np.uint8]:
    with Image.open(path) as img:
        return convert_reference_image_to_rgb(img)


def _mask_bounding_slice(mask_bool: NDArray[np.bool_]) -> tuple[int, int, int, int]:
    ys, xs = np.where(mask_bool)
    return int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1


def _build_regions_from_vlm_json(
    *,
    vlm_payload: dict[str, Any],
    manifest: CaseManifest,
    original_rgb: NDArray[np.uint8],
    ref_rgb: NDArray[np.uint8],
    masker: AutoMasker,
) -> tuple[bool, tuple[DefectVerificationRegion, ...], str]:
    has_defect = bool(vlm_payload.get("has_defect", True))
    source = str(vlm_payload.get("inspector_source", "vlm_inspection_json"))
    if not has_defect:
        return False, (), source

    raw_ref_type = str(vlm_payload.get("reference_type", ReferenceType.GARMENT.value)).lower()
    ref_type = (
        ReferenceType.LOGO if raw_ref_type == ReferenceType.LOGO.value else ReferenceType.GARMENT
    )
    raw_defects = vlm_payload.get("defects")
    entries = (
        [item for item in raw_defects if isinstance(item, dict)]
        if isinstance(raw_defects, list) and raw_defects
        else [vlm_payload]
    )

    regions: list[DefectVerificationRegion] = []
    for entry in entries:
        m_box = parse_box_1000(entry.get("model_target_box"), manifest.model_target_box)
        r_box = parse_box_1000(entry.get("reference_detail_box"), manifest.reference_detail_box)
        prompt = str(entry.get("edit_prompt") or manifest.prompt)
        summary = str(entry.get("defect_summary") or manifest.target_detail)
        action = parse_single_defect_action(entry, prompt)
        target = DefectTarget(
            defect_summary=summary,
            model_target_box=m_box,
            reference_detail_box=r_box,
            edit_prompt=prompt,
            action=action,
        )
        step_manifest = replace(
            manifest,
            target_detail=target.defect_summary,
            model_target_box=target.model_target_box,
            reference_detail_box=target.reference_detail_box,
            prompt=target.edit_prompt,
            reference_type=ref_type,
            action=target.action,
        )
        loc = masker.localize_and_mask(original_rgb, ref_rgb, step_manifest)
        regions.append(
            DefectVerificationRegion(
                defect_summary=target.defect_summary,
                binary_mask=loc.binary_mask,
                target_bbox=loc.target_bbox,
                ref_detail_bbox=loc.ref_detail_bbox,
                reference_crop=extract_reference_detail_crop(ref_rgb, loc.ref_detail_bbox),
            )
        )
    return True, tuple(regions), source


def _build_fallback_region(
    *,
    case_path: Path,
    manifest: CaseManifest,
    original_rgb: NDArray[np.uint8],
    output_rgb: NDArray[np.uint8],
    ref_rgb: NDArray[np.uint8],
    masker: AutoMasker,
) -> tuple[bool, tuple[DefectVerificationRegion, ...], str]:
    if has_manifest_roi(case_path):
        loc = masker.localize_and_mask(original_rgb, ref_rgb, manifest)
        region = DefectVerificationRegion(
            defect_summary=manifest.target_detail,
            binary_mask=loc.binary_mask,
            target_bbox=loc.target_bbox,
            ref_detail_bbox=loc.ref_detail_bbox,
            reference_crop=extract_reference_detail_crop(ref_rgb, loc.ref_detail_bbox),
        )
        return True, (region,), "manifest_roi"

    diff = np.max(np.abs(original_rgb.astype(np.int16) - output_rgb.astype(np.int16)), axis=2)
    changed = (diff > 0).astype(np.uint8)
    if int(np.count_nonzero(changed)) == 0:
        return False, (), "identical_output_no_vlm_json"

    closed = np.asarray(
        cv2.morphologyEx(changed, cv2.MORPH_CLOSE, np.ones((9, 9), dtype=np.uint8)),
        dtype=np.uint8,
    )
    y1, y2, x1, x2 = _mask_bounding_slice(closed > 0)
    ref_h, ref_w = ref_rgb.shape[:2]
    ref_bbox = manifest.reference_detail_box.to_pixel_bbox(ref_w, ref_h)
    region = DefectVerificationRegion(
        defect_summary=manifest.target_detail,
        binary_mask=closed,
        target_bbox=PixelBBox(x1=x1, y1=y1, x2=x2, y2=y2),
        ref_detail_bbox=ref_bbox,
        reference_crop=extract_reference_detail_crop(ref_rgb, ref_bbox),
    )
    return True, (region,), "inferred_diff_mask"


def evaluate_case(
    *,
    case_path: Path,
    outputs_dir: Path,
    config: PipelineConfig,
) -> CaseEvalResult | None:
    """Evaluate one saved output image against its original On-Model and Product Reference."""
    manifest = load_case_manifest(case_path)
    output_path = resolve_safe_path(outputs_dir, f"{manifest.case_id}.png")
    if not output_path.is_file():
        return None

    case_root = case_path if case_path.is_dir() else case_path.parent
    original_rgb = _load_rgb(resolve_safe_path(case_root, manifest.model_image_filename))
    ref_rgb = _load_ref_rgb(resolve_safe_path(case_root, manifest.reference_image_filename))
    output_rgb = _load_rgb(output_path)

    masker = AutoMasker(config.masking)
    verifier = PixelLockVerifier(config.verification)
    verifier.validate_image_pair(original_rgb, output_rgb)

    reports_dir = resolve_safe_path(outputs_dir, REPORTS_SUBDIR)
    vlm_json_path = reports_dir / f"{manifest.case_id}_vlm_inspection.json"
    if vlm_json_path.is_file():
        raw_vlm_payload: Any = json.loads(vlm_json_path.read_text(encoding="utf-8"))
        if not isinstance(raw_vlm_payload, dict):
            raise ValueError(
                f"Invalid VLM inspection JSON in {vlm_json_path}: expected JSON object."
            )
        has_defect, regions, det_method = _build_regions_from_vlm_json(
            vlm_payload=raw_vlm_payload,
            manifest=manifest,
            original_rgb=original_rgb,
            ref_rgb=ref_rgb,
            masker=masker,
        )
    else:
        has_defect, regions, det_method = _build_fallback_region(
            case_path=case_path,
            manifest=manifest,
            original_rgb=original_rgb,
            output_rgb=output_rgb,
            ref_rgb=ref_rgb,
            masker=masker,
        )

    if not has_defect or not regions:
        metrics = verifier.verify_no_defect(
            case_id=manifest.case_id,
            original_image=original_rgb,
            final_image=output_rgb,
            backend_used="offline_eval",
            detection_method=det_method,
        )
        return _eval_result_from_no_defect(metrics)

    union_mask = np.zeros(original_rgb.shape[:2], dtype=np.uint8)
    for region in regions:
        union_mask = np.maximum(union_mask, region.binary_mask)

    if int(np.count_nonzero(union_mask == 0)) == 0:
        max_diff = int(np.max(np.abs(original_rgb.astype(np.int16) - output_rgb.astype(np.int16))))
        return CaseEvalResult(
            case_id=manifest.case_id,
            status=VerificationStatus.FAIL,
            passed=False,
            pixel_locked=False,
            unmasked_max_abs_diff=max_diff,
            unmasked_ssim=0.0,
            defect_count=len(regions),
            before_similarity=0.0,
            after_similarity=0.0,
            similarity_delta=0.0,
            per_defect_similarities=tuple(0.0 for _ in regions),
            template_ncc=0.0,
        )

    metrics = verifier.verify(
        case_id=manifest.case_id,
        original_image=original_rgb,
        final_image=output_rgb,
        binary_mask=union_mask,
        backend_used="offline_eval",
        detection_method=det_method,
        reference_crop=regions[-1].reference_crop,
        defect_regions=regions,
    )

    before_scores: list[float] = []
    ncc_scores: list[float] = []
    for region in regions:
        mask_bool = region.binary_mask > 0
        before_scores.append(
            verifier.compute_masked_reference_similarity(
                original_image=original_rgb,
                final_image=original_rgb,
                masked_bool=mask_bool,
                reference_crop=region.reference_crop,
            )
        )
        y1, y2, x1, x2 = _mask_bounding_slice(mask_bool)
        ncc_scores.append(compute_template_ncc(output_rgb[y1:y2, x1:x2], region.reference_crop))

    before_sim = min(before_scores)
    after_sim = metrics.masked_reference_similarity
    sim_delta = (after_sim - before_sim) if after_sim is not None else None
    pixel_locked = (
        metrics.unmasked_max_abs_diff == 0
        and metrics.unmasked_changed_pixels_count == 0
        and metrics.unmasked_ssim == 1.0
    )
    return CaseEvalResult(
        case_id=manifest.case_id,
        status=metrics.resolved_status,
        passed=metrics.passed,
        pixel_locked=pixel_locked,
        unmasked_max_abs_diff=metrics.unmasked_max_abs_diff,
        unmasked_ssim=metrics.unmasked_ssim,
        defect_count=len(regions),
        before_similarity=before_sim,
        after_similarity=after_sim,
        similarity_delta=sim_delta,
        per_defect_similarities=metrics.per_defect_similarities,
        template_ncc=min(ncc_scores),
    )


def _eval_result_from_no_defect(metrics: VerificationMetrics) -> CaseEvalResult:
    pixel_locked = (
        metrics.unmasked_max_abs_diff == 0
        and metrics.unmasked_changed_pixels_count == 0
        and metrics.unmasked_ssim == 1.0
    )
    return CaseEvalResult(
        case_id=metrics.case_id,
        status=metrics.resolved_status,
        passed=metrics.passed,
        pixel_locked=pixel_locked,
        unmasked_max_abs_diff=metrics.unmasked_max_abs_diff,
        unmasked_ssim=metrics.unmasked_ssim,
        defect_count=0,
        before_similarity=None,
        after_similarity=None,
        similarity_delta=None,
        per_defect_similarities=(),
        template_ncc=None,
    )


def evaluate_directory(
    test_cases_dir: Path,
    outputs_dir: Path,
    config: PipelineConfig,
) -> EvalReport:
    """Evaluate all discovered test cases that have outputs in outputs_dir."""
    case_paths = discover_case_paths(test_cases_dir, allow_empty=True)
    results: list[CaseEvalResult] = []
    missing_outputs: list[str] = []

    for case_path in case_paths:
        manifest = load_case_manifest(case_path)
        res = evaluate_case(case_path=case_path, outputs_dir=outputs_dir, config=config)
        if res is None:
            missing_outputs.append(manifest.case_id)
        else:
            results.append(res)

    evaluated_count = len(results)
    passed_count = sum(1 for r in results if r.passed)
    locked_count = sum(1 for r in results if r.pixel_locked)
    pass_rate = (passed_count / float(evaluated_count)) if evaluated_count else 0.0
    lock_rate = (locked_count / float(evaluated_count)) if evaluated_count else 0.0

    after_vals = [r.after_similarity for r in results if r.after_similarity is not None]
    delta_vals = [r.similarity_delta for r in results if r.similarity_delta is not None]
    ncc_vals = [r.template_ncc for r in results if r.template_ncc is not None]

    summary = EvalSummary(
        total_discovered=len(case_paths),
        evaluated_cases=evaluated_count,
        missing_outputs=tuple(missing_outputs),
        passed_cases=passed_count,
        pixel_locked_cases=locked_count,
        pass_rate=pass_rate,
        pixel_lock_rate=lock_rate,
        mean_after_similarity=(float(np.mean(after_vals)) if after_vals else None),
        min_after_similarity=(float(min(after_vals)) if after_vals else None),
        mean_similarity_delta=(float(np.mean(delta_vals)) if delta_vals else None),
        mean_template_ncc=(float(np.mean(ncc_vals)) if ncc_vals else None),
    )
    return EvalReport(cases=tuple(results), summary=summary)


def compare_against_baseline(
    report: EvalReport,
    baseline_payload: Any,
    *,
    tolerance: float = 0.02,
) -> RatchetResult:
    """Verify no evaluated case regresses relative to a recorded baseline report."""
    if not isinstance(baseline_payload, dict):
        raise ValueError("Invalid baseline JSON: expected top-level JSON object.")
    raw_cases = baseline_payload.get("cases")
    if not isinstance(raw_cases, list):
        raise ValueError("Invalid baseline JSON: expected top-level 'cases' list.")

    current_by_id = {case.case_id: case for case in report.cases}
    regressions: list[str] = []

    for base_entry in raw_cases:
        if not isinstance(base_entry, dict) or "case_id" not in base_entry:
            continue
        cid = str(base_entry["case_id"])
        curr = current_by_id.get(cid)
        if curr is None:
            regressions.append(f"{cid}: missing from current evaluation outputs.")
            continue

        if bool(base_entry.get("pixel_locked", True)) and not curr.pixel_locked:
            regressions.append(
                f"{cid}: pixel-lock regression "
                f"(unmasked_max_abs_diff={curr.unmasked_max_abs_diff})."
            )
        if bool(base_entry.get("passed", True)) and not curr.passed:
            regressions.append(f"{cid}: status regressed to {curr.status.value}.")

        base_status = base_entry.get("status")
        base_sim = base_entry.get("after_similarity")
        if (
            base_status == VerificationStatus.PASS.value or base_sim is not None
        ) and curr.status == VerificationStatus.NO_DEFECT:
            regressions.append(
                f"{cid}: status regressed from {base_status or 'PASS'} to {curr.status.value}."
            )
        elif base_sim is not None and curr.after_similarity is not None:
            floor = float(base_sim) - tolerance
            if curr.after_similarity < floor:
                regressions.append(
                    f"{cid}: after_similarity {curr.after_similarity:.4f} dropped below "
                    f"baseline {float(base_sim):.4f} - {tolerance:.4f}."
                )

    return RatchetResult(passed=not regressions, regressions=tuple(regressions))


def format_eval_table(report: EvalReport, ratchet: RatchetResult | None = None) -> str:
    """Format a deterministic human-readable CLI table for evaluation output."""
    lines = [
        "=" * 94,
        " STITCHLOCKER EVALUATION HARNESS",
        "=" * 94,
        f"{'CASE ID':<26} {'STATUS':<10} {'DEF':>3} {'LOCK':<5} {'BEFORE':>8} {'AFTER':>8} "
        f"{'DELTA':>8} {'NCC':>8}",
        "-" * 94,
    ]
    for c in report.cases:
        lock_tag = "OK" if c.pixel_locked else "FAIL"
        b_str = f"{c.before_similarity:.4f}" if c.before_similarity is not None else "n/a"
        a_str = f"{c.after_similarity:.4f}" if c.after_similarity is not None else "n/a"
        d_str = f"{c.similarity_delta:+.4f}" if c.similarity_delta is not None else "n/a"
        n_str = f"{c.template_ncc:.4f}" if c.template_ncc is not None else "n/a"
        lines.append(
            f"{c.case_id:<26} {c.status.value:<10} {c.defect_count:>3} {lock_tag:<5} "
            f"{b_str:>8} {a_str:>8} {d_str:>8} {n_str:>8}"
        )

    s = report.summary
    lines.append("-" * 94)
    mean_a = f"{s.mean_after_similarity:.4f}" if s.mean_after_similarity is not None else "n/a"
    min_a = f"{s.min_after_similarity:.4f}" if s.min_after_similarity is not None else "n/a"
    mean_d = f"{s.mean_similarity_delta:+.4f}" if s.mean_similarity_delta is not None else "n/a"
    mean_n = f"{s.mean_template_ncc:.4f}" if s.mean_template_ncc is not None else "n/a"
    lines.append(
        f"Evaluated: {s.evaluated_cases}/{s.total_discovered} | Passed: {s.passed_cases} "
        f"({s.pass_rate * 100:.1f}%) | Pixel-Locked: {s.pixel_locked_cases}/{s.evaluated_cases} | "
        f"Mean Sim: {mean_a} (min {min_a}) | Mean Delta: {mean_d} | Mean NCC: {mean_n}"
    )
    if s.missing_outputs:
        lines.append(f"Missing outputs ({len(s.missing_outputs)}): {', '.join(s.missing_outputs)}")
    if ratchet is not None:
        ratchet_state = "PASS" if ratchet.passed else "FAIL"
        lines.append(f"Baseline Ratchet: {ratchet_state}")
        for reg in ratchet.regressions:
            lines.append(f"  - REGRESSION: {reg}")
    lines.append("=" * 94)
    return "\n".join(lines)


def _resolve_cli_path(root_dir: Path, raw_path: Path) -> Path:
    return raw_path.resolve() if raw_path.is_absolute() else (root_dir / raw_path).resolve()


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for offline evaluation and baseline regression checks."""
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        description="Evaluate StitchLocker outputs and enforce optional baseline ratchet."
    )
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--test-cases-dir", type=Path, default=None)
    parser.add_argument("--outputs-dir", type=Path, default=None)
    parser.add_argument("--min-similarity", type=float, default=None)
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument("--tolerance", type=float, default=0.02)
    parser.add_argument("--write-baseline", type=Path, default=None)
    parser.add_argument("--report-json", type=Path, default=None)
    parser.add_argument("--strict-complete", action="store_true")
    args = parser.parse_args(argv)

    root_dir = Path(__file__).resolve().parent.parent
    config_path = _resolve_cli_path(root_dir, args.config)

    try:
        cfg = load_pipeline_config(config_path, base_dir=root_dir)
        tc_dir = (
            _resolve_cli_path(root_dir, args.test_cases_dir)
            if args.test_cases_dir is not None
            else cfg.test_cases_dir
        )
        out_dir = (
            _resolve_cli_path(root_dir, args.outputs_dir)
            if args.outputs_dir is not None
            else cfg.outputs_dir
        )
        ver_cfg = cfg.verification
        if args.min_similarity is not None:
            if not (0.0 <= args.min_similarity <= 1.0):
                raise ValueError("--min-similarity must be in [0.0, 1.0].")
            ver_cfg = replace(ver_cfg, min_masked_similarity=args.min_similarity)

        eval_cfg = replace(cfg, test_cases_dir=tc_dir, outputs_dir=out_dir, verification=ver_cfg)
        report = evaluate_directory(tc_dir, out_dir, eval_cfg)

        ratchet: RatchetResult | None = None
        if args.baseline is not None:
            baseline_path = _resolve_cli_path(root_dir, args.baseline)
            baseline_payload: dict[str, Any] = json.loads(baseline_path.read_text(encoding="utf-8"))
            ratchet = compare_against_baseline(report, baseline_payload, tolerance=args.tolerance)

        if args.write_baseline is not None:
            save_json_atomic(_resolve_cli_path(root_dir, args.write_baseline), report.to_dict())
        if args.report_json is not None:
            payload = report.to_dict()
            if ratchet is not None:
                payload["ratchet"] = ratchet.to_dict()
            save_json_atomic(_resolve_cli_path(root_dir, args.report_json), payload)

        print(format_eval_table(report, ratchet=ratchet))

        if report.summary.evaluated_cases == 0:
            return 1
        if args.strict_complete and report.summary.missing_outputs:
            return 1
        if any(not case.passed for case in report.cases):
            return 1
        if ratchet is not None and not ratchet.passed:
            return 1
        return 0
    except (PipelineError, OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"[ERROR] Evaluation failed: {exc}", file=sys.stderr)
        return 2
