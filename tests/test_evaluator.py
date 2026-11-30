"""Tests for the StitchLocker reproducible evaluation harness and baseline ratchet."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image
from src.evaluator import (
    CaseEvalResult,
    EvalReport,
    EvalSummary,
    compare_against_baseline,
    compute_template_ncc,
    evaluate_directory,
    format_eval_table,
)
from src.evaluator import (
    main as eval_main,
)
from src.models import PipelineConfig, VerificationStatus, load_pipeline_config

ROOT_DIR = Path(__file__).resolve().parent.parent


def _draw_wordmark_garment(text: str, *, second_text: str | None = None) -> NDArray[np.uint8]:
    img = np.full((256, 256, 3), (26, 36, 58), dtype=np.uint8)
    cv2.putText(img, text, (56, 95), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (245, 245, 245), 3, cv2.LINE_AA)
    if second_text is not None:
        cv2.putText(
            img,
            second_text,
            (56, 200),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (245, 245, 245),
            3,
            cv2.LINE_AA,
        )
    return img


def _build_eval_config(tmp_path: Path, *, min_sim: float = 0.55) -> PipelineConfig:
    base = load_pipeline_config(ROOT_DIR / "config.yaml", base_dir=ROOT_DIR)
    return replace(
        base,
        test_cases_dir=tmp_path / "test_cases",
        outputs_dir=tmp_path / "outputs",
        verification=replace(base.verification, min_masked_similarity=min_sim),
    )


def test_evaluate_directory_single_multi_and_no_defect(tmp_path: Path) -> None:
    cfg = _build_eval_config(tmp_path)
    tc_dir = cfg.test_cases_dir
    out_dir = cfg.outputs_dir
    reports_dir = out_dir / "_reports"
    tc_dir.mkdir(parents=True)
    reports_dir.mkdir(parents=True)

    # Case 1: Single defect repaired cleanly
    orig_single = _draw_wordmark_garment("KROVX")
    ref_single = _draw_wordmark_garment("KOVA")
    Image.fromarray(orig_single).save(tc_dir / "single_case.png")
    Image.fromarray(ref_single).save(tc_dir / "single_case_reference.png")
    Image.fromarray(ref_single).save(out_dir / "single_case.png")
    (reports_dir / "single_case_vlm_inspection.json").write_text(
        json.dumps(
            {
                "has_defect": True,
                "defects": [
                    {
                        "defect_summary": "Chest typo",
                        "action": "replace",
                        "model_target_box": [0.18, 0.22, 0.82, 0.45],
                        "reference_detail_box": [0.18, 0.22, 0.82, 0.45],
                        "edit_prompt": "Edit <image1>: Replace KROVX with KOVA from <image2>.",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    # Case 2: Multi-defect (2 regions) repaired cleanly
    orig_multi = _draw_wordmark_garment("KROVX", second_text="BADGE")
    ref_multi = _draw_wordmark_garment("KOVA", second_text="PRIME")
    Image.fromarray(orig_multi).save(tc_dir / "multi_case.png")
    Image.fromarray(ref_multi).save(tc_dir / "multi_case_reference.png")
    Image.fromarray(ref_multi).save(out_dir / "multi_case.png")
    (reports_dir / "multi_case_vlm_inspection.json").write_text(
        json.dumps(
            {
                "has_defect": True,
                "defects": [
                    {
                        "defect_summary": "Upper typo",
                        "action": "replace",
                        "model_target_box": [0.18, 0.22, 0.82, 0.45],
                        "reference_detail_box": [0.18, 0.22, 0.82, 0.45],
                        "edit_prompt": "Edit <image1>: Replace upper text with <image2>.",
                    },
                    {
                        "defect_summary": "Lower typo",
                        "action": "replace",
                        "model_target_box": [0.18, 0.62, 0.82, 0.86],
                        "reference_detail_box": [0.18, 0.62, 0.82, 0.86],
                        "edit_prompt": "Edit <image1>: Replace lower text with <image2>.",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    # Case 3: NO_DEFECT untouched pair
    clean_img = _draw_wordmark_garment("KOVA")
    Image.fromarray(clean_img).save(tc_dir / "clean_case.png")
    Image.fromarray(clean_img).save(tc_dir / "clean_case_reference.png")
    Image.fromarray(clean_img).save(out_dir / "clean_case.png")
    (reports_dir / "clean_case_vlm_inspection.json").write_text(
        json.dumps({"has_defect": False, "defects": []}),
        encoding="utf-8",
    )

    # Case 4: Missing output pair
    Image.fromarray(clean_img).save(tc_dir / "missing_case.png")
    Image.fromarray(clean_img).save(tc_dir / "missing_case_reference.png")

    report = evaluate_directory(tc_dir, out_dir, cfg)
    assert report.summary.total_discovered == 4
    assert report.summary.evaluated_cases == 3
    assert report.summary.missing_outputs == ("missing_case",)
    assert report.summary.passed_cases == 3
    assert report.summary.pixel_locked_cases == 3

    by_id = {c.case_id: c for c in report.cases}
    single = by_id["single_case"]
    assert single.status == VerificationStatus.PASS
    assert single.after_similarity is not None and single.before_similarity is not None
    assert single.after_similarity > single.before_similarity
    assert single.similarity_delta is not None and single.similarity_delta > 0.0
    assert single.template_ncc is not None and single.template_ncc > 0.80

    multi = by_id["multi_case"]
    assert multi.defect_count == 2
    assert len(multi.per_defect_similarities) == 2
    assert multi.after_similarity == min(multi.per_defect_similarities)

    clean = by_id["clean_case"]
    assert clean.status == VerificationStatus.NO_DEFECT
    assert clean.passed is True
    assert clean.after_similarity is None

    table = format_eval_table(report)
    assert "single_case" in table and "NO_DEFECT" in table and "missing_case" in table


def test_baseline_ratchet_and_cli_exit_codes(tmp_path: Path) -> None:
    cfg = _build_eval_config(tmp_path)
    tc_dir = cfg.test_cases_dir
    out_dir = cfg.outputs_dir
    reports_dir = out_dir / "_reports"
    tc_dir.mkdir(parents=True)
    reports_dir.mkdir(parents=True)

    orig = _draw_wordmark_garment("KROVX")
    ref = _draw_wordmark_garment("KOVA")
    Image.fromarray(orig).save(tc_dir / "case_a.png")
    Image.fromarray(ref).save(tc_dir / "case_a_reference.png")
    Image.fromarray(ref).save(out_dir / "case_a.png")
    (reports_dir / "case_a_vlm_inspection.json").write_text(
        json.dumps(
            {
                "has_defect": True,
                "defects": [
                    {
                        "defect_summary": "Chest typo",
                        "action": "replace",
                        "model_target_box": [0.18, 0.22, 0.82, 0.45],
                        "reference_detail_box": [0.18, 0.22, 0.82, 0.45],
                        "edit_prompt": "Edit <image1>: Replace with <image2>.",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    baseline_path = tmp_path / "baseline.json"
    report_path = tmp_path / "eval_report.json"

    # Write baseline via CLI
    rc = eval_main(
        [
            "--config",
            str(ROOT_DIR / "config.yaml"),
            "--test-cases-dir",
            str(tc_dir),
            "--outputs-dir",
            str(out_dir),
            "--min-similarity",
            "0.55",
            "--write-baseline",
            str(baseline_path),
            "--report-json",
            str(report_path),
            "--strict-complete",
        ]
    )
    assert rc == 0
    assert baseline_path.is_file()
    assert report_path.is_file()

    # Re-run against baseline -> passes
    rc_baseline = eval_main(
        [
            "--config",
            str(ROOT_DIR / "config.yaml"),
            "--test-cases-dir",
            str(tc_dir),
            "--outputs-dir",
            str(out_dir),
            "--min-similarity",
            "0.55",
            "--baseline",
            str(baseline_path),
            "--report-json",
            str(report_path),
        ]
    )
    assert rc_baseline == 0
    saved_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert saved_report["ratchet"]["passed"] is True

    # Tamper 1 unmasked pixel -> pixel-lock regression caught by ratchet (exit 1)
    tampered = ref.copy()
    tampered[2, 2, 0] = (int(tampered[2, 2, 0]) + 10) % 256
    Image.fromarray(tampered).save(out_dir / "case_a.png")
    rc_tamper = eval_main(
        [
            "--config",
            str(ROOT_DIR / "config.yaml"),
            "--test-cases-dir",
            str(tc_dir),
            "--outputs-dir",
            str(out_dir),
            "--min-similarity",
            "0.55",
            "--baseline",
            str(baseline_path),
        ]
    )
    assert rc_tamper == 1

    # Missing baseline case triggers regression
    baseline_dict = json.loads(baseline_path.read_text(encoding="utf-8"))
    baseline_dict["cases"].append({"case_id": "removed_case", "passed": True, "pixel_locked": True})
    ratchet_missing = compare_against_baseline(
        evaluate_directory(tc_dir, out_dir, cfg), baseline_dict
    )
    assert ratchet_missing.passed is False
    assert any("removed_case" in msg for msg in ratchet_missing.regressions)

    # Strict complete fails when an output is missing
    Image.fromarray(orig).save(tc_dir / "pending_case.png")
    Image.fromarray(ref).save(tc_dir / "pending_case_reference.png")
    assert (
        eval_main(
            [
                "--config",
                str(ROOT_DIR / "config.yaml"),
                "--test-cases-dir",
                str(tc_dir),
                "--outputs-dir",
                str(out_dir),
                "--strict-complete",
            ]
        )
        == 1
    )

    # Invalid --min-similarity returns exit code 2
    assert (
        eval_main(
            [
                "--config",
                str(ROOT_DIR / "config.yaml"),
                "--min-similarity",
                "1.5",
            ]
        )
        == 2
    )

    # Degenerate flat patch yields 0.0 template NCC
    flat = np.full((32, 32, 3), 120, dtype=np.uint8)
    assert compute_template_ncc(flat, flat) == 0.0


def test_evaluator_fallback_paths_and_ratchet_regressions(tmp_path: Path) -> None:
    """Verify fallback masks, similarity drop, PASS->NO_DEFECT ratchet, and malformed inputs."""
    cfg = _build_eval_config(tmp_path, min_sim=0.10)
    tc_dir = cfg.test_cases_dir
    out_dir = cfg.outputs_dir
    tc_dir.mkdir(parents=True)
    out_dir.mkdir(parents=True)

    # 1. Empty outputs dir returns CLI exit code 1
    assert (
        eval_main(
            [
                "--config",
                str(ROOT_DIR / "config.yaml"),
                "--test-cases-dir",
                str(tc_dir),
                "--outputs-dir",
                str(out_dir),
            ]
        )
        == 1
    )

    # 2. Case with sidecar manifest ROI (no VLM JSON)
    orig = _draw_wordmark_garment("KROVX")
    ref = _draw_wordmark_garment("KOVA")
    Image.fromarray(orig).save(tc_dir / "sidecar_case.png")
    Image.fromarray(ref).save(tc_dir / "sidecar_case_reference.png")
    (tc_dir / "sidecar_case.json").write_text(
        json.dumps(
            {
                "model_target_box": [0.18, 0.22, 0.82, 0.45],
                "reference_detail_box": [0.18, 0.22, 0.82, 0.45],
            }
        ),
        encoding="utf-8",
    )
    Image.fromarray(ref).save(out_dir / "sidecar_case.png")

    # 3. Case without VLM JSON and without sidecar ROI -> inferred_diff_mask fallback
    Image.fromarray(orig).save(tc_dir / "diff_case.png")
    Image.fromarray(ref).save(tc_dir / "diff_case_reference.png")
    diff_out = orig.copy()
    diff_out[55:105, 50:200] = ref[55:105, 50:200]
    Image.fromarray(diff_out).save(out_dir / "diff_case.png")

    report = evaluate_directory(tc_dir, out_dir, cfg)
    assert report.summary.evaluated_cases == 2
    assert report.summary.passed_cases == 2

    # 4. Similarity drop > tolerance triggers baseline ratchet failure
    baseline_data = report.to_dict()
    degraded_out = orig.copy()
    degraded_out[65:75, 60:120] = (120, 130, 140)
    Image.fromarray(degraded_out).save(out_dir / "diff_case.png")
    degraded_report = evaluate_directory(tc_dir, out_dir, cfg)
    ratchet_drop = compare_against_baseline(degraded_report, baseline_data, tolerance=0.02)
    assert ratchet_drop.passed is False
    assert any("after_similarity" in msg for msg in ratchet_drop.regressions)

    # 5. PASS -> NO_DEFECT regression (output identical to input) caught by ratchet
    Image.fromarray(orig).save(out_dir / "diff_case.png")
    no_defect_report = evaluate_directory(tc_dir, out_dir, cfg)
    ratchet_nodef = compare_against_baseline(no_defect_report, baseline_data)
    assert ratchet_nodef.passed is False
    assert any("NO_DEFECT" in msg for msg in ratchet_nodef.regressions)

    # 6. 100% full-frame corrupted output (0 unmasked pixels) records FAIL instead of crashing
    full_corrupt = np.clip(orig.astype(np.int16) + 25, 0, 255).astype(np.uint8)
    Image.fromarray(full_corrupt).save(out_dir / "diff_case.png")
    corrupt_report = evaluate_directory(tc_dir, out_dir, cfg)
    corrupt_case = next(c for c in corrupt_report.cases if c.case_id == "diff_case")
    assert corrupt_case.passed is False
    assert corrupt_case.pixel_locked is False

    # 7. Malformed baseline JSON (list or missing 'cases') returns CLI exit code 2
    bad_baseline = tmp_path / "bad_baseline.json"
    bad_baseline.write_text("[1, 2, 3]", encoding="utf-8")
    assert (
        eval_main(
            [
                "--config",
                str(ROOT_DIR / "config.yaml"),
                "--test-cases-dir",
                str(tc_dir),
                "--outputs-dir",
                str(out_dir),
                "--baseline",
                str(bad_baseline),
            ]
        )
        == 2
    )

    # 8. Output shape mismatch raises VerificationError -> CLI exit code 2
    Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8)).save(out_dir / "diff_case.png")
    assert (
        eval_main(
            [
                "--config",
                str(ROOT_DIR / "config.yaml"),
                "--test-cases-dir",
                str(tc_dir),
                "--outputs-dir",
                str(out_dir),
            ]
        )
        == 2
    )


def test_checked_in_eval_baseline_schema_and_self_ratchet() -> None:
    """Verify docs/eval_baseline.json conforms to schema and passes baseline self-ratchet."""
    baseline_path = ROOT_DIR / "docs" / "eval_baseline.json"
    assert baseline_path.is_file()
    raw = json.loads(baseline_path.read_text(encoding="utf-8"))
    assert isinstance(raw, dict)
    summary_raw = raw["summary"]
    cases_raw = raw["cases"]
    assert isinstance(cases_raw, list) and len(cases_raw) >= 7
    assert summary_raw["passed_cases"] == summary_raw["evaluated_cases"]
    assert summary_raw["pixel_locked_cases"] == summary_raw["evaluated_cases"]

    cases = tuple(
        CaseEvalResult(
            case_id=str(c["case_id"]),
            status=VerificationStatus(str(c["status"])),
            passed=bool(c["passed"]),
            pixel_locked=bool(c["pixel_locked"]),
            unmasked_max_abs_diff=int(c["unmasked_max_abs_diff"]),
            unmasked_ssim=float(c["unmasked_ssim"]),
            defect_count=int(c["defect_count"]),
            before_similarity=(
                float(c["before_similarity"]) if c["before_similarity"] is not None else None
            ),
            after_similarity=(
                float(c["after_similarity"]) if c["after_similarity"] is not None else None
            ),
            similarity_delta=(
                float(c["similarity_delta"]) if c["similarity_delta"] is not None else None
            ),
            per_defect_similarities=tuple(float(x) for x in c.get("per_defect_similarities", [])),
            template_ncc=(float(c["template_ncc"]) if c.get("template_ncc") is not None else None),
        )
        for c in cases_raw
    )
    summary = EvalSummary(
        total_discovered=int(summary_raw["total_discovered"]),
        evaluated_cases=int(summary_raw["evaluated_cases"]),
        missing_outputs=tuple(str(x) for x in summary_raw.get("missing_outputs", [])),
        passed_cases=int(summary_raw["passed_cases"]),
        pixel_locked_cases=int(summary_raw["pixel_locked_cases"]),
        pass_rate=float(summary_raw["pass_rate"]),
        pixel_lock_rate=float(summary_raw["pixel_lock_rate"]),
        mean_after_similarity=(
            float(summary_raw["mean_after_similarity"])
            if summary_raw.get("mean_after_similarity") is not None
            else None
        ),
        min_after_similarity=(
            float(summary_raw["min_after_similarity"])
            if summary_raw.get("min_after_similarity") is not None
            else None
        ),
        mean_similarity_delta=(
            float(summary_raw["mean_similarity_delta"])
            if summary_raw.get("mean_similarity_delta") is not None
            else None
        ),
        mean_template_ncc=(
            float(summary_raw["mean_template_ncc"])
            if summary_raw.get("mean_template_ncc") is not None
            else None
        ),
    )
    ratchet = compare_against_baseline(EvalReport(summary=summary, cases=cases), raw)
    assert ratchet.passed is True
    assert ratchet.regressions == ()
