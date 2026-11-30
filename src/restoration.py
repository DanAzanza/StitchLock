"""Stage 1-3 Sequential Multi-Defect, 2-Pass Logo & Agentic Self-Refining Restoration."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, replace

import cv2
import numpy as np
from numpy.typing import NDArray

from src.auto_masker import AutoMasker
from src.comfy_client import ComfyQwenBridge
from src.compositor import PixelLockCompositor
from src.models import (
    CaseManifest,
    ConfigurationError,
    CriticIssueType,
    DefectAction,
    DefectTarget,
    DefectVerificationRegion,
    LocalizationResult,
    LogoTwoPassConfig,
    PipelineConfig,
    PixelBBox,
    ReferenceType,
    RefinementAttempt,
    RefinementConfig,
    VerificationMetrics,
    VerificationStatus,
    VLMCriticVerdict,
)
from src.verifier import PixelLockVerifier
from src.vlm_inspector import Qwen3VLInspector
from src.vlm_parsing import build_neutral_verification_focus

LOGGER = logging.getLogger("garment_fix.restoration")
_DEFAULT_LOGO_TWO_PASS = LogoTwoPassConfig()


@dataclass(frozen=True)
class RestorationPassOutput:
    """Aggregated output from sequential single- or multi-defect restoration."""

    localization: LocalizationResult
    restored_roi_rgb: NDArray[np.uint8]
    final_corrected_rgb: NDArray[np.uint8]
    backend_used: str
    defect_regions: tuple[DefectVerificationRegion, ...] = ()


def extract_reference_detail_crop(
    ref_rgb: NDArray[np.uint8], ref_detail_bbox: PixelBBox
) -> NDArray[np.uint8]:
    """Extract the localized reference detail patch defined by ref_detail_bbox."""
    return ref_rgb[
        ref_detail_bbox.y1 : ref_detail_bbox.y2,
        ref_detail_bbox.x1 : ref_detail_bbox.x2,
    ].copy()


def extract_padded_roi(
    image_rgb: NDArray[np.uint8], bbox: PixelBBox, pad_ratio: float = 0.08
) -> NDArray[np.uint8]:
    """Extract a context-padded detail crop around bbox for high-resolution VLM inspection."""
    h, w = image_rgb.shape[:2]
    pad_x = max(8, int(round(w * pad_ratio)))
    pad_y = max(8, int(round(h * pad_ratio)))
    x1 = max(0, bbox.x1 - pad_x)
    y1 = max(0, bbox.y1 - pad_y)
    x2 = min(w, bbox.x2 + pad_x)
    y2 = min(h, bbox.y2 + pad_y)
    return image_rgb[y1:y2, x1:x2].copy()


def build_multi_defect_reference_strip(crops: Sequence[NDArray[np.uint8]]) -> NDArray[np.uint8]:
    """Arrange multiple defect reference crops side by side for visual report insets."""
    if not crops:
        return np.zeros((64, 64, 3), dtype=np.uint8)
    if len(crops) == 1:
        return crops[0].copy()

    target_h = max(64, min(256, max(crop.shape[0] for crop in crops)))
    divider = np.full((target_h, 4, 3), (20, 24, 34), dtype=np.uint8)
    parts: list[NDArray[np.uint8]] = []
    for idx, crop in enumerate(crops):
        ch, cw = crop.shape[:2]
        scale = target_h / float(max(1, ch))
        target_w = max(16, int(round(cw * scale)))
        interp = cv2.INTER_AREA if ch >= target_h else cv2.INTER_LANCZOS4
        resized = np.asarray(cv2.resize(crop, (target_w, target_h), interpolation=interp), np.uint8)
        if idx > 0:
            parts.append(divider)
        parts.append(resized)
    return np.concatenate(parts, axis=1)


def restore_standalone_logo_two_pass(
    *,
    current_rgb: NDArray[np.uint8],
    ref_rgb: NDArray[np.uint8],
    loc: LocalizationResult,
    defect: DefectTarget,
    step_case_id: str,
    masker: AutoMasker,
    bridge: ComfyQwenBridge,
    compositor: PixelLockCompositor,
    logo_two_pass: LogoTwoPassConfig,
    seed_override: int | None = None,
    denoise_override: float | None = None,
) -> tuple[NDArray[np.uint8], str]:
    """Run 2-pass standalone logo restoration: Erase -> 2.5D Surface Precomposite -> Harmonize."""
    erase_kwargs: dict[str, int] = (
        {"seed_override": seed_override} if seed_override is not None else {}
    )
    erased_roi, _ = bridge.restore_detail_roi(
        cropped_model_roi=loc.cropped_model_roi,
        cropped_product_ref=loc.cropped_model_roi,
        cropped_mask_greyscale=loc.cropped_mask_greyscale,
        prompt=logo_two_pass.erase_prompt,
        case_id=f"{step_case_id}_erase",
        denoise_override=logo_two_pass.erase_denoise,
        **erase_kwargs,
    )
    clean_rgb = compositor.composite(
        original_image=current_rgb,
        restored_roi=erased_roi,
        binary_mask=loc.binary_mask,
        feathered_mask=loc.feathered_mask,
        context_bbox=loc.context_bbox,
    )
    subject_mask = bridge.extract_subject_silhouette(clean_rgb, f"{step_case_id}_sil")
    skew = masker.estimate_garment_perspective_skew(
        clean_rgb, loc.target_bbox, subject_mask=subject_mask
    )
    precomp_rgb = masker.build_perspective_logo_precomposite(
        clean_model_rgb=clean_rgb,
        ref_rgb=ref_rgb,
        target_bbox=loc.target_bbox,
        ref_detail_bbox=loc.ref_detail_bbox,
        perspective_skew=skew,
        binary_mask=loc.binary_mask,
        original_model_rgb=current_rgb,
        subject_mask=subject_mask,
    )
    cb = loc.context_bbox
    harmonize_roi = precomp_rgb[cb.y1 : cb.y2, cb.x1 : cb.x2].copy()
    harmonize_denoise = (
        logo_two_pass.harmonize_denoise if denoise_override is None else float(denoise_override)
    )
    return bridge.restore_detail_roi(
        cropped_model_roi=harmonize_roi,
        cropped_product_ref=loc.cropped_product_ref,
        cropped_mask_greyscale=loc.cropped_mask_greyscale,
        prompt=defect.edit_prompt,
        case_id=f"{step_case_id}_harmonize",
        denoise_override=harmonize_denoise,
        **erase_kwargs,
    )


def execute_multi_defect_restoration(
    *,
    original_model_rgb: NDArray[np.uint8],
    ref_rgb: NDArray[np.uint8],
    base_manifest: CaseManifest,
    defects: Sequence[DefectTarget],
    masker: AutoMasker,
    bridge: ComfyQwenBridge,
    compositor: PixelLockCompositor,
    detection_prefix: str = "",
    logo_two_pass: LogoTwoPassConfig = _DEFAULT_LOGO_TWO_PASS,
    seed_override: int | None = None,
    denoise_override: float | None = None,
) -> RestorationPassOutput:
    """Sequentially localize, repair, and composite one or more separated defects."""
    if not defects:
        raise ConfigurationError(
            f"Cannot execute restoration for '{base_manifest.case_id}': "
            "zero defect targets supplied."
        )

    height, width = original_model_rgb.shape[:2]
    current_rgb = original_model_rgb.copy()
    union_binary_mask = np.zeros((height, width), dtype=np.uint8)
    union_feathered_mask = np.zeros((height, width), dtype=np.float32)

    last_loc: LocalizationResult | None = None
    last_restored_roi = original_model_rgb.copy()
    backend_used = ""
    defect_regions: list[DefectVerificationRegion] = []
    total = len(defects)

    for idx, defect in enumerate(defects, start=1):
        step_manifest = replace(
            base_manifest,
            target_detail=defect.defect_summary,
            model_target_box=defect.model_target_box,
            reference_detail_box=defect.reference_detail_box,
            prompt=defect.edit_prompt,
            action=defect.action,
        )
        loc = masker.localize_and_mask(
            model_rgb=current_rgb,
            ref_rgb=ref_rgb,
            manifest=step_manifest,
        )
        step_case_id = f"{base_manifest.case_id}_d{idx}" if total > 1 else base_manifest.case_id
        use_logo_two_pass = (
            base_manifest.reference_type == ReferenceType.LOGO
            and total == 1
            and defect.action != DefectAction.ERASE
        )
        if use_logo_two_pass:
            restored_roi_rgb, backend_used = restore_standalone_logo_two_pass(
                current_rgb=current_rgb,
                ref_rgb=ref_rgb,
                loc=loc,
                defect=defect,
                step_case_id=step_case_id,
                masker=masker,
                bridge=bridge,
                compositor=compositor,
                logo_two_pass=logo_two_pass,
                seed_override=seed_override,
                denoise_override=denoise_override,
            )
        else:
            extra_kwargs: dict[str, int] = (
                {"seed_override": seed_override} if seed_override is not None else {}
            )
            restored_roi_rgb, backend_used = bridge.restore_detail_roi(
                cropped_model_roi=loc.cropped_model_roi,
                cropped_product_ref=loc.cropped_product_ref,
                cropped_mask_greyscale=loc.cropped_mask_greyscale,
                prompt=defect.edit_prompt,
                case_id=step_case_id,
                denoise_override=denoise_override,
                **extra_kwargs,
            )

        current_rgb = compositor.composite(
            original_image=current_rgb,
            restored_roi=restored_roi_rgb,
            binary_mask=loc.binary_mask,
            feathered_mask=loc.feathered_mask,
            context_bbox=loc.context_bbox,
        )
        union_binary_mask = np.maximum(union_binary_mask, loc.binary_mask)
        union_feathered_mask = np.maximum(union_feathered_mask, loc.feathered_mask)
        defect_regions.append(
            DefectVerificationRegion(
                defect_summary=defect.defect_summary,
                binary_mask=loc.binary_mask.copy(),
                target_bbox=loc.target_bbox,
                ref_detail_bbox=loc.ref_detail_bbox,
                reference_crop=extract_reference_detail_crop(ref_rgb, loc.ref_detail_bbox),
            )
        )
        last_loc = loc
        last_restored_roi = restored_roi_rgb

    if last_loc is None:
        raise ConfigurationError(
            f"Restoration loop produced no localization for '{base_manifest.case_id}'."
        )

    # Enforce global hard pixel-lock relative to original_model_rgb outside union_binary_mask
    final_corrected_rgb = np.where(
        union_binary_mask[..., None] > 0, current_rgb, original_model_rgb
    )
    cleaned_feather = np.where(union_binary_mask > 0, union_feathered_mask, np.float32(0.0))
    base_method = (
        f"{detection_prefix} + {last_loc.detection_method}"
        if detection_prefix
        else last_loc.detection_method
    )
    detection_method = f"{base_method} ({total} defects)" if total > 1 else base_method
    aggregated_ref = (
        build_multi_defect_reference_strip([region.reference_crop for region in defect_regions])
        if total > 1
        else last_loc.cropped_product_ref
    )
    aggregated_loc = LocalizationResult(
        binary_mask=union_binary_mask,
        feathered_mask=cleaned_feather,
        cropped_model_roi=original_model_rgb.copy(),
        cropped_product_ref=aggregated_ref,
        cropped_mask_greyscale=np.clip(np.round(cleaned_feather * 255.0), 0, 255).astype(np.uint8),
        context_bbox=last_loc.context_bbox,
        target_bbox=last_loc.target_bbox,
        ref_detail_bbox=last_loc.ref_detail_bbox,
        detection_method=detection_method,
    )
    return RestorationPassOutput(
        localization=aggregated_loc,
        restored_roi_rgb=last_restored_roi,
        final_corrected_rgb=final_corrected_rgb,
        backend_used=backend_used,
        defect_regions=tuple(defect_regions),
    )


def build_adaptive_retry_params(
    base_prompt: str,
    verdict: VLMCriticVerdict,
    attempt_idx: int,
    base_seed: int,
    config: RefinementConfig,
) -> tuple[str, int, float | None]:
    """Compute adapted prompt, seed, and denoise for an agentic self-refinement retry."""
    next_seed = base_seed + attempt_idx * config.seed_stride
    next_denoise = (
        config.lighting_denoise
        if verdict.issue_type == CriticIssueType.COLOR_LIGHTING
        else config.typography_denoise
    )
    guidance = verdict.corrective_instruction.strip() or verdict.reason.strip()
    clean_base = base_prompt.split(" CRITICAL FIX:", 1)[0].rstrip()
    adapted_prompt = f"{clean_base} CRITICAL FIX: {guidance}" if guidance else clean_base
    return adapted_prompt, next_seed, next_denoise


def _candidate_rank(metrics: VerificationMetrics, critic_passed: bool) -> tuple[int, int, float]:
    return (
        1 if critic_passed else 0,
        1 if metrics.passed else 0,
        float(metrics.masked_reference_similarity or 0.0),
    )


def run_self_refining_restoration(
    *,
    original_model_rgb: NDArray[np.uint8],
    ref_rgb: NDArray[np.uint8],
    manifest: CaseManifest,
    defects: Sequence[DefectTarget],
    masker: AutoMasker,
    bridge: ComfyQwenBridge,
    compositor: PixelLockCompositor,
    verifier: PixelLockVerifier,
    inspector: Qwen3VLInspector | None,
    active_server: str | None,
    config: PipelineConfig,
    detection_prefix: str = "",
) -> tuple[RestorationPassOutput, VerificationMetrics]:
    """Execute initial restoration and optionally refine via Qwen3-VL critic feedback."""
    base_seed = config.comfyui.seed
    restoration = execute_multi_defect_restoration(
        original_model_rgb=original_model_rgb,
        ref_rgb=ref_rgb,
        base_manifest=manifest,
        defects=defects,
        masker=masker,
        bridge=bridge,
        compositor=compositor,
        detection_prefix=detection_prefix,
        logo_two_pass=config.logo_two_pass,
    )
    metrics = verifier.verify(
        case_id=manifest.case_id,
        original_image=original_model_rgb,
        final_image=restoration.final_corrected_rgb,
        binary_mask=restoration.localization.binary_mask,
        backend_used=restoration.backend_used,
        detection_method=restoration.localization.detection_method,
        reference_crop=extract_reference_detail_crop(
            ref_rgb, restoration.localization.ref_detail_bbox
        ),
        defect_regions=restoration.defect_regions,
    )
    if not config.refinement.enabled:
        return restoration, metrics

    if inspector is None or active_server is None:
        LOGGER.warning(
            "Self-refinement enabled for '%s' but inspector or ComfyUI server unavailable; "
            "failing closed.",
            manifest.case_id,
        )
        attempt = RefinementAttempt(
            attempt=1,
            seed=base_seed,
            denoise=None,
            prompt=defects[0].edit_prompt,
            masked_similarity=metrics.masked_reference_similarity,
            critic_passed=False,
            issue_type=CriticIssueType.UNKNOWN.value,
            reason="Inspector or ComfyUI server unavailable.",
        )
        return restoration, replace(
            metrics,
            passed=False,
            status=VerificationStatus.FAIL,
            vlm_post_check_passed=False,
            refinement_history=(attempt,),
        )

    attempts: list[RefinementAttempt] = []
    verdict = _evaluate_candidate_critic(
        inspector=inspector,
        active_server=active_server,
        manifest=manifest,
        final_corrected_rgb=restoration.final_corrected_rgb,
        ref_rgb=ref_rgb,
        localization=restoration.localization,
        defect_count=len(defects),
        attempt_idx=1,
    )
    attempts.append(
        RefinementAttempt(
            attempt=1,
            seed=base_seed,
            denoise=None,
            prompt=defects[0].edit_prompt,
            masked_similarity=metrics.masked_reference_similarity,
            critic_passed=verdict.passed,
            issue_type=verdict.issue_type.value,
            reason=verdict.reason,
        )
    )

    best_restoration = restoration
    best_metrics = metrics
    best_critic_passed = verdict.passed
    current_verdict = verdict

    for retry_idx in range(1, config.refinement.max_retries + 1):
        if best_critic_passed and best_metrics.passed:
            break
        adapted_defects: list[DefectTarget] = []
        next_seed = base_seed
        next_denoise: float | None = None
        for d in defects:
            adapted_prompt, next_seed, next_denoise = build_adaptive_retry_params(
                base_prompt=d.edit_prompt,
                verdict=current_verdict,
                attempt_idx=retry_idx,
                base_seed=base_seed,
                config=config.refinement,
            )
            adapted_defects.append(replace(d, edit_prompt=adapted_prompt))

        cand_restoration = execute_multi_defect_restoration(
            original_model_rgb=original_model_rgb,
            ref_rgb=ref_rgb,
            base_manifest=manifest,
            defects=adapted_defects,
            masker=masker,
            bridge=bridge,
            compositor=compositor,
            detection_prefix=detection_prefix,
            logo_two_pass=config.logo_two_pass,
            seed_override=next_seed,
            denoise_override=next_denoise,
        )
        cand_metrics = verifier.verify(
            case_id=manifest.case_id,
            original_image=original_model_rgb,
            final_image=cand_restoration.final_corrected_rgb,
            binary_mask=cand_restoration.localization.binary_mask,
            backend_used=cand_restoration.backend_used,
            detection_method=cand_restoration.localization.detection_method,
            reference_crop=extract_reference_detail_crop(
                ref_rgb, cand_restoration.localization.ref_detail_bbox
            ),
            defect_regions=cand_restoration.defect_regions,
        )
        current_verdict = _evaluate_candidate_critic(
            inspector=inspector,
            active_server=active_server,
            manifest=manifest,
            final_corrected_rgb=cand_restoration.final_corrected_rgb,
            ref_rgb=ref_rgb,
            localization=cand_restoration.localization,
            defect_count=len(adapted_defects),
            attempt_idx=retry_idx + 1,
        )
        attempts.append(
            RefinementAttempt(
                attempt=retry_idx + 1,
                seed=next_seed,
                denoise=next_denoise,
                prompt=adapted_defects[0].edit_prompt,
                masked_similarity=cand_metrics.masked_reference_similarity,
                critic_passed=current_verdict.passed,
                issue_type=current_verdict.issue_type.value,
                reason=current_verdict.reason,
            )
        )
        if _candidate_rank(cand_metrics, current_verdict.passed) > _candidate_rank(
            best_metrics, best_critic_passed
        ):
            best_restoration = cand_restoration
            best_metrics = cand_metrics
            best_critic_passed = current_verdict.passed

    final_passed = bool(best_metrics.passed and best_critic_passed)
    final_metrics = replace(
        best_metrics,
        passed=final_passed,
        status=VerificationStatus.PASS if final_passed else VerificationStatus.FAIL,
        vlm_post_check_passed=best_critic_passed,
        refinement_history=tuple(attempts),
    )
    return best_restoration, final_metrics


def _evaluate_candidate_critic(
    *,
    inspector: Qwen3VLInspector,
    active_server: str,
    manifest: CaseManifest,
    final_corrected_rgb: NDArray[np.uint8],
    ref_rgb: NDArray[np.uint8],
    localization: LocalizationResult,
    defect_count: int,
    attempt_idx: int,
) -> VLMCriticVerdict:
    if defect_count == 1:
        repaired_view = extract_padded_roi(final_corrected_rgb, localization.target_bbox)
        ref_view = extract_padded_roi(ref_rgb, localization.ref_detail_bbox)
    else:
        repaired_view = final_corrected_rgb
        ref_view = ref_rgb
    return inspector.critique_repaired_detail(
        repaired_rgb=repaired_view,
        ref_rgb=ref_view,
        target_detail=build_neutral_verification_focus(
            manifest.garment_category, manifest.target_detail
        ),
        case_id=f"{manifest.case_id}_try{attempt_idx}",
        server_url=active_server,
        reference_type=manifest.reference_type,
    )
