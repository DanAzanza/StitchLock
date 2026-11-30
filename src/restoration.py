"""Stage 1-3 Sequential Multi-Defect & 2-Pass Standalone Logo Restoration Strategy."""

from __future__ import annotations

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
    DefectAction,
    DefectTarget,
    DefectVerificationRegion,
    LocalizationResult,
    LogoTwoPassConfig,
    PixelBBox,
    ReferenceType,
)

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
) -> tuple[NDArray[np.uint8], str]:
    """Run 2-pass standalone logo restoration: Erase -> 2.5D Surface Precomposite -> Harmonize."""
    erased_roi, _ = bridge.restore_detail_roi(
        cropped_model_roi=loc.cropped_model_roi,
        cropped_product_ref=loc.cropped_model_roi,
        cropped_mask_greyscale=loc.cropped_mask_greyscale,
        prompt=logo_two_pass.erase_prompt,
        case_id=f"{step_case_id}_erase",
        denoise_override=logo_two_pass.erase_denoise,
    )
    clean_rgb = compositor.composite(
        original_image=current_rgb,
        restored_roi=erased_roi,
        binary_mask=loc.binary_mask,
        feathered_mask=loc.feathered_mask,
        context_bbox=loc.context_bbox,
    )
    skew = masker.estimate_garment_perspective_skew(clean_rgb, loc.target_bbox)
    precomp_rgb = masker.build_perspective_logo_precomposite(
        clean_model_rgb=clean_rgb,
        ref_rgb=ref_rgb,
        target_bbox=loc.target_bbox,
        ref_detail_bbox=loc.ref_detail_bbox,
        perspective_skew=skew,
        binary_mask=loc.binary_mask,
        original_model_rgb=current_rgb,
    )
    cb = loc.context_bbox
    harmonize_roi = precomp_rgb[cb.y1 : cb.y2, cb.x1 : cb.x2].copy()
    return bridge.restore_detail_roi(
        cropped_model_roi=harmonize_roi,
        cropped_product_ref=loc.cropped_product_ref,
        cropped_mask_greyscale=loc.cropped_mask_greyscale,
        prompt=defect.edit_prompt,
        case_id=f"{step_case_id}_harmonize",
        denoise_override=logo_two_pass.harmonize_denoise,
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
            )
        else:
            restored_roi_rgb, backend_used = bridge.restore_detail_roi(
                cropped_model_roi=loc.cropped_model_roi,
                cropped_product_ref=loc.cropped_product_ref,
                cropped_mask_greyscale=loc.cropped_mask_greyscale,
                prompt=defect.edit_prompt,
                case_id=step_case_id,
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
