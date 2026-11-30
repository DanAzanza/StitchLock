"""Stage 4: Automated Pixel-Lock Verification Gate and 4-Panel Visual Report Generator."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

from src.models import (
    DefectVerificationRegion,
    VerificationConfig,
    VerificationError,
    VerificationMetrics,
    VerificationStatus,
)


class PixelLockVerifier:
    """Verifies zero pixel alteration outside the binary mask and generates visual proof."""

    def __init__(self, config: VerificationConfig) -> None:
        self._config = config

    def verify(
        self,
        case_id: str,
        original_image: NDArray[np.uint8],
        final_image: NDArray[np.uint8],
        binary_mask: NDArray[np.uint8],
        backend_used: str = "unknown",
        detection_method: str = "unknown",
        reference_crop: NDArray[np.uint8] | None = None,
        defect_regions: Sequence[DefectVerificationRegion] | None = None,
    ) -> VerificationMetrics:
        """Compute exact pixel-wise verification metrics outside and inside the mask."""
        self._validate_inputs(original_image, final_image, binary_mask)

        height, width = original_image.shape[:2]
        total_pixels = int(height * width)
        unmasked_bool = binary_mask == 0
        masked_bool = binary_mask > 0

        unmasked_pixels = int(np.count_nonzero(unmasked_bool))
        masked_pixels = int(np.count_nonzero(masked_bool))
        if unmasked_pixels == 0 or masked_pixels == 0:
            raise VerificationError(
                f"Invalid binary_mask for case '{case_id}': "
                f"unmasked_pixels={unmasked_pixels}, masked_pixels={masked_pixels}. "
                "Both masked and unmasked regions must be non-empty."
            )

        abs_diff = np.abs(original_image.astype(np.int16) - final_image.astype(np.int16))
        pixel_max_channel_diff = np.max(abs_diff, axis=2)

        # Unmasked region metrics
        unmasked_diffs = pixel_max_channel_diff[unmasked_bool]
        unmasked_max_abs_diff = int(np.max(unmasked_diffs))
        unmasked_changed_count = int(np.count_nonzero(unmasked_diffs > 0))
        unmasked_changed_pct = (unmasked_changed_count / float(unmasked_pixels)) * 100.0

        unmasked_mse = float(np.mean(abs_diff[unmasked_bool].astype(np.float64) ** 2))
        unmasked_psnr = (
            100.0 if unmasked_mse == 0.0 else float(10.0 * np.log10((255.0**2) / unmasked_mse))
        )
        unmasked_ssim = self._compute_unmasked_ssim(original_image, final_image, unmasked_bool)

        # Masked region metrics (ensure non-degenerate restoration aligned with reference)
        masked_diffs = pixel_max_channel_diff[masked_bool]
        masked_mean_abs_diff = float(np.mean(abs_diff[masked_bool]))
        masked_changed_count = int(np.count_nonzero(masked_diffs > 0))

        unmasked_ok = self._check_unmasked_ok(
            unmasked_max_abs_diff, unmasked_changed_count, unmasked_ssim
        )

        if defect_regions:
            min_sim = self._config.min_masked_similarity
            per_defect_sims, per_defect_ok = self._verify_defect_regions(
                case_id=case_id,
                original_image=original_image,
                final_image=final_image,
                pixel_max_channel_diff=pixel_max_channel_diff,
                defect_regions=defect_regions,
                min_sim=min_sim,
            )
            masked_ref_sim = min(per_defect_sims)
            masked_ok = masked_changed_count > 0 and per_defect_ok
        else:
            masked_ref_sim = self.compute_masked_reference_similarity(
                original_image=original_image,
                final_image=final_image,
                masked_bool=masked_bool,
                reference_crop=reference_crop,
            )
            per_defect_sims = (masked_ref_sim,) if reference_crop is not None else ()
            min_sim = self._config.min_masked_similarity if reference_crop is not None else 0.01
            masked_ok = (
                masked_changed_count > 0 and masked_ref_sim >= min_sim and masked_ref_sim > 0.0
            )

        passed = bool(unmasked_ok and masked_ok)
        status = VerificationStatus.PASS if passed else VerificationStatus.FAIL

        return VerificationMetrics(
            case_id=case_id,
            passed=passed,
            unmasked_max_abs_diff=unmasked_max_abs_diff,
            unmasked_changed_pixels_count=unmasked_changed_count,
            unmasked_changed_pixels_pct=unmasked_changed_pct,
            unmasked_psnr=unmasked_psnr,
            unmasked_ssim=unmasked_ssim,
            masked_mean_abs_diff=masked_mean_abs_diff,
            masked_changed_pixels_count=masked_changed_count,
            total_pixels=total_pixels,
            unmasked_pixels=unmasked_pixels,
            masked_pixels=masked_pixels,
            backend_used=backend_used,
            detection_method=detection_method,
            masked_reference_similarity=masked_ref_sim,
            per_defect_similarities=per_defect_sims,
            status=status,
        )

    def verify_no_defect(
        self,
        case_id: str,
        original_image: NDArray[np.uint8],
        final_image: NDArray[np.uint8],
        *,
        backend_used: str = "qwen3_vl_no_defect_short_circuit",
        detection_method: str = "qwen3_vl_8b (no_defect)",
    ) -> VerificationMetrics:
        """Verify empirically that an untouched no-defect case preserves 100% of original RGB."""
        self.validate_image_pair(original_image, final_image)
        height, width = original_image.shape[:2]
        total_pixels = int(height * width)
        all_unmasked = np.ones((height, width), dtype=bool)

        abs_diff = np.abs(original_image.astype(np.int16) - final_image.astype(np.int16))
        pixel_max_channel_diff = np.max(abs_diff, axis=2)
        unmasked_max_abs_diff = int(np.max(pixel_max_channel_diff))
        unmasked_changed_count = int(np.count_nonzero(pixel_max_channel_diff > 0))
        unmasked_changed_pct = (unmasked_changed_count / float(total_pixels)) * 100.0
        unmasked_mse = float(np.mean(abs_diff.astype(np.float64) ** 2))
        unmasked_psnr = (
            100.0 if unmasked_mse == 0.0 else float(10.0 * np.log10((255.0**2) / unmasked_mse))
        )
        unmasked_ssim = self._compute_unmasked_ssim(original_image, final_image, all_unmasked)

        unmasked_ok = self._check_unmasked_ok(
            unmasked_max_abs_diff, unmasked_changed_count, unmasked_ssim
        )
        status = VerificationStatus.NO_DEFECT if unmasked_ok else VerificationStatus.FAIL
        return VerificationMetrics(
            case_id=case_id,
            passed=bool(unmasked_ok),
            unmasked_max_abs_diff=unmasked_max_abs_diff,
            unmasked_changed_pixels_count=unmasked_changed_count,
            unmasked_changed_pixels_pct=unmasked_changed_pct,
            unmasked_psnr=unmasked_psnr,
            unmasked_ssim=unmasked_ssim,
            masked_mean_abs_diff=0.0,
            masked_changed_pixels_count=0,
            total_pixels=total_pixels,
            unmasked_pixels=total_pixels,
            masked_pixels=0,
            backend_used=backend_used,
            detection_method=detection_method,
            masked_reference_similarity=None,
            per_defect_similarities=(),
            status=status,
        )

    def _check_unmasked_ok(
        self, unmasked_max_abs_diff: int, unmasked_changed_count: int, unmasked_ssim: float
    ) -> bool:
        if self._config.strict_zero_outside_mask:
            return (
                unmasked_max_abs_diff == 0 and unmasked_changed_count == 0 and unmasked_ssim == 1.0
            )
        return unmasked_max_abs_diff <= 2 and unmasked_ssim >= 0.995

    def _verify_defect_regions(
        self,
        *,
        case_id: str,
        original_image: NDArray[np.uint8],
        final_image: NDArray[np.uint8],
        pixel_max_channel_diff: NDArray[np.int16],
        defect_regions: Sequence[DefectVerificationRegion],
        min_sim: float,
    ) -> tuple[tuple[float, ...], bool]:
        """Evaluate every defect region individually so no defect failure is masked."""
        height, width = original_image.shape[:2]
        per_defect_sims: list[float] = []
        all_regions_ok = True

        for idx, region in enumerate(defect_regions, start=1):
            if region.binary_mask.shape != (height, width):
                raise VerificationError(
                    f"Defect region #{idx} binary_mask shape {region.binary_mask.shape} "
                    f"for case '{case_id}' does not match image {(height, width)}."
                )
            region_bool = region.binary_mask > 0
            if int(np.count_nonzero(region_bool)) == 0:
                raise VerificationError(
                    f"Defect region #{idx} for case '{case_id}' has an empty binary_mask."
                )
            region_changed = int(np.count_nonzero(pixel_max_channel_diff[region_bool] > 0))
            region_sim = self.compute_masked_reference_similarity(
                original_image=original_image,
                final_image=final_image,
                masked_bool=region_bool,
                reference_crop=region.reference_crop,
            )
            per_defect_sims.append(region_sim)
            if not (region_changed > 0 and region_sim >= min_sim and region_sim > 0.0):
                all_regions_ok = False

        return tuple(per_defect_sims), all_regions_ok

    def build_diff_heatmap(
        self,
        original_image: NDArray[np.uint8],
        final_image: NDArray[np.uint8],
        binary_mask: NDArray[np.uint8],
    ) -> NDArray[np.uint8]:
        """Generate an amplified pixel-difference heatmap with mask boundary contour."""
        abs_diff = np.abs(original_image.astype(np.float32) - final_image.astype(np.float32))
        max_channel_diff = np.max(abs_diff, axis=2)
        amplified = np.clip(
            max_channel_diff * self._config.diff_amplification_factor, 0.0, 255.0
        ).astype(np.uint8)

        # Apply inferno/turbo style colormap in RGB, keeping 0 diff dark obsidian
        heatmap_bgr = cv2.applyColorMap(amplified, cv2.COLORMAP_INFERNO)
        heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
        zero_mask = max_channel_diff == 0
        heatmap_rgb[zero_mask] = np.array([6, 10, 18], dtype=np.uint8)

        # Draw crisp cyan contour marking the exact binary mask lock boundary
        mask_u8 = (binary_mask > 0).astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(heatmap_rgb, contours, -1, (0, 255, 220), 2)
        return np.asarray(heatmap_rgb, dtype=np.uint8)

    def render_four_panel_report(
        self,
        original_image: NDArray[np.uint8],
        final_image: NDArray[np.uint8],
        binary_mask: NDArray[np.uint8],
        cropped_product_ref: NDArray[np.uint8],
        metrics: VerificationMetrics,
    ) -> NDArray[np.uint8]:
        """Render the 4-panel verification report image:
        [1. Original On-Model (Hallucinated) | 2. Auto-Mask & Product Ref Crop |
         3. Corrected Output | 4. Amplified Pixel-Diff Heatmap]
        """
        height, width = original_image.shape[:2]

        # Panel 1: Original On-Model with highlighted red box around hallucinated region
        panel_1 = original_image.copy()
        mask_u8 = (binary_mask > 0).astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(panel_1, contours, -1, (255, 70, 70), 2)

        # Panel 2: Auto-Mask overlay + picture-in-picture Product Reference detail crop
        panel_2 = (original_image.astype(np.float32) * 0.42).astype(np.uint8)
        green_tint = np.zeros_like(original_image)
        green_tint[:, :, 1] = 230
        green_tint[:, :, 2] = 180
        panel_2 = np.where(
            binary_mask[..., None] > 0,
            np.clip(original_image.astype(np.float32) * 0.55 + green_tint * 0.45, 0, 255).astype(
                np.uint8
            ),
            panel_2,
        )
        cv2.drawContours(panel_2, contours, -1, (40, 255, 160), 2)

        # Inset authentic product reference crop in bottom-right of Panel 2
        inset_size = max(96, int(min(height, width) * 0.34))
        ref_thumb = cv2.resize(
            cropped_product_ref, (inset_size, inset_size), interpolation=cv2.INTER_LANCZOS4
        )
        pad = 14
        y_start = height - inset_size - pad
        x_start = width - inset_size - pad
        cv2.rectangle(
            panel_2,
            (x_start - 3, y_start - 24),
            (x_start + inset_size + 3, y_start + inset_size + 3),
            (20, 24, 34),
            -1,
        )
        cv2.rectangle(
            panel_2,
            (x_start - 3, y_start - 24),
            (x_start + inset_size + 3, y_start + inset_size + 3),
            (0, 230, 180),
            2,
        )
        cv2.putText(
            panel_2,
            "AUTHENTIC REF CROP",
            (x_start + 4, y_start - 7),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (240, 248, 255),
            1,
            cv2.LINE_AA,
        )
        panel_2[y_start : y_start + inset_size, x_start : x_start + inset_size] = ref_thumb

        # Panel 3: Corrected Output
        panel_3 = final_image.copy()

        # Panel 4: Amplified Pixel-Diff Heatmap
        panel_4 = self.build_diff_heatmap(original_image, final_image, binary_mask)

        # Add headers to each panel
        titles = [
            "1. Original On-Model (Hallucinated)",
            "2. Auto-Mask & Product Ref Crop",
            "3. Corrected Output (Pixel-Locked)",
            f"4. Amplified Diff Heatmap (x{int(round(self._config.diff_amplification_factor))})",
        ]
        panels = [
            self._add_panel_header(p, t)
            for p, t in zip([panel_1, panel_2, panel_3, panel_4], titles, strict=True)
        ]

        # Concatenate horizontally with 6px dividers
        divider = np.full((panels[0].shape[0], 6, 3), 28, dtype=np.uint8)
        grid = np.concatenate(
            [panels[0], divider, panels[1], divider, panels[2], divider, panels[3]], axis=1
        )

        # Add bottom verification banner summarizing pixel-lock status
        banner_h = 54
        banner = np.full((banner_h, grid.shape[1], 3), (15, 20, 28), dtype=np.uint8)
        resolved_status = metrics.resolved_status
        if resolved_status == VerificationStatus.NO_DEFECT:
            status_label = "NO_DEFECT - ORIGINAL UNTOUCHED (DIFFUSION SKIPPED)"
            status_color = (70, 200, 255)
        elif metrics.passed:
            status_label = "PASS - UNMASKED PIXEL-LOCK VERIFIED"
            status_color = (40, 235, 130)
        else:
            status_label = "FAIL - VERIFICATION GATE FAILED"
            status_color = (255, 75, 75)

        summary_text = (
            f"[{metrics.case_id}] {status_label}   |   "
            f"Unmasked Changed Pixels: {metrics.unmasked_changed_pixels_count} "
            f"({metrics.unmasked_changed_pixels_pct:.4f}%)   |   "
            f"Unmasked Max Diff: {metrics.unmasked_max_abs_diff}   |   "
            f"Unmasked SSIM: {metrics.unmasked_ssim:.4f}   |   "
            f"Backend: {metrics.backend_used}"
        )
        cv2.putText(
            banner,
            summary_text,
            (18, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            status_color,
            2,
            cv2.LINE_AA,
        )
        return np.concatenate([grid, banner], axis=0)

    @staticmethod
    def _add_panel_header(panel: NDArray[np.uint8], title: str) -> NDArray[np.uint8]:
        header_h = 40
        header = np.full((header_h, panel.shape[1], 3), (22, 27, 36), dtype=np.uint8)
        cv2.putText(
            header,
            title,
            (12, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (235, 240, 248),
            1,
            cv2.LINE_AA,
        )
        return np.concatenate([header, panel], axis=0)

    @staticmethod
    def _compute_unmasked_ssim(
        original_image: NDArray[np.uint8],
        final_image: NDArray[np.uint8],
        unmasked_bool: NDArray[np.bool_],
    ) -> float:
        """Compute 2D Gaussian-windowed SSIM (11x11, sigma=1.5) isolated to unmasked pixels."""
        if np.array_equal(original_image[unmasked_bool], final_image[unmasked_bool]):
            return 1.0

        # Isolate unmasked canvas so masked edits never bleed across the 11x11 Gaussian window
        orig_f = original_image.astype(np.float64)
        final_canvas = np.where(unmasked_bool[..., None], final_image, original_image).astype(
            np.float64
        )

        c1 = (0.01 * 255.0) ** 2
        c2 = (0.03 * 255.0) ** 2
        ksize = (11, 11)
        sigma = 1.5

        mu_x = cv2.GaussianBlur(orig_f, ksize, sigma)
        mu_y = cv2.GaussianBlur(final_canvas, ksize, sigma)
        sigma_x_sq = np.maximum(0.0, cv2.GaussianBlur(orig_f * orig_f, ksize, sigma) - mu_x * mu_x)
        sigma_y_sq = np.maximum(
            0.0, cv2.GaussianBlur(final_canvas * final_canvas, ksize, sigma) - mu_y * mu_y
        )
        sigma_xy = cv2.GaussianBlur(orig_f * final_canvas, ksize, sigma) - mu_x * mu_y

        numerator = (2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)
        denominator = (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x_sq + sigma_y_sq + c2)
        ssim_map = np.mean(numerator / np.maximum(denominator, 1e-12), axis=2)
        return float(np.clip(np.mean(ssim_map[unmasked_bool]), -1.0, 1.0))

    @classmethod
    def compute_masked_reference_similarity(
        cls,
        original_image: NDArray[np.uint8],
        final_image: NDArray[np.uint8],
        masked_bool: NDArray[np.bool_],
        reference_crop: NDArray[np.uint8] | None,
    ) -> float:
        """Measure non-degeneracy and reference similarity inside the masked region."""
        final_masked = final_image[masked_bool].astype(np.float32)
        orig_masked = original_image[masked_bool].astype(np.float32)
        if final_masked.size == 0:
            return 0.0
        if float(np.mean(final_masked)) < 1.0 and float(np.mean(orig_masked)) > 5.0:
            return 0.0
        if reference_crop is None:
            return 1.0

        ys, xs = np.where(masked_bool)
        y1, y2 = int(ys.min()), int(ys.max()) + 1
        x1, x2 = int(xs.min()), int(xs.max()) + 1
        patch_ref = (
            reference_crop[y1:y2, x1:x2]
            if reference_crop.shape[:2] == final_image.shape[:2]
            else reference_crop
        )
        if patch_ref.size == 0:
            return 0.0
        pr_128 = cls.resize_adaptive(patch_ref, (128, 128))

        mask_u8 = masked_bool.astype(np.uint8) * 255
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask_u8)
        boxes: list[tuple[int, int, int, int]] = []
        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < 16:
                continue
            bx = int(stats[lbl, cv2.CC_STAT_LEFT])
            by = int(stats[lbl, cv2.CC_STAT_TOP])
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            boxes.append((by, by + bh, bx, bx + bw))
        if not boxes:
            boxes = [(y1, y2, x1, x2)]

        island_scores = [
            cls._score_masked_island(final_image[iy1:iy2, ix1:ix2], patch_ref, pr_128)
            for iy1, iy2, ix1, ix2 in boxes
        ]
        return float(np.clip(max(island_scores), 0.0, 1.0))

    @staticmethod
    def resize_adaptive(img: NDArray[np.uint8], size: tuple[int, int]) -> NDArray[np.float32]:
        """Resize RGB patch down with INTER_AREA or up with INTER_LINEAR."""
        interp = (
            cv2.INTER_AREA
            if img.shape[0] >= size[1] and img.shape[1] >= size[0]
            else cv2.INTER_LINEAR
        )
        return np.asarray(cv2.resize(img, size, interpolation=interp), dtype=np.float32)

    @staticmethod
    def crop_salient_graphic(patch_u8: NDArray[np.uint8]) -> NDArray[np.uint8]:
        """Trim uniform cloth margins so dilation padding matches tight reference crops."""
        pf = patch_u8.astype(np.float32)
        if pf.shape[0] < 8 or pf.shape[1] < 8:
            return patch_u8
        border = np.concatenate([pf[0, :, :], pf[-1, :, :], pf[:, 0, :], pf[:, -1, :]], axis=0)
        cloth = np.median(border, axis=0)
        dist = np.linalg.norm(pf - cloth.reshape(1, 1, 3), axis=2)
        thr = max(25.0, float(np.percentile(dist, 80)))
        ys, xs = np.where(dist >= thr)
        if xs.size < 16 or ys.size < 16:
            return patch_u8
        pad = 2
        y1, y2 = max(0, int(ys.min()) - pad), min(pf.shape[0], int(ys.max()) + 1 + pad)
        x1, x2 = max(0, int(xs.min()) - pad), min(pf.shape[1], int(xs.max()) + 1 + pad)
        if (y2 - y1) < 6 or (x2 - x1) < 6:
            return patch_u8
        return patch_u8[y1:y2, x1:x2]

    @staticmethod
    def _compute_2d_patch_ssim(lf: NDArray[np.float32], lr: NDArray[np.float32]) -> float:
        c1 = (0.01 * 255.0) ** 2
        c2 = (0.03 * 255.0) ** 2
        ksize = (11, 11)
        sigma = 1.5
        mx = np.asarray(cv2.GaussianBlur(lf, ksize, sigma), dtype=np.float32)
        my = np.asarray(cv2.GaussianBlur(lr, ksize, sigma), dtype=np.float32)
        sx2 = np.maximum(
            0.0, np.asarray(cv2.GaussianBlur(lf * lf, ksize, sigma), dtype=np.float32) - mx * mx
        )
        sy2 = np.maximum(
            0.0, np.asarray(cv2.GaussianBlur(lr * lr, ksize, sigma), dtype=np.float32) - my * my
        )
        sxy = np.asarray(cv2.GaussianBlur(lf * lr, ksize, sigma), dtype=np.float32) - mx * my
        num = (2.0 * mx * my + c1) * (2.0 * sxy + c2)
        den = np.maximum((mx * mx + my * my + c1) * (sx2 + sy2 + c2), 1e-12)
        return float(np.clip(np.mean(num / den), 0.0, 1.0))

    @staticmethod
    def _compute_sobel_edge_ncc(lf: NDArray[np.float32], lr: NDArray[np.float32]) -> float:
        ef = np.hypot(
            np.asarray(cv2.Sobel(lf, cv2.CV_32F, 1, 0, ksize=3), dtype=np.float32),
            np.asarray(cv2.Sobel(lf, cv2.CV_32F, 0, 1, ksize=3), dtype=np.float32),
        )
        er = np.hypot(
            np.asarray(cv2.Sobel(lr, cv2.CV_32F, 1, 0, ksize=3), dtype=np.float32),
            np.asarray(cv2.Sobel(lr, cv2.CV_32F, 0, 1, ksize=3), dtype=np.float32),
        )
        if float(np.std(ef)) <= 1e-3 or float(np.std(er)) <= 1e-3:
            return 0.0
        corr = float(np.corrcoef(ef.ravel(), er.ravel())[0, 1])
        return max(0.0, corr) if np.isfinite(corr) else 0.0

    @classmethod
    def _score_masked_island(
        cls,
        patch_final: NDArray[np.uint8],
        patch_ref: NDArray[np.uint8],
        pr_full: NDArray[np.float32],
    ) -> float:
        if patch_final.size == 0:
            return 0.0
        if float(np.mean(patch_final)) < 2.0 and float(np.mean(pr_full)) > 10.0:
            return 0.0

        pf_full = cls.resize_adaptive(patch_final, (128, 128))
        color_diff = float(
            np.mean(np.abs(np.mean(pf_full, axis=(0, 1)) - np.mean(pr_full, axis=(0, 1))))
        )
        color_sim = max(0.0, 1.0 - color_diff / 255.0)

        lf_full = np.asarray(cv2.cvtColor(pf_full, cv2.COLOR_RGB2GRAY), dtype=np.float32)
        lr_full = np.asarray(cv2.cvtColor(pr_full, cv2.COLOR_RGB2GRAY), dtype=np.float32)
        hf, _ = np.histogram(lf_full, bins=16, range=(0.0, 256.0))
        hr, _ = np.histogram(lr_full, bins=16, range=(0.0, 256.0))
        hf_norm = hf.astype(np.float32) / max(1.0, float(hf.sum()))
        hr_norm = hr.astype(np.float32) / max(1.0, float(hr.sum()))
        hist_sim = float(np.sum(np.minimum(hf_norm, hr_norm)))

        gx_r = np.asarray(cv2.Sobel(lr_full, cv2.CV_32F, 1, 0, ksize=3), dtype=np.float32)
        gy_r = np.asarray(cv2.Sobel(lr_full, cv2.CV_32F, 0, 1, ksize=3), dtype=np.float32)
        mag_r = np.hypot(gx_r, gy_r)
        is_plain_ref = float(np.std(lr_full)) <= 12.0 and float(np.mean(mag_r)) < 10.0
        if is_plain_ref:
            rgb_spatial_std = float(np.max(np.std(pf_full, axis=(0, 1))))
            unif_sim = max(0.0, 1.0 - max(0.0, rgb_spatial_std - 12.0) / 64.0)
            score = 0.45 * color_sim + 0.35 * hist_sim + 0.20 * unif_sim
            return float(np.clip(score, 0.0, 1.0))

        if float(np.std(pf_full)) < 1e-3 and color_diff > 45.0:
            return 0.0

        cf = cls.resize_adaptive(cls.crop_salient_graphic(patch_final), (128, 128))
        cr = cls.resize_adaptive(cls.crop_salient_graphic(patch_ref), (128, 128))
        lf = np.asarray(cv2.cvtColor(cf, cv2.COLOR_RGB2GRAY), dtype=np.float32)
        lr = np.asarray(cv2.cvtColor(cr, cv2.COLOR_RGB2GRAY), dtype=np.float32)
        ssim_val = cls._compute_2d_patch_ssim(lf, lr)
        edge_sim = cls._compute_sobel_edge_ncc(lf, lr)

        score = 0.35 * ssim_val + 0.40 * edge_sim + 0.15 * color_sim + 0.10 * hist_sim
        return float(np.clip(score, 0.0, 1.0))

    @staticmethod
    def validate_image_pair(
        original_image: NDArray[np.uint8],
        final_image: NDArray[np.uint8],
    ) -> None:
        """Validate that two images share identical 3-channel RGB dimensions."""
        if original_image.shape != final_image.shape:
            raise VerificationError(
                f"Dimension mismatch: original_image={original_image.shape} "
                f"vs final_image={final_image.shape}."
            )
        if original_image.ndim != 3 or original_image.shape[2] != 3:
            raise VerificationError(f"Expected 3-channel RGB images, got {original_image.shape}.")

    @classmethod
    def _validate_inputs(
        cls,
        original_image: NDArray[np.uint8],
        final_image: NDArray[np.uint8],
        binary_mask: NDArray[np.uint8],
    ) -> None:
        cls.validate_image_pair(original_image, final_image)
        if binary_mask.shape != original_image.shape[:2]:
            raise VerificationError(
                f"binary_mask shape {binary_mask.shape} "
                f"does not match image {original_image.shape[:2]}."
            )
