"""Micro-Emblem Scanning & Contrast-Correlation Subsystem for VLM Inspection."""

from __future__ import annotations

import itertools
from typing import Final

import cv2
import numpy as np
from numpy.typing import NDArray

from src.models import HeuristicConfig, NormalizedBox
from src.vlm_heuristics import (
    compute_foreground_mask,
    sample_studio_bg_rgb,
    segment_garment_bounds,
)

_DEFAULT_HEURISTICS = HeuristicConfig()
_MIN_BOX_SPAN_NORM: Final[float] = 0.02
_EMBLEM_MAX_ASPECT: Final[float] = 3.0
_GARMENT_GRID_U: Final[tuple[tuple[float, float], ...]] = (
    (0.08, 0.44),
    (0.32, 0.68),
    (0.56, 0.92),
)
_GARMENT_GRID_V: Final[tuple[tuple[float, float], ...]] = (
    (0.14, 0.46),
    (0.36, 0.66),
    (0.58, 0.90),
)


def find_salient_emblem_box(
    image_rgb: NDArray[np.uint8],
    hint_box: NormalizedBox,
    heuristics: HeuristicConfig = _DEFAULT_HEURISTICS,
    garment_bounds: tuple[float, float, float, float] | None = None,
) -> NormalizedBox | None:
    """Locate a compact high-contrast garment emblem inside the candidate zone."""
    h, w = image_rgb.shape[:2]
    if h < 32 or w < 32:
        return None
    bg_med = sample_studio_bg_rgb(image_rgb)
    px = hint_box.to_pixel_bbox(w, h)
    pad_ratio = 0.03 if garment_bounds is not None else 0.06
    gx1, gy1, gx2, gy2 = (
        (
            max(0, int(round(garment_bounds[0] * w))),
            max(0, int(round(garment_bounds[1] * h))),
            min(w, int(round(garment_bounds[2] * w))),
            min(h, int(round(garment_bounds[3] * h))),
        )
        if garment_bounds is not None
        else (0, 0, w, h)
    )
    sx1, sx2 = max(gx1, px.x1 - int(pad_ratio * w)), min(gx2, px.x2 + int(pad_ratio * w))
    sy1, sy2 = max(gy1, px.y1 - int(pad_ratio * h)), min(gy2, px.y2 + int(pad_ratio * h))
    patch = image_rgb[sy1:sy2, sx1:sx2].astype(np.float32)
    if patch.shape[0] < 16 or patch.shape[1] < 16:
        return None

    fg_mask = compute_foreground_mask(patch, bg_med, heuristics.bg_color_distance_threshold)
    if int(np.count_nonzero(fg_mask)) < 100:
        return None
    cloth_med = np.median(patch[fg_mask], axis=0)
    diff = np.linalg.norm(patch - cloth_med.reshape(1, 1, 3), axis=2)
    thr = max(75.0, float(np.percentile(diff[fg_mask], 98.5)))
    salient = ((diff >= thr) & fg_mask).astype(np.uint8)

    k = max(3, int(round(min(h, w) * 0.005)))
    bridged = cv2.dilate(salient, np.ones((k, k), np.uint8))
    num_labels, labels, _, _ = cv2.connectedComponentsWithStats(bridged)

    best_box: NormalizedBox | None = None
    best_score = -1.0
    ph, pw = patch.shape[:2]
    max_pts = int(0.12 * ph * pw)
    for lbl in range(1, num_labels):
        pts = (salient > 0) & (labels == lbl)
        count = int(np.count_nonzero(pts))
        if count < 15 or count > max_pts:
            continue
        ys, xs = np.where(pts)
        if (
            int(xs.min()) <= 2
            or int(ys.min()) <= 2
            or int(xs.max()) >= pw - 3
            or int(ys.max()) >= ph - 3
        ):
            continue
        bw, bh = int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)
        if max(bw / max(1.0, float(bh)), bh / max(1.0, float(bw))) > _EMBLEM_MAX_ASPECT:
            continue
        score = float(count) * float(diff[pts].mean())
        if score > best_score:
            best_score = score
            nx1, ny1 = (sx1 + int(xs.min())) / float(w), (sy1 + int(ys.min())) / float(h)
            nx2, ny2 = (sx1 + int(xs.max())) / float(w), (sy1 + int(ys.max())) / float(h)
            if nx2 - nx1 >= _MIN_BOX_SPAN_NORM or ny2 - ny1 >= _MIN_BOX_SPAN_NORM:
                best_box = NormalizedBox(
                    round(max(0.0, nx1), 4),
                    round(max(0.0, ny1), 4),
                    round(min(1.0, max(nx1 + _MIN_BOX_SPAN_NORM, nx2)), 4),
                    round(min(1.0, max(ny1 + _MIN_BOX_SPAN_NORM, ny2)), 4),
                )
    return best_box


def emblem_pattern_correlation(
    model_rgb: NDArray[np.uint8],
    m_box: NormalizedBox,
    ref_rgb: NDArray[np.uint8],
    r_box: NormalizedBox,
) -> float:
    """Return normalized 64x64 contrast-map correlation between two small emblems."""

    def _norm_patch(img: NDArray[np.uint8], box: NormalizedBox) -> NDArray[np.float32]:
        h, w = img.shape[:2]
        px = box.to_pixel_bbox(w, h)
        pad = 3
        crop = img[
            max(0, px.y1 - pad) : min(h, px.y2 + pad),
            max(0, px.x1 - pad) : min(w, px.x2 + pad),
        ].astype(np.float32)
        cloth = np.median(crop.reshape(-1, 3), axis=0)
        dist = np.linalg.norm(crop - cloth.reshape(1, 1, 3), axis=2)
        norm = (dist - float(dist.min())) / max(1.0, float(dist.max() - dist.min()))
        return np.asarray(
            cv2.resize(norm.astype(np.float32), (64, 64), interpolation=cv2.INTER_LINEAR),
            dtype=np.float32,
        )

    pm = _norm_patch(model_rgb, m_box)
    pr = _norm_patch(ref_rgb, r_box)
    if float(np.std(pm)) < 1e-4 or float(np.std(pr)) < 1e-4:
        return 1.0
    return float(np.corrcoef(pm.ravel(), pr.ravel())[0, 1])


def _map_relative_zone(
    bounds: tuple[float, float, float, float], u1: float, v1: float, u2: float, v2: float
) -> NormalizedBox | None:
    bx1, by1, bx2, by2 = bounds
    span_x = bx2 - bx1
    span_y = by2 - by1
    x1 = max(0.0, min(1.0, bx1 + u1 * span_x))
    y1 = max(0.0, min(1.0, by1 + v1 * span_y))
    x2 = max(0.0, min(1.0, bx1 + u2 * span_x))
    y2 = max(0.0, min(1.0, by1 + v2 * span_y))
    if x2 - x1 < _MIN_BOX_SPAN_NORM or y2 - y1 < _MIN_BOX_SPAN_NORM:
        return None
    return NormalizedBox(x1, y1, x2, y2)


def _build_garment_scan_zones(
    model_rgb: NDArray[np.uint8],
    ref_rgb: NDArray[np.uint8],
    heuristics: HeuristicConfig,
) -> tuple[
    list[tuple[NormalizedBox, NormalizedBox]],
    tuple[float, float, float, float] | None,
    tuple[float, float, float, float] | None,
]:
    """Build garment-silhouette-relative 3x3 zone pairs (or interior full-frame fallback)."""
    seg = segment_garment_bounds(model_rgb, ref_rgb, heuristics=heuristics)
    if seg is None:
        m_bounds: tuple[float, float, float, float] | None = None
        r_bounds: tuple[float, float, float, float] | None = None
        eval_m_bounds = (0.15, 0.15, 0.85, 0.85)
        eval_r_bounds = (0.15, 0.15, 0.85, 0.85)
    else:
        r_bounds, m_bounds, _, _, _ = seg
        eval_m_bounds = m_bounds
        eval_r_bounds = r_bounds

    pairs: list[tuple[NormalizedBox, NormalizedBox]] = []
    for (v1, v2), (u1, u2) in itertools.product(_GARMENT_GRID_V, _GARMENT_GRID_U):
        mz = _map_relative_zone(eval_m_bounds, u1, v1, u2, v2)
        rz = _map_relative_zone(eval_r_bounds, u1, v1, u2, v2)
        if mz is not None and rz is not None:
            pairs.append((mz, rz))
    return pairs, m_bounds, r_bounds


def _emblem_patch_salience(image_rgb: NDArray[np.uint8], box: NormalizedBox) -> tuple[float, float]:
    """Return (95th-percentile RGB diff from local cloth median, patch RGB std)."""
    h, w = image_rgb.shape[:2]
    px = box.to_pixel_bbox(w, h)
    pad = 4
    crop = image_rgb[
        max(0, px.y1 - pad) : min(h, px.y2 + pad),
        max(0, px.x1 - pad) : min(w, px.x2 + pad),
    ].astype(np.float32)
    if crop.size == 0:
        return 0.0, 0.0
    cloth = np.median(crop.reshape(-1, 3), axis=0)
    dist = np.linalg.norm(crop - cloth.reshape(1, 1, 3), axis=2)
    return float(np.percentile(dist, 95)), float(np.std(crop))


def detect_micro_emblem_defect(
    model_rgb: NDArray[np.uint8],
    ref_rgb: NDArray[np.uint8],
    source_label: str,
    heuristics: HeuristicConfig = _DEFAULT_HEURISTICS,
) -> tuple[str, NormalizedBox, NormalizedBox, str] | None:
    """Detect small emblem mismatches dynamically across garment-interior zones.

    Returns (defect_summary, model_box, ref_box, edit_prompt) or None if intact.
    """
    _ = source_label
    zone_pairs, m_bounds, r_bounds = _build_garment_scan_zones(model_rgb, ref_rgb, heuristics)
    best_match: tuple[float, float, NormalizedBox, NormalizedBox] | None = None
    for m_zone, r_zone in zone_pairs:
        m_emblem = find_salient_emblem_box(
            model_rgb, m_zone, heuristics=heuristics, garment_bounds=m_bounds
        )
        r_emblem = find_salient_emblem_box(
            ref_rgb, r_zone, heuristics=heuristics, garment_bounds=r_bounds
        )
        if m_emblem is None or r_emblem is None:
            continue
        m_p95, m_std = _emblem_patch_salience(model_rgb, m_emblem)
        r_p95, r_std = _emblem_patch_salience(ref_rgb, r_emblem)
        min_p95 = min(m_p95, r_p95)
        min_std = min(m_std, r_std)
        # Reject faint plaid texture, fabric folds, and sleeve-seam highlights
        if min_p95 < 120.0 or min_std < 34.0:
            continue
        corr = emblem_pattern_correlation(model_rgb, m_emblem, ref_rgb, r_emblem)
        if corr < heuristics.emblem_correlation_threshold:
            salience_score = min_p95 * min_std * (1.0 - max(-0.5, corr))
            if best_match is None or salience_score > best_match[0]:
                best_match = (salience_score, corr, m_emblem, r_emblem)

    if best_match is None:
        return None
    _, corr, m_emblem, r_emblem = best_match

    m_w = m_emblem.x_max - m_emblem.x_min
    m_h = m_emblem.y_max - m_emblem.y_min
    r_w = r_emblem.x_max - r_emblem.x_min
    r_h = r_emblem.y_max - r_emblem.y_min
    box_w = max(m_w, r_w * 0.78) + 0.020
    box_h = max(m_h, r_h * 0.78) + 0.020
    m_cx = 0.5 * (m_emblem.x_min + m_emblem.x_max)
    m_cy = 0.5 * (m_emblem.y_min + m_emblem.y_max)

    model_box = NormalizedBox(
        round(max(0.0, m_cx - 0.5 * box_w), 4),
        round(max(0.0, m_cy - 0.5 * box_h), 4),
        round(min(1.0, m_cx + 0.5 * box_w), 4),
        round(min(1.0, m_cy + 0.5 * box_h), 4),
    )
    ref_box = NormalizedBox(
        round(max(0.0, r_emblem.x_min - 0.012), 4),
        round(max(0.0, r_emblem.y_min - 0.012), 4),
        round(min(1.0, r_emblem.x_max + 0.012), 4),
        round(min(1.0, r_emblem.y_max + 0.012), 4),
    )
    prompt = (
        "Edit <image1>: Replace the defective emblem with ONLY the exact authentic emblem "
        "from <image2>, restoring all fine geometric details, internal cutouts, and "
        "typography to match <image2> in position and size."
    )
    zone_label = "chest emblem" if m_cy < 0.50 else "garment emblem"
    summary = f"Small {zone_label} structural mismatch detected (corr={corr:.2f})"
    return summary, model_box, ref_box, prompt
