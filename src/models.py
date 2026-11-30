"""Domain models, immutable data contracts, and configuration loading."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import NDArray

DEFAULT_LOGO_ERASE_PROMPT = (
    "Edit <image1>: Remove and erase the printed graphic/wordmark inside the "
    "masked region completely, leaving clean seamless plain garment fabric matching "
    "the surrounding cloth color, texture, folds, and lighting while keeping any "
    "overlapping foreground hood, collar, or hair completely intact."
)


class PipelineError(Exception):
    """Base domain exception for garment correction pipeline errors."""


class ConfigurationError(PipelineError):
    """Raised when configuration or case manifest data is invalid or missing."""


class LocalizationError(PipelineError):
    """Raised when target garment region cannot be localized."""


class ComfyExecutionError(PipelineError):
    """Raised when ComfyUI communication or workflow execution fails."""


class VerificationError(PipelineError):
    """Raised when pixel-lock verification fails or inputs are malformed."""


class MaskingStrategy(StrEnum):
    """Supported auto-localization strategies."""

    AUTO_VISION = "auto_vision"
    MANIFEST_ROI = "manifest_roi"


class ReferenceType(StrEnum):
    """Supported reference image types."""

    GARMENT = "garment"
    LOGO = "logo"


class DefectAction(StrEnum):
    """Explicit operation type for a garment defect target."""

    REPLACE = "replace"
    ERASE = "erase"
    INSERT = "insert"


class VerificationStatus(StrEnum):
    """Explicit outcome status reported by Stage 4 verification."""

    PASS = "PASS"
    FAIL = "FAIL"
    NO_DEFECT = "NO_DEFECT"


class CriticIssueType(StrEnum):
    """Structured failure classification emitted by Qwen3-VL critic."""

    OK = "ok"
    TYPOGRAPHY = "typography"
    SCALE = "scale"
    REMNANT = "remnant"
    COLOR_LIGHTING = "color_lighting"
    ALIGNMENT = "alignment"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class NormalizedBox:
    """Normalized bounding box [x_min, y_min, x_max, y_max] in [0.0, 1.0]."""

    x_min: float
    y_min: float
    x_max: float
    y_max: float

    def __post_init__(self) -> None:
        if not (0.0 <= self.x_min < self.x_max <= 1.0 and 0.0 <= self.y_min < self.y_max <= 1.0):
            raise ConfigurationError(
                f"Invalid NormalizedBox({self.x_min}, {self.y_min}, {self.x_max}, {self.y_max}): "
                "coordinates must satisfy 0.0 <= min < max <= 1.0."
            )

    def to_pixel_bbox(self, width: int, height: int) -> PixelBBox:
        """Convert normalized coordinates to integer pixel bounding box."""
        if width <= 0 or height <= 0:
            raise ConfigurationError(f"Image dimensions must be positive, got {width}x{height}.")
        x1 = max(0, min(width - 1, int(round(self.x_min * width))))
        y1 = max(0, min(height - 1, int(round(self.y_min * height))))
        x2 = max(x1 + 1, min(width, int(round(self.x_max * width))))
        y2 = max(y1 + 1, min(height, int(round(self.y_max * height))))
        return PixelBBox(x1=x1, y1=y1, x2=x2, y2=y2)


@dataclass(frozen=True)
class PixelBBox:
    """Integer pixel bounding box [x1, y1, x2, y2] in image coordinates."""

    x1: int
    y1: int
    x2: int
    y2: int

    def __post_init__(self) -> None:
        if self.x1 < 0 or self.y1 < 0 or self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ConfigurationError(
                f"Invalid PixelBBox({self.x1}, {self.y1}, {self.x2}, {self.y2}): "
                "must have non-negative coordinates and positive width/height."
            )

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1


@dataclass(frozen=True)
class DefectTarget:
    """Single localized garment defect paired with its authentic reference detail."""

    defect_summary: str
    model_target_box: NormalizedBox
    reference_detail_box: NormalizedBox
    edit_prompt: str
    action: DefectAction = DefectAction.REPLACE

    def to_dict(self) -> dict[str, Any]:
        """Serialize defect target using normalized coordinates for audit logs and UI."""
        return {
            "defect_summary": self.defect_summary,
            "action": self.action.value,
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
        }


@dataclass(frozen=True)
class CaseManifest:
    """Metadata and ROI specification for a garment correction test case."""

    case_id: str
    title: str
    garment_category: str
    target_detail: str
    prompt: str
    model_image_filename: str
    reference_image_filename: str
    model_target_box: NormalizedBox
    reference_detail_box: NormalizedBox
    reference_type: ReferenceType = ReferenceType.GARMENT
    action: DefectAction | None = None


@dataclass(frozen=True)
class MaskingConfig:
    """Configuration parameters for resolution-independent mask generation."""

    strategy: MaskingStrategy = MaskingStrategy.AUTO_VISION
    mask_dilation_ratio: float = 0.018
    feather_sigma_ratio: float = 0.006


@dataclass(frozen=True)
class ComfyConfig:
    """Configuration parameters for ComfyUI Qwen-Image 2.1 backend."""

    server_url: str = "http://127.0.0.1:8000"
    fallback_ports: tuple[int, ...] = (8000, 8188)
    timeout_seconds: float = 180.0
    seed: int = 42
    steps: int = 20
    cfg: float = 1.0
    denoise: float = 1.0
    auto_launch: bool = False
    differential_diffusion_strength: float = 1.0
    birefnet_model_name: str = "birefnet.safetensors"


@dataclass(frozen=True)
class ComfyCapabilities:
    """Live ComfyUI server node/model capabilities probed via /object_info."""

    has_differential_diffusion: bool = False
    has_birefnet: bool = False
    has_depth_anything_3: bool = False
    has_sam3: bool = False


@dataclass(frozen=True)
class VLMCriticVerdict:
    """Structured diagnosis returned by Qwen3-VL post-repair critic."""

    passed: bool
    issue_type: CriticIssueType
    reason: str
    corrective_instruction: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "issue_type": self.issue_type.value,
            "reason": self.reason,
            "corrective_instruction": self.corrective_instruction,
        }


@dataclass(frozen=True)
class RefinementAttempt:
    """Telemetry record for one iteration of the self-refining retry loop."""

    attempt: int
    seed: int
    denoise: float | None
    prompt: str
    masked_similarity: float | None
    critic_passed: bool | None
    issue_type: str | None
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempt": self.attempt,
            "seed": self.seed,
            "denoise": self.denoise,
            "prompt": self.prompt,
            "masked_similarity": (
                round(self.masked_similarity, 4) if self.masked_similarity is not None else None
            ),
            "critic_passed": self.critic_passed,
            "issue_type": self.issue_type,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class RefinementConfig:
    """Configuration for the agentic Qwen3-VL self-refining retry loop."""

    enabled: bool = False
    max_retries: int = 2
    seed_stride: int = 1000
    typography_denoise: float = 1.0
    lighting_denoise: float = 0.65


@dataclass(frozen=True)
class HeuristicConfig:
    """Configuration thresholds for CV box refinement and defect heuristics."""

    min_graphic_contrast_std: float = 14.0
    bg_color_distance_threshold: float = 28.0
    cloth_color_distance_threshold: float = 44.0
    chroma_distance_threshold: float = 15.0
    connected_component_salience_threshold: float = 45.0
    emblem_correlation_threshold: float = 0.75
    shift_y_threshold: float = 0.25
    shift_x_threshold: float = 0.22


@dataclass(frozen=True)
class VerificationConfig:
    """Configuration parameters for automated pixel-lock verification."""

    diff_amplification_factor: float = 4.0
    strict_zero_outside_mask: bool = True
    min_masked_similarity: float = 0.0
    enable_vlm_post_check: bool = False


@dataclass(frozen=True)
class LogoTwoPassConfig:
    """Configuration for 2-pass standalone logo erase and surface harmonization."""

    erase_denoise: float = 1.0
    harmonize_denoise: float = 0.48
    erase_prompt: str = DEFAULT_LOGO_ERASE_PROMPT


@dataclass(frozen=True)
class DefectVerificationRegion:
    """Per-defect mask and reference crop used for multi-defect verification."""

    defect_summary: str
    binary_mask: NDArray[np.uint8]
    target_bbox: PixelBBox
    ref_detail_bbox: PixelBBox
    reference_crop: NDArray[np.uint8]


@dataclass(frozen=True)
class PipelineConfig:
    """Root configuration object for the garment correction pipeline."""

    test_cases_dir: Path
    outputs_dir: Path
    workflow_path: Path
    masking: MaskingConfig
    comfyui: ComfyConfig
    verification: VerificationConfig
    inspector_workflow_path: Path | None = None
    heuristics: HeuristicConfig = field(default_factory=HeuristicConfig)
    logo_two_pass: LogoTwoPassConfig = field(default_factory=LogoTwoPassConfig)
    refinement: RefinementConfig = field(default_factory=RefinementConfig)
    birefnet_workflow_path: Path | None = None

    @property
    def resolved_inspector_workflow_path(self) -> Path:
        """Return configured inspector workflow path or default next to edit workflow."""
        if self.inspector_workflow_path is not None:
            return self.inspector_workflow_path
        return self.workflow_path.parent / "qwen3_vl_inspector_api.json"

    @property
    def resolved_birefnet_workflow_path(self) -> Path:
        """Return configured BiRefNet workflow path or default next to edit workflow."""
        if self.birefnet_workflow_path is not None:
            return self.birefnet_workflow_path
        return self.workflow_path.parent / "birefnet_silhouette_api.json"


@dataclass(frozen=True)
class LocalizationResult:
    """Output of Stage 1: Auto-Localization & Masking."""

    binary_mask: NDArray[np.uint8]  # Full-res (H, W) in {0, 1}
    feathered_mask: NDArray[
        np.float32
    ]  # Full-res (H, W) in [0.0, 1.0], strictly 0 where binary_mask == 0
    cropped_model_roi: NDArray[np.uint8]  # (crop_res, crop_res, 3) RGB
    cropped_product_ref: NDArray[np.uint8]  # (crop_res, crop_res, 3) RGB
    cropped_mask_greyscale: NDArray[np.uint8]  # (crop_res, crop_res) single-channel uint8 [0..255]
    context_bbox: PixelBBox  # Full-res context crop window stitched back in Stage 3
    target_bbox: PixelBBox  # Full-res tight localized detail box
    ref_detail_bbox: PixelBBox  # Reference image detail crop box
    detection_method: str  # Audit string describing how localization succeeded


@dataclass(frozen=True)
class VerificationMetrics:
    """Output of Stage 4: Automated Pixel-Lock Verification Gate."""

    case_id: str
    passed: bool
    unmasked_max_abs_diff: int
    unmasked_changed_pixels_count: int
    unmasked_changed_pixels_pct: float
    unmasked_psnr: float
    unmasked_ssim: float
    masked_mean_abs_diff: float
    masked_changed_pixels_count: int
    total_pixels: int
    unmasked_pixels: int
    masked_pixels: int
    backend_used: str
    detection_method: str
    masked_reference_similarity: float | None = 1.0
    per_defect_similarities: tuple[float, ...] = ()
    status: VerificationStatus | None = None
    vlm_post_check_passed: bool | None = None
    refinement_history: tuple[RefinementAttempt, ...] = ()

    @property
    def resolved_status(self) -> VerificationStatus:
        """Return explicit verification status, falling back to PASS/FAIL from `passed`."""
        if self.status is not None:
            return self.status
        return VerificationStatus.PASS if self.passed else VerificationStatus.FAIL

    def to_dict(self) -> dict[str, Any]:
        """Serialize metrics to a JSON-compatible dictionary."""
        payload: dict[str, Any] = {
            "case_id": self.case_id,
            "status": self.resolved_status.value,
            "passed": self.passed,
            "unmasked_max_abs_diff": self.unmasked_max_abs_diff,
            "unmasked_changed_pixels_count": self.unmasked_changed_pixels_count,
            "unmasked_changed_pixels_pct": round(self.unmasked_changed_pixels_pct, 6),
            "unmasked_psnr": self.unmasked_psnr,
            "unmasked_ssim": round(self.unmasked_ssim, 6),
            "masked_mean_abs_diff": round(self.masked_mean_abs_diff, 4),
            "masked_changed_pixels_count": self.masked_changed_pixels_count,
            "total_pixels": self.total_pixels,
            "unmasked_pixels": self.unmasked_pixels,
            "masked_pixels": self.masked_pixels,
            "backend_used": self.backend_used,
            "detection_method": self.detection_method,
            "masked_reference_similarity": (
                round(self.masked_reference_similarity, 4)
                if self.masked_reference_similarity is not None
                else None
            ),
        }
        if self.per_defect_similarities:
            payload["per_defect_similarities"] = [
                round(score, 4) for score in self.per_defect_similarities
            ]
        if self.vlm_post_check_passed is not None:
            payload["vlm_post_check_passed"] = self.vlm_post_check_passed
        if self.refinement_history:
            payload["refinement_history"] = [item.to_dict() for item in self.refinement_history]
        return payload


def resolve_safe_path(root: Path, candidate: Path | str) -> Path:
    """Resolve a path and ensure it resides strictly inside the allowed root directory."""
    resolved_root = root.resolve()
    resolved_target = (resolved_root / candidate).resolve()
    if not resolved_target.is_relative_to(resolved_root):
        raise ConfigurationError(
            f"Path traversal rejected: '{candidate}' escapes root '{resolved_root}'."
        )
    return resolved_target


def load_pipeline_config(config_path: Path, base_dir: Path | None = None) -> PipelineConfig:
    """Load and validate pipeline configuration from YAML."""
    if not config_path.is_file():
        raise ConfigurationError(f"Configuration file not found: {config_path}")

    root = (base_dir or config_path.parent).resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle) or {}

    pipe_raw = raw.get("pipeline", {})
    mask_raw = raw.get("masking", {})
    comfy_raw = raw.get("comfyui", {})
    ver_raw = raw.get("verification", {})
    heur_raw = raw.get("heuristics", {})
    logo_raw = raw.get("logo_two_pass", {})
    ref_raw = raw.get("refinement", {})

    strategy = MaskingStrategy(mask_raw.get("strategy", MaskingStrategy.AUTO_VISION.value))

    dilation_ratio = float(mask_raw.get("mask_dilation_ratio", 0.018))
    feather_ratio = float(mask_raw.get("feather_sigma_ratio", 0.006))
    if not (0.0 <= dilation_ratio <= 0.25):
        raise ConfigurationError(
            f"mask_dilation_ratio must be in [0.0, 0.25], got {dilation_ratio}."
        )
    if not (0.0 < feather_ratio <= 0.1):
        raise ConfigurationError(f"feather_sigma_ratio must be in (0.0, 0.1], got {feather_ratio}.")

    diff_strength = float(comfy_raw.get("differential_diffusion_strength", 1.0))
    if not (0.0 <= diff_strength <= 1.0):
        raise ConfigurationError(
            f"comfyui.differential_diffusion_strength must be in [0.0, 1.0], got {diff_strength}."
        )
    birefnet_model_name = str(comfy_raw.get("birefnet_model_name", "birefnet.safetensors")).strip()
    if not birefnet_model_name:
        raise ConfigurationError("comfyui.birefnet_model_name must be a non-empty string.")

    min_masked_sim = float(ver_raw.get("min_masked_similarity", 0.0))
    if not (0.0 <= min_masked_sim <= 1.0):
        raise ConfigurationError(
            f"min_masked_similarity must be in [0.0, 1.0], got {min_masked_sim}."
        )

    erase_denoise = float(logo_raw.get("erase_denoise", 1.0))
    harmonize_denoise = float(logo_raw.get("harmonize_denoise", 0.48))
    erase_prompt = str(logo_raw.get("erase_prompt", DEFAULT_LOGO_ERASE_PROMPT)).strip()
    if not (0.0 < erase_denoise <= 1.0):
        raise ConfigurationError(
            f"logo_two_pass.erase_denoise must be in (0.0, 1.0], got {erase_denoise}."
        )
    if not (0.0 < harmonize_denoise <= 1.0):
        raise ConfigurationError(
            f"logo_two_pass.harmonize_denoise must be in (0.0, 1.0], got {harmonize_denoise}."
        )
    if not erase_prompt:
        raise ConfigurationError("logo_two_pass.erase_prompt must be a non-empty string.")

    max_retries = int(ref_raw.get("max_retries", 2))
    seed_stride = int(ref_raw.get("seed_stride", 1000))
    typography_denoise = float(ref_raw.get("typography_denoise", 1.0))
    lighting_denoise = float(ref_raw.get("lighting_denoise", 0.65))
    if not (0 <= max_retries <= 5):
        raise ConfigurationError(f"refinement.max_retries must be in [0, 5], got {max_retries}.")
    if seed_stride < 1:
        raise ConfigurationError(f"refinement.seed_stride must be >= 1, got {seed_stride}.")
    if not (0.0 < typography_denoise <= 1.0):
        raise ConfigurationError(
            f"refinement.typography_denoise must be in (0.0, 1.0], got {typography_denoise}."
        )
    if not (0.0 < lighting_denoise <= 1.0):
        raise ConfigurationError(
            f"refinement.lighting_denoise must be in (0.0, 1.0], got {lighting_denoise}."
        )

    inspector_wf_raw = pipe_raw.get(
        "inspector_workflow_path", "workflows/qwen3_vl_inspector_api.json"
    )
    birefnet_wf_raw = pipe_raw.get(
        "birefnet_workflow_path", "workflows/birefnet_silhouette_api.json"
    )

    return PipelineConfig(
        test_cases_dir=resolve_safe_path(root, pipe_raw.get("test_cases_dir", "test_cases")),
        outputs_dir=resolve_safe_path(root, pipe_raw.get("outputs_dir", "outputs")),
        workflow_path=resolve_safe_path(
            root, pipe_raw.get("workflow_path", "workflows/qwen_2_1_edit_api.json")
        ),
        inspector_workflow_path=resolve_safe_path(root, inspector_wf_raw),
        birefnet_workflow_path=resolve_safe_path(root, birefnet_wf_raw),
        masking=MaskingConfig(
            strategy=strategy,
            mask_dilation_ratio=dilation_ratio,
            feather_sigma_ratio=feather_ratio,
        ),
        comfyui=ComfyConfig(
            server_url=str(comfy_raw.get("server_url", "http://127.0.0.1:8000")),
            fallback_ports=tuple(int(p) for p in comfy_raw.get("fallback_ports", [8000, 8188])),
            timeout_seconds=float(comfy_raw.get("timeout_seconds", 180.0)),
            seed=int(comfy_raw.get("seed", 42)),
            steps=int(comfy_raw.get("steps", 20)),
            cfg=float(comfy_raw.get("cfg", 1.0)),
            denoise=float(comfy_raw.get("denoise", 1.0)),
            auto_launch=bool(comfy_raw.get("auto_launch", False)),
            differential_diffusion_strength=diff_strength,
            birefnet_model_name=birefnet_model_name,
        ),
        verification=VerificationConfig(
            diff_amplification_factor=float(ver_raw.get("diff_amplification_factor", 4.0)),
            strict_zero_outside_mask=bool(ver_raw.get("strict_zero_outside_mask", True)),
            min_masked_similarity=min_masked_sim,
            enable_vlm_post_check=bool(ver_raw.get("enable_vlm_post_check", False)),
        ),
        heuristics=HeuristicConfig(
            min_graphic_contrast_std=float(heur_raw.get("min_graphic_contrast_std", 14.0)),
            bg_color_distance_threshold=float(heur_raw.get("bg_color_distance_threshold", 28.0)),
            cloth_color_distance_threshold=float(
                heur_raw.get("cloth_color_distance_threshold", 44.0)
            ),
            chroma_distance_threshold=float(heur_raw.get("chroma_distance_threshold", 15.0)),
            connected_component_salience_threshold=float(
                heur_raw.get("connected_component_salience_threshold", 45.0)
            ),
            emblem_correlation_threshold=float(heur_raw.get("emblem_correlation_threshold", 0.75)),
            shift_y_threshold=float(heur_raw.get("shift_y_threshold", 0.25)),
            shift_x_threshold=float(heur_raw.get("shift_x_threshold", 0.22)),
        ),
        logo_two_pass=LogoTwoPassConfig(
            erase_denoise=erase_denoise,
            harmonize_denoise=harmonize_denoise,
            erase_prompt=erase_prompt,
        ),
        refinement=RefinementConfig(
            enabled=bool(ref_raw.get("enabled", False)),
            max_retries=max_retries,
            seed_stride=seed_stride,
            typography_denoise=typography_denoise,
            lighting_denoise=lighting_denoise,
        ),
    )
