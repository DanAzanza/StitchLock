# PROJECT.md — StitchLocker (`garment-fix-pipeline`) Project Memory

## 1. Project Overview & Architectural Boundaries
**StitchLocker (`garment-fix-pipeline`)** is an automated E-Commerce Garment Detail Correction pipeline that repairs hallucinated garment details (e.g., distorted logos, garbled typography, faulty stripes) on generated On-Model lookbook imagery using an authentic product reference packshot, while enforcing **0.0000% pixel alteration** (`unmasked_max_abs_diff == 0`, 2D Gaussian-windowed `unmasked_ssim == 1.0000`) outside the binary mask in the decoded 8-bit RGB buffer and verifying masked-region non-degeneracy and reference similarity (`masked_reference_similarity`).

### Layer Separation
- **Contracts & Schemas ([`src/models.py`](../src/models.py))**: Frozen dataclasses (`NormalizedBox`, `PixelBBox`, `DefectTarget`, `DefectAction`, `CaseManifest`, `LocalizationResult`, `LogoTwoPassConfig`, `RefinementConfig`, `ComfyCapabilities`, `VLMCriticVerdict`, `RefinementAttempt`, `DefectVerificationRegion`, `VerificationMetrics`, `VerificationStatus`, `HeuristicConfig`, `PipelineConfig`), configuration loader (`load_pipeline_config`), path traversal guard (`resolve_safe_path`), and domain exceptions (`PipelineError`, `ConfigurationError`, `LocalizationError`, `ComfyExecutionError`, `VerificationError`).
- **Stage 0 — VLM Defect Inspection, Parsing & Critic ([`src/vlm_inspector.py`](../src/vlm_inspector.py), [`src/vlm_parsing.py`](../src/vlm_parsing.py), [`src/vlm_heuristics.py`](../src/vlm_heuristics.py))**: Uses ComfyUI's built-in `TextGenerateV2` on `qwen3vl_8b_int8_convrot.safetensors` to classify reference type (`GARMENT` vs `LOGO`), verify defects (`has_defect`), localize `model_bbox_2d` / `ref_bbox_2d` with explicit `DefectAction` (`replace`/`erase`/`insert`), run single-image solo contrast re-grounding, apply CV salience/shift-splitting heuristics, and execute structured post-repair critique (`critique_repaired_detail`) for the agentic self-refining retry loop; fails fast with `ComfyExecutionError` when ComfyUI is offline.
- **Stage 1 — Auto-Localization, Masking & 2.5D Surface Warp ([`src/auto_masker.py`](../src/auto_masker.py), [`src/surface_warp.py`](../src/surface_warp.py))**: Zero-brush localization (`auto_vision` or deterministic `manifest_roi`). Produces full-resolution `binary_mask` ($\{0, 1\}$), strictly interior Euclidean distance-transform smoothstep `feathered_mask` ($[0.0, 1.0]$), `cropped_model_roi` (full frame or `256x256` micro-ROI), aligned `cropped_product_ref`, `cropped_mask_greyscale`, and 2.5D cloth-surface pre-composites driven by neural `BiRefNet` silhouettes when ComfyUI is live (with CV corner-color fallback offline).
- **Stage 2 — ComfyUI-Native Generative Restoration & BiRefNet Bridge ([`src/comfy_client.py`](../src/comfy_client.py))**: Shared headless ComfyUI REST/WebSocket transport helpers, `/object_info` capability probing (`probe_server_capabilities`), and `ComfyQwenBridge` executing [`workflows/qwen_2_1_edit_api.json`](../workflows/qwen_2_1_edit_api.json) (`DifferentialDiffusion` + `TextEncodeQwenImage21` + `VAEEncode` + `ImageToMask` + `SetLatentNoiseMask` + `KSampler`) and [`workflows/birefnet_silhouette_api.json`](../workflows/birefnet_silhouette_api.json) (`LoadBackgroundRemovalModel` + `RemoveBackground`). Fails fast with `ComfyExecutionError` on edit calls when ComfyUI is unreachable.
- **Restoration Strategy & Agentic Retry ([`src/restoration.py`](../src/restoration.py))**: Sequential multi-defect loop (`execute_multi_defect_restoration`), configurable 2-pass standalone logo flow (`restore_standalone_logo_two_pass` via `LogoTwoPassConfig`), and adaptive self-refining retry parameter builder (`build_adaptive_retry_params` via `RefinementConfig`).
- **Stage 3 — Strict Pixel-Lock Compositor ([`src/compositor.py`](../src/compositor.py))**: Resizes restored ROI back to `context_bbox`, compensates boundary VAE color shift, blends inside the mask via `feathered_mask`, and enforces the hard bitwise pixel lock (`np.where(binary_mask[..., None] > 0, blended_image, original_image)`).
- **Stage 4 — Automated Verification Gate & Offline Evaluation ([`src/verifier.py`](../src/verifier.py), [`src/evaluator.py`](../src/evaluator.py), [`scripts/evaluate.py`](../scripts/evaluate.py))**: Computes boundary-isolated 2D Gaussian-windowed `unmasked_ssim`, verifies each defect region individually (`per_defect_similarities`, `masked_reference_similarity = min(...)`), reports honest `NO_DEFECT` status via `verify_no_defect`, supports opt-in VLM post-checks and self-refinement history, renders 4-panel reports/diff heatmaps, and provides an offline before/after + template-NCC evaluation harness with baseline ratchet checks.
- **Compliance & Housekeeping Utilities ([`src/metadata.py`](../src/metadata.py), [`src/housekeeper.py`](../src/housekeeper.py))**: Zero-recompression PNG `tEXt` chunk processor injecting non-cryptographic provenance/audit tags without touching `IDAT` pixels or `iCCP` profiles; sandboxed cleanup of temporary local ComfyUI assets.
- **Orchestration & Entrypoints ([`src/pipeline.py`](../src/pipeline.py), [`src/ui_handlers.py`](../src/ui_handlers.py), [`src/ui_custom_handlers.py`](../src/ui_custom_handlers.py), [`src/fixtures.py`](../src/fixtures.py), [`src/comfy_launcher.py`](../src/comfy_launcher.py), [`run_batch.py`](../run_batch.py), [`app.py`](../app.py), [`setup_test_cases.py`](../setup_test_cases.py))**: Flat `<name>.*` + `<name>_reference.*` case discovery, thread-safe `ComfyServerManager`, agentic self-refinement controller (`_run_self_refining_loop`, `--refine` CLI flag), flat `outputs/<name>.png` (preserving source RGB ICC profiles & RGBA alpha channels) + `outputs/_reports/`, atomic `.part` staging writes, Gradio 6.0+ Studio UI, and modular test suites in `tests/`.

### Mathematical & Systems Foundations
- **Interior Distance-Transform Smoothstep Feathering ([`src/auto_masker.py`](../src/auto_masker.py))**:
  - Euclidean distance $D(y, x) = \min_{(y', x'): M_{\text{bin}}(y', x') = 0} \sqrt{(y - y')^2 + (x - x')^2}$ is normalized over $w_{\text{ramp}} = 1.8\sigma$ and mapped through $C^1$ Hermite smoothstep $\alpha(y, x) = 3t^2 - 2t^3$ for $M_{\text{bin}}(y, x) = 1$ (and strictly $0$ for $M_{\text{bin}}(y, x) = 0$).
  - Small non-erase targets ($\le 8\%$ of image dimensions on $\ge 512\text{ px}$ frames where dilated bounds fit `crop_side`) use local `256x256` micro-ROI crops (`_build_micro_roi_crops`) with scale-matched reference crops (`4x` effective latent supersampling inside ComfyUI's `1.0 MP` scaler) and strict `[bx2 - crop_side, bx1]` containment clamping.
- **VLM Connected-Graphic Expansion, Shift-Splitting & Multi-Zone Micro-Emblem Detection ([`src/vlm_inspector.py`](../src/vlm_inspector.py), [`src/vlm_heuristics.py`](../src/vlm_heuristics.py))**:
  - `refine_connected_graphic_box` expands truncated VLM boxes downward across connected high-contrast graphic/signature pixels while rejecting border-touching stripes.
  - `split_misplaced_defect_if_shifted` compares garment-relative logo coordinates against segmented garment silhouettes and splits vertically or horizontally misplaced logos into ordered **Pass 1 (`ERASE`)** + **Pass 2 (`INSERT`)** targets (`is_erase_defect` sorted first; solo reference re-grounding skipped on plain-cloth erase passes).
  - `detect_micro_emblem_defect` builds dynamic garment-silhouette-relative `3×3` scan zones (`_build_garment_scan_zones`, up to 9 interior zones using border-connected backdrop segmentation `_compute_foreground_mask` with `0.15–0.85` interior fallback when unsegmented) and triggers restoration when normalized `64×64` contrast-pattern correlation falls below `HeuristicConfig.emblem_correlation_threshold` (`0.75`).
- **Hard Bitwise Pixel-Lock, Calibrated `128×128` Masked Similarity & Boundary-Isolated 2D SSIM ([`src/compositor.py`](../src/compositor.py), [`src/verifier.py`](../src/verifier.py))**:
  - After perimeter VAE luminance/tint offset compensation (`[-12, +12]` RGB levels across $0.02 < \alpha < 0.55$) and Lanczos-4 stitching into `context_bbox`, `PixelLockCompositor.composite` enforces $I_{\text{final}}(y, x, c) = I_{\text{orig}}(y, x, c)$ for all $M_{\text{bin}}(y, x) = 0$, guaranteeing $\max_{\Omega_{\text{unmasked}}} |I_{\text{final}} - I_{\text{orig}}| = 0$ and $11 \times 11$ ($\sigma = 1.5$) Gaussian-windowed $\text{SSIM}(\Omega_{\text{unmasked}}) = 1.0000$ in the decoded 8-bit RGB buffer.
  - Inside `binary_mask > 0`, `PixelLockVerifier._score_masked_island` applies a plain-cloth Sobel/std uniformity gate for `ERASE` passes and scores graphic repairs via salient border trimming (`_crop_salient_graphic`) at `128×128` (2D Gaussian SSIM, Sobel edge-gradient NCC, color stats, and histograms); opt-in `enable_vlm_post_check` adds fail-closed `Qwen3-VL` semantic/OCR verification (`run_vlm_post_check`).
- **Zero-Recompression PNG `tEXt` Provenance ([`src/metadata.py`](../src/metadata.py))**:
  - Parses raw PNG binary chunks (`IHDR` $\dots$ `IEND`), verifies IEEE 802.3 CRC32 checksums, strips proprietary ComfyUI `workflow`/`prompt` graphs, and injects standard non-cryptographic EU AI Act Article 50 / Pixel-Lock `tEXt` audit tags before `IEND` without recompressing `IDAT` pixel data or dropping `iCCP` chunks.

---

## 2. Runtime & Filesystem Constraints
- **Platform**: Windows 11 / PowerShell 7+ and Linux (`bash`) hosts; multi-OS GitHub Actions CI matrix (`ubuntu-latest`, `windows-latest`, Python `3.11` & `3.12`).
- **Python & Dependency Runtime**: Project targets Python `>= 3.11`; uses `opencv-python-headless` for X11/libGL-free execution on Linux CI runners; `.gitattributes` enforces `eol=lf` on `*.sh` launchers (`install.sh`, `run_pipeline.sh`) and `eol=crlf` on `*.bat`.
- **Windows Local SSD Virtualenv (`%LOCALAPPDATA%\StitchLocker\.venv`) vs. Google Drive Mount (`G:\`)**:
  - `install.bat` and `run_pipeline.bat` place and resolve `.venv` under `%LOCALAPPDATA%\StitchLocker\.venv` (on local `C:\` SSD) before falling back to workspace `.venv`, avoiding the `~80s` module-import penalty incurred when loading thousands of small `.py` files over the virtual Google Drive filesystem (`G:\`).
  - Always reconfigure standard streams (`sys.stdout.reconfigure(encoding="utf-8")`) in CLI entrypoints and invoke `cd /d "%~dp0"` (or `cd "$(dirname "$0")"`) in launcher scripts.
  - Write all image and JSON outputs via temporary `.part` staging files (`*.<pid>_<ns>.part`) followed by atomic `Path.replace()` to prevent partial reads by background cloud sync or Windows Search indexers.
  - Validate all manifest and config paths with `resolve_safe_path(root, candidate)`.

---

## 3. Central Verification & Execution Commands
- **Full Local CI Parity Gate (Linter + Formatter + Pytest Suite)**:
  ```powershell
  python scripts/run_ci_locally.py
  ```
- **Generate / Reset Sample Test Cases (`test_cases/`)**:
  ```powershell
  python setup_test_cases.py --force
  ```
- **Run Zero-Touch Batch Pipeline & Verification Gate** *(requires live ComfyUI server)*:
  ```powershell
  python run_batch.py
  python run_batch.py --refine
  ```
- **Evaluate Saved Outputs & Baseline Ratchet**:
  ```powershell
  python scripts/evaluate.py
  ```
- **Launch Interactive Gradio Web UI**:
  ```powershell
  python app.py
  ```
- **Individual Quality Gate Commands**:
  ```powershell
  python -m ruff check .
  python -m ruff format --check .
  python -m pyright
  python -m pytest tests -v
  ```

---

## 4. Commit Scopes
- `[core]` — Domain models, configuration, and path guards in `src/models.py`
- `[masker]` — Auto-localization and distance-transform mask generation in `src/auto_masker.py`
- `[comfy]` — Headless ComfyUI VLM/Edit clients and workflow graphs in `src/vlm_inspector.py`, `src/comfy_client.py`, and `workflows/`
- `[compositor]` — Strict pixel-lock stitching in `src/compositor.py`
- `[verifier]` — Automated verification gate and 4-panel report rendering in `src/verifier.py`
- `[metadata]` — Zero-recompression PNG chunk provenance processing in `src/metadata.py`
- `[housekeeper]` — Local ComfyUI intermediate asset cleanup in `src/housekeeper.py`
- `[pipeline]` — Orchestration, CLI runner, Gradio UI, and fixtures (`src/pipeline.py`, `run_batch.py`, `app.py`, `setup_test_cases.py`)
- `[ci]` — CI runner, GitHub workflows, and repository configs (`src/ci.py`, `scripts/run_ci_locally.py`, `.github/`, `pyproject.toml`)
- `[test]` — Automated unit, boundary, and negative tests in `tests/`
- `[docs]` — Architecture documentation and `README.md`
