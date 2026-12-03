# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.5.0b1] - 2026-12-03

### Changed

- The opt-in beta packages the joint pupil and eye model as the default.
  A plain `pip install mouse-pupil-analysis` continues to select the stable release.
- The analysis CSV reports `estimated_pupil_diameter` in frame pixels.
  This is the value previously reported as `pupil_diameter_input_pixels`.
  `pupil_flag` lists post-checks on detected masks. Velocity results use
  `timestamp`, `pupil_center_x`, `pupil_center_y`, and `pupil_speed`.
- Joint checkpoints report `estimated_eye_area`, `eye_width`, `eye_height`,
  `eye_aspect_ratio`, and `eye_flag`.
- Overlay output writes one PNG per frame, with the eye outline for joint
  checkpoints. The prediction iterator provides the binary eye arrays.
- `--show-all-heads` adds the geometry circle and center and dashed white outlines
  of discarded pupil blobs to the ordinary overlay.

### Deprecated

- `--geometry-head-only` is hidden from help. Existing commands still show
  the geometry circle and center by themselves and emit a deprecation warning.

### Removed

- Removed the `--raw-segmentation`, `--prefer_geometry_component`, and
  `--prefer_central_component` CLI options and their aliases. The CLI selects
  pupil components automatically using the checkpoint's available weights.
  Explicit selection settings remain available in the Python API.

### Fixed

- Accept closed/uncertain eye marker shapes as well as image flags during eye
  import, and tolerate numerical round-off at image borders without accepting
  genuinely out-of-image polygons.
- Avoid an intermittent CPU square-root accuracy issue in experimental geometry
  gating, keeping its numerical tests strict. Shipped inference is unaffected.

### Added

- Active-session mask regeneration from editable JSONs, with a dry-run check;
  new-session intake preserves the JSONs beside imported images.
- Experimental joint pupil/eye segmentation with overlapping masks, optional
  `--eye-segmentation` training/CV, and independent eye-loss weighting. Unreviewed
  eye labels are ignored. Existing checkpoints can initialize the extra channel.
- Eye-label import for existing sessions without changing pupil masks or fold
  assignments. Joint checkpoints expose eye areas and cyan eye outlines at
  inference, with an independent `--eye-thresh` setting.
- Joint checkpoints report eye area and the largest eye blob's width, height,
  and aspect ratio. The CSV flags empty masks, multiple blobs, and ratios below 0.20
  or above 1.50. Unusually narrow and wide eye masks receive a width warning.
  The analysis plot shows eye ratios and eye warnings.
- Joint segmentation and geometry training/fine-tuning through `--geometry-loss`
  (on by default for normal training and cross-validation commands), with
  `--no-geometry-loss` for mask-only output. Older checkpoints and saved recipes
  remain supported; legacy mask checkpoints can gain a new geometry head.

## [0.4.1] - 2026-11-11

### Added

- `--geometry-head-only` to save the predicted circle and center without
  segmentation colors, with a one-line Usage example and Python API support.
- Optional `--show-all-heads` overlays for full geometry checkpoints: all blobs
  retain their segmentation confidence colors alongside the yellow geometry
  circle and center. A subtle dashed contour identifies the retained mask.
- `--raw-segmentation` for inspecting the segmentation head before component
  selection, and combined-head inspection examples in Usage.

### Changed

- Mean segmentation confidence is diagnostic only; it no longer rejects or warns
  on tracking measurements. Pixel thresholding and probability-weighted centers
  are unchanged.
- Geometry selection keeps every whole blob with
  at least 20% of its area inside the predicted circle, including single-blob
  rejection and empty results. Measurements and centers use all retained pixels.
  Checkpoint weights, training loss, and the calibrated threshold are unchanged.

### Deprecated

- `--prefer_central_component`: the CLI warns when this legacy image-center
  override is used. It still works for compatibility; omit it to use the
  checkpoint's default geometry selection for two-head models.

### Fixed

- Restore full-image resize-and-pad overlay displays so larger input frames are
  not cut off by a centered source crop. Prediction and measurement are unchanged.
- Package the full two-head checkpoint for geometry-based mask selection. Published v0.4.0
  incorrectly shipped the segmentation-only export and omitted this inference
  step. The trained weights and calibration are unchanged; the full geometry
  weights are now retained. The predicted circle selects whole blobs without
  clipping accepted components.

## [0.4.0] - 2026-11-09

### Added

- An experimental BCE plus soft Dice training loss and a matched, session-held-out
  comparison runner with per-session scores and raw-mask review galleries.
- Experimental pupil center and radius supervision, four-fold geometry training,
  and whole-component selection using the predicted center.

### Changed

- The packaged default checkpoint is the 615-pair refit trained with auxiliary
  pupil center and radius supervision. It uses the ungated mask output and a
  calibrated prediction threshold of 0.525.
- Diagnostic mask overlays use a centered source-image crop.

## [0.3.0] - 2026-08-26

### Added

- An interactive fold manager (`python training\review_folds.py`) for reviewing session-level
  assignments, comparing pupil-size and lighting summaries, and reserving a validation session.
- Frame recommendation that ranks informative frames from a completed cross-validation committee.
- Optional `--prefer_central_component` analysis postprocessing for separate off-center dark
  structures.

### Changed

- The packaged default model is now the 615-image, all-labeled model selected from grouped
  cross-validation. It uses a calibrated prediction threshold of 0.5.
- Training data is organized by recording session. Normal training reserves one session for
  validation; cross-validation is available when comparing configurations.
- The training and sample-data guides now use the same focused, session-and-fold terminology.

### Fixed

- Cross-validation now has a 200-epoch limit, a 20-epoch validation patience, and portable
  all-labeled training recipes.
- Package checks now verify the selected all-labeled model and its source cross-validation recipe
  before packaging.
- Analysis and frame-directory workflows document their acquisition-rate requirements more
  clearly.

## [0.2.0] - 2026-08-12

Everything between the `v0.1.4` tag (2026-06-12) and this release, including the
pupil-center velocity feature, first ships here. Version 0.1.3 was never released.

### Added

- Opt-in pupil-center tracking and velocity analysis via `--calculate_velocity` and
  `--acquisition_fps`. Timestamps derive from the source-frame index and the actual
  acquisition rate rather than the video container's playback rate.
- Per-frame segmentation quality control with a three-state `tracking_status`
  (`valid` / `warning` / `invalid`) and a concise `quality_reason`.
- Temporal area validation that flags abrupt component-area changes as usable warnings.
- Translucent yellow-orange-red confidence-heatmap overlays via `--output_mask_dir`,
  with center markers distinguishing accepted from rejected candidates.
- A public Python API. `analyze_video(...)`, `analyze_frames(...)`, `run_analysis(...)`,
  `AnalysisConfig`, and `AnalysisResult` are importable from `mouse_pupil_analysis` and return
  the analysis table as a DataFrame instead of requiring the CSV to be read back.
  Names resolve lazily, so `import mouse_pupil_analysis` does not load PyTorch.
- `pupil_diameter_input_pixels`, reporting pupil diameter at the scale of the image that
  was supplied rather than the 148 x 148 model image. For video input that is the source
  frame; for `image_dir` input it is whatever the caller prepared. Pixels remain
  uncalibrated, so cross-recording comparison still requires matching optics or a scale
  factor this package does not infer.
- `--num_workers` on the CLI and `num_workers` in the API. The dataloader worker count
  was previously hardcoded to 4; it now defaults to at most 4, capped by CPU count.
- `show_progress`, off by default, so library callers get no stderr output. The console
  scripts opt in, leaving terminal behavior unchanged.
- Checkpoints passed with `--checkpoint` no longer have to use spatial attention.
  The architecture is read from the checkpoint's own weights, and a genuinely
  incompatible file now reports which checkpoint failed and why instead of raising a
  raw state-dict key error.
- `mouse_pupil_analysis.__version__`, resolved from installed distribution metadata so the
  package, `pyproject.toml`, and `CITATION.cff` cannot silently disagree.
- PyPI project metadata: long description, keywords, trove classifiers, and project URLs.
- A `sample_data/` fixture of real pupil images published with permission, plus
  end-to-end tests over a synthetic video and real-image regression tests over the
  fixture. Synthetic input segments plausibly regardless of which weights are loaded,
  so only the real-image tests detect a corrupted or swapped checkpoint.

### Fixed

- `training/labelme_json2png.py` still wrote to `masks_validation/`, which the pool merge
  had deleted, and picked its target through an edited `dataset_type` variable. It now
  walks the session folders, writes each mask beside its image, takes `--data-root` and
  `--session`, and skips masks that already exist.

- A manifest's recorded provenance `source` degraded to `frozen` on every regeneration,
  so the manifest differed from itself on a no-op rerun and, worse, the census warning
  about sessions with no recorded provenance fired once and then silently retired. The
  recorded *session* still wins; the *source* now reports what the live sources say. A
  batch fallback no longer counts as contradicting a recorded session either, so removing
  a sidecar row does not read as a deliberate reassignment.

### Changed

- **Breaking (packaging).** The distribution is renamed from `pupil-tracking` to
  `mouse-pupil-analysis`. The name `pupil-tracking` on PyPI belongs to an unrelated
  project by a different author. Install with `pip install mouse-pupil-analysis`.
  The import is now `mouse_pupil_analysis`, matching the permanent project identity;
  `import pupil_tracking` no longer resolves to this project. The established
  `run-pupil-analysis` and `extract-frames` commands are unchanged, so command-line
  users are unaffected. No compatibility package is shipped: the unrelated
  `pupil-tracking` distribution installs its own `pupil_tracking/__init__.py`, and
  claiming that path from here would let the two distributions overwrite and delete
  each other's files. This release predates the first PyPI publication of
  `mouse-pupil-analysis`, so no published Python API is broken.
- **Pupil diameters change by +0.1275%.** The equivalent-circle conversion factor was
  the rounded literal `1.27`; it is now derived exactly as `4 / pi` (1.273240). Reported
  diameters are therefore a factor of `sqrt(4 / pi / 1.27)` = 1.001275 larger than in
  0.1.4. The difference is far below segmentation noise, but it is not nothing: do not
  pool diameters computed across this version boundary without noting it.
- Unified the analysis outputs into one `*_pupil_analysis.csv` and one
  `*_pupil_analysis.png` per run, replacing the separate diameter and tracking artifacts.
- Extracted frames are named from the one-based source-frame number, so image names
  remain traceable to the original recording under sampled extraction.
- Split the pipeline into focused modules. Inference streams one prediction at a time
  through `pupil_predictions`, `tracking`, and `extract_frames` instead of retaining every
  float probability map. Orchestration moved to `api`, output assembly to `results` and
  `plotting`, and `dataset` split into `preprocessing` (inference) and `augmentation`
  (training). `InferenceDataset` and `SegmentationDataset` replace the polymorphic
  `PupilDataset`, which returned either `(image, name)` or `(image, mask)`.
- Library modules log through the standard `logging` module instead of printing, so
  embedding applications can silence or capture output.
- Invalid command-line argument combinations now print usage text and exit, instead of
  raising an uncaught `ValueError` traceback.
- The packaged checkpoint is now located on first use rather than at import time, so
  importing the package no longer touches the filesystem or fails when checkpoints are
  absent. Checkpoint lookup also no longer returns a path from an exited
  `importlib.resources.as_file` block.
- Frame-to-frame kinematics are computed column-wise rather than row by row, which
  matters for long recordings. Verified equivalent to the previous implementation over
  randomized inputs covering gaps, invalid frames, and varied acquisition rates.
- Source-image dimensions are read once during inference and reused, removing a
  per-frame file open from velocity mode.
- Training images and masks are paired by filename stem through one shared helper used by
  both `training/run_train.py` and `training/check_augmentation.py`, and a mismatch in
  either direction now fails loudly. Both scripts previously sorted the two directories
  independently, which silently trained against misaligned labels whenever the folders
  diverged. `run_train.py` also seeds `random`, `numpy`, and `torch`.

### Deprecated

- `mouse_pupil_analysis.dataset` and its `PupilDataset`; import from
  `mouse_pupil_analysis.preprocessing` or `mouse_pupil_analysis.augmentation` instead.
  The shim keeps the original call signature,
  but it is now a factory function rather than a class, so `isinstance` checks and
  subclassing no longer work.
- `generate_pupil_mask_prediction`; use `analyze_frames` for the full pipeline.

## [0.1.4] - 2026-06-12

### Added

- `CITATION.cff` and MIT license metadata so GitHub can display citation information.
- Collaboration and project-overview documentation.

### Fixed

- `training/labelme_json2png.py` still wrote to `masks_validation/`, which the pool merge
  had deleted, and picked its target through an edited `dataset_type` variable. It now
  walks the session folders, writes each mask beside its image, takes `--data-root` and
  `--session`, and skips masks that already exist.

- A manifest's recorded provenance `source` degraded to `frozen` on every regeneration,
  so the manifest differed from itself on a no-op rerun and, worse, the census warning
  about sessions with no recorded provenance fired once and then silently retired. The
  recorded *session* still wins; the *source* now reports what the live sources say. A
  batch fallback no longer counts as contradicting a recorded session either, so removing
  a sidecar row does not read as a deliberate reassignment.

### Changed

- The trained checkpoint ships as package data, so no separate download is required.
- Pinned Black and Ruff versions in CI.

## [0.1.2] - 2026-01-27

### Added

- Packaged the project with `pyproject.toml` and the `run-pupil-analysis` and
  `extract-frames` console scripts.
- GitHub Actions CI running Ruff, Black, and Pytest.

Changes before 0.1.2 predate this changelog; see the Git history for details.

[Unreleased]: https://github.com/yzhaoinuw/mouse-pupil-analysis/compare/v0.5.0b1...HEAD
[0.5.0b1]: https://github.com/yzhaoinuw/mouse-pupil-analysis/compare/v0.4.1...v0.5.0b1
[0.4.1]: https://github.com/yzhaoinuw/mouse-pupil-analysis/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/yzhaoinuw/mouse-pupil-analysis/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/yzhaoinuw/mouse-pupil-analysis/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/yzhaoinuw/mouse-pupil-analysis/compare/v0.1.4...v0.2.0
[0.1.4]: https://github.com/yzhaoinuw/mouse-pupil-analysis/compare/v0.1.2...v0.1.4
[0.1.2]: https://github.com/yzhaoinuw/mouse-pupil-analysis/releases/tag/v0.1.2
