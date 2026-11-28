# MEYE raw-mask pilot

Date: 2026-10-22. Status: inference pilot complete; no package integration or training.

## Finding

The pretrained MEYE mouse-only 2025 model produces a compact pupil mask without the
large spurious regions on the user's specific failure frame,
`HQL090_sleep251012_003_eye_31866.png`. Its raw thresholded mask has one connected
component; the current packaged U-Net produces four. No component selection,
morphology, ellipse fitting, or eye/blink gating was applied.

This success does not generalize uniformly across the pilot. In
`HQL090_sleep251012_003_eye_35381.png` (comparison 081), the 2025 model returns a small
region near a reflection despite the visibly broad dark pupil; the current model's
mask covers the broad pupil. Other narrow/partially closed-eye cases produce empty
MEYE masks. Some empty predictions may be appropriate when the pupil is hidden;
these frames need reference labels before being counted as errors.

Recommendation: retain MEYE as a useful pretrained baseline and possible fine-tuning
candidate, not an established replacement. Review the failure cases and label a
small independent evaluation panel before selecting or calibrating a model.

On 2026-10-31, the maintainer reported scanning some full-collection predictions
and finding MEYE no better than our model. This is a qualitative user review, not
a labeled accuracy comparison; it provides no reason to promote MEYE as the default.

## Training-data provenance checked 2026-10-31

- Our packaged checkpoint records an all-labeled refit on 615 pairs.
- The downloaded `meye-2022-01-24-details.txt` lists 14,041 examples total:
  9,828 training, 2,822 validation, and 1,391 test. Training therefore used about
  16 times our number of examples. Its data parameter references both
  `data/NN_human_mouse_eyes` and `data/newDataset`; the extra folder's composition
  is not documented in that file. These counts must not be presented as 14,041
  training examples or 9,828 mouse-only examples.
- The [original public dataset](https://zenodo.org/records/4488164) described in the
  [2021 paper](https://www.eneuro.org/content/8/5/ENEURO.0122-21.2021) has 11,897
  grayscale eye images: 7,612 mouse and 4,285 human. Mouse images include 5,061
  head-fixed IR images and 2,551 two-photon images; the latter can show bright
  rather than dark pupils. This original dataset count is distinct from the
  later checkpoint's reported train/validation/test counts.
- The [official release](https://github.com/fabiocarrara/meye/releases/tag/v0.1.1)
  describes `meye-2025-03-12-Offline.h5` as trained only on mice using an unpublished
  dataset. Its training count and detailed composition were not established.

Different crop, camera, pupil-size, illumination, or occlusion distributions are
plausible explanations for limited transfer despite more data, but the comparison
has not isolated the cause of the errors.

## Inputs and method

- 85 original input PNGs from 10 directories under `images_test/`.
- Eight approximately evenly spaced entries in each directory's sorted filename list,
  plus the user's example and four neighboring entries. This is a convenience sample,
  not a random independent test set or uniformly sampled source-video time series.
- The manifest records every path and source image size. Prediction overlays and
  earlier generated results were excluded from the inputs.
- Current checkpoint: `615pupils_thresh=0.5_iou=0.6080.pth`, unchanged resize-and-pad
  preprocessing to 148 x 148, all threshold-passing regions retained.
- MEYE: largest centered square ROI, grayscale, resize to the checkpoint input size
  using Pillow's default bicubic image resampling, intensity divided by 255, following
  the upstream inference recipe. Different models retain their own preprocessing.
- Pupil output channel 0, following the upstream offline notebook. The 2025 model's
  second segmentation channel is saved but not used or assigned an anatomical meaning.
- Main comparison threshold: 0.5, the upstream CLI default; diagnostics also computed
  at 0.25 and 0.75 without tuning a threshold against these unlabeled images.
- Masks are thresholded in native model coordinates. Nearest-neighbor remapping to
  source coordinates is used only for display. The user's detailed comparison shows
  the same centered 148-source-pixel crop for all models.

The main masks were run using TensorFlow 2.20.0/Keras with `training=False`. An initial
Keras/PyTorch-backend smoke test was superseded by the TensorFlow run. An older ONNX
release artifact did not match its HDF5 counterpart numerically in a smoke check and
was not used for the comparison. Both MEYE models in the final gallery use their
HDF5 checkpoints under the same TensorFlow runtime.

## Raw-mask diagnostics

| Model | Empty masks | Exactly one component | Multiple components |
| --- | ---: | ---: | ---: |
| Current U-Net | 1 | 73 | 11 |
| MEYE mouse-only 2025 | 28 | 43 | 14 |
| MEYE published 2022 | 24 | 38 | 23 |

Counts are at threshold 0.5 and include one-pixel components. They are shape/coverage
diagnostics, not accuracy scores. A single blob can still be the wrong region, and
an empty mask can be correct during closure. The pilot has no reference pupil masks,
so no IoU/Dice, sensitivity, or overall accuracy comparison is claimed. The package
model's labeled-data exposure also differs from these externally pretrained models.

## Models and runtime

- Mouse-only 2025: 4,349,791 parameters, 256 x 256 input, 17,643,556-byte checkpoint.
- Published 2022: 270,144 parameters, 128 x 128 input, 1,200,132-byte checkpoint.
- Current U-Net: 467,331 parameters, 148 x 148 input, 1,901,199-byte checkpoint.
- [Official release](https://github.com/fabiocarrara/meye/releases/tag/v0.1.1),
  [upstream inference](https://github.com/fabiocarrara/meye/blob/master/predict.py),
  [offline notebook](https://github.com/fabiocarrara/meye/blob/master/pupillometry-offline-videos.ipynb).
- Source snapshots, license, model SHA-256 values, software versions, input manifest,
  and timings are retained with the local experiment. Models and dependencies remain
  outside the installed package and outside version control, under ignored `results/`.
- Dependencies were isolated using `pip --target`; the existing conda environment was
  not modified. Pip's sandbox temp permissions were resolved with a local temp path.
  TensorFlow's wheel exceeded Windows path limits when installing C++ headers; the
  runtime was extracted without unused `tensorflow/include/` headers. This is a local
  experiment runtime, not a production dependency setup.
- Current inference used CUDA, whereas TensorFlow MEYE inference used CPU. Timings
  include the first batch and are not a fair speed benchmark between models.

## Local deliverables and reproduction

The later full-collection run is separate: `scripts/meye/predict_images.py` writes
model-specific predictions under `images_test_prediction/`. The
[2026-10-26 input audit](test_session_audit_2026-10-26.md) explains training-session
overlap and missing materialized folds. These additional unlabeled predictions do
not establish segmentation accuracy; the original 85-frame pilot remains intact.

The maintained comparison runner and directory guide live in
[`scripts/meye/`](../../scripts/meye/README.md). Downloaded upstream code snapshots
are in `results/meye_pilot_2026-10-22/upstream/`; this is not a full MEYE clone.
Models and isolated dependencies stay alongside the local outputs.

The following paths are relative to repository root and intentionally ignored:

- `results/meye_pilot_2026-10-22/index.html`: all 85 side-by-side comparisons.
- `results/meye_pilot_2026-10-22/target_comparison.png`: the user's example.
- `results/meye_pilot_2026-10-22/comparisons/081.png`: a strongly dilated-pupil failure.
- `results/meye_pilot_2026-10-22/contact_sheets/`: 11 overview pages.
- `results/meye_pilot_2026-10-22/masks/`: 255 unfiltered native binary masks.
- `results/meye_pilot_2026-10-22/probabilities/`: 85 native prediction archives.
- `results/meye_pilot_2026-10-22/manifest.json`, `metrics.csv`, `summary.json`.

Run with the existing environment Python:

```powershell
C:\Users\yzhao\miniconda3\envs\pupil_tracking\python.exe scripts/meye/run_comparison.py
```

Add `--render-only` to rebuild comparison images from saved predictions without
rerunning inference. The local `deps/` and `tf_deps/` folders must remain available.

Verification: both HDF5 models loaded and predicted all 85 inputs; finite/range
assertions passed; manifest, array, mask, and metric counts were checked. The target
and representative successes/failures were visually inspected. Focused Ruff and Black
checks passed for the experiment runner; documentation whitespace/local links were
checked. Package code was not changed by this pilot and the package test suite was
not rerun.
