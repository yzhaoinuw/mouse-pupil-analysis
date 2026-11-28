# MEYE experiments

## Local pupil-only fine-tuning

The maintainer authorized fine-tuning MEYE alone. Our shipped U-Net remains the
practical reference and is not retrained for a matched comparison.

```powershell
C:\Users\yzhao\miniconda3\envs\pupil_tracking\python.exe scripts/meye/finetune.py
```

The default experiment is `checkpoints_exp/meye_mouse_2025_finetune_2026-10-31/`.
It reads the existing split manifest and original labeled pool directly: 467 pairs
train, 144 from development fold 0 validate, and four holdout pairs remain excluded.
The manifest and materialized folds are not modified. Training uses the native
256-square MEYE preprocessing, paired geometric and mild intensity augmentation,
Adam at 0.0001, BCE on pupil channel 0, and at most 40 epochs with patience 8.
Validation mean per-image IoU at threshold 0.5 selects the checkpoint, including
the pretrained starting point as a candidate. Other output channels have no loss;
the classification layer's weights are frozen. Auxiliary predictions are not
validated for use after adapting the shared features.

The run saves `best.pt`, `history.csv`, `split.json` with source/mask hashes,
`run.json`, and before/after validation details. `best.pt` contains all model weights
and the original architecture checkpoint's path/hash. `checkpoint_io.py` loads that
original HDF5 architecture and restores these weights. Keep the original checkpoint
available at the recorded path. This avoids a full `.keras` save that stalled in
the local Keras/PyTorch runtime; it is not an installed-package checkpoint.

To write predictions into a separate model folder:

```powershell
C:\Users\yzhao\miniconda3\envs\pupil_tracking\python.exe scripts/meye/predict_images.py --backend torch --checkpoint checkpoints_exp/meye_mouse_2025_finetune_2026-10-31/best.pt --model-name meye_mouse_2025_finetuned_2026-10-31
```

Both training and prediction helpers refuse to overwrite existing output runs.
Choose another `--output-dir` for a new run. This is an exploratory adaptation
trial; its validation scores do not establish superiority over the shipped U-Net.

After predictions finish, `python scripts/meye/render_finetune_review.py` builds
a 12-frame review gallery and contact sheet using fixed IDs from the original
pilot. Existing U-Net predictions are reused; the review does not rerun our model.
The [fine-tuning report](../../treaty_docs/reports/meye_finetune_2026-10-31.md)
records the selected checkpoint, results, and remaining visual-review work.

## Full test-image predictions

All original PNGs under `images_test/` can be processed with:

```powershell
C:\Users\yzhao\miniconda3\envs\pupil_tracking\python.exe scripts/meye/predict_images.py --backend torch
```

The helper uses the same local downloaded HDF5 models and dependencies described
below. It skips derived prediction/result/preview folders. Each checkpoint has a
separate directory under ignored `images_test_prediction/`:

- `meye_mouse_2025/` and `meye_published_2022/` contain
  `predicted_masks_<input-folder>/` confidence overlays, `raw_masks/<input-folder>/`
  native binary masks, a per-image `manifest.csv`, and `run.json` provenance.
- Overlays show a centered 148-source-pixel crop with a yellow/orange/red confidence
  tint; binary masks retain the native 256 or 128 model grid. Masks use threshold
  0.5, pupil channel 0, and no component filtering, morphology, or blink gating.
- Existing U-Net outputs were moved unchanged into `unet_attention/`. Their historical
  generation settings were not reconstructed or rerun.

The torch option uses Keras on CUDA with TF32 disabled. Against the saved TensorFlow
pilot, all 85 thresholded pupil masks matched for each MEYE checkpoint; maximum
probability differences were below 0.000004. Omitting `--backend torch` uses the
slower TensorFlow CPU path. The helper refuses to overwrite a model output directory;
use a new `--output-dir` for another experiment. `--models` selects either checkpoint.

To recheck test-session membership without changing the folds:

```powershell
C:\Users\yzhao\miniconda3\envs\pupil_tracking\python.exe scripts/audit_test_sessions.py
```

The audit writes `session_audit.json` and `session_audit.csv` inside the ignored
prediction root. The [audit report](../../treaty_docs/reports/test_session_audit_2026-10-26.md)
explains missing/ambiguous recording matches and the materialized-fold discrepancy.

## Original 85-frame pilot

`run_comparison.py` is our comparison runner for the local 2026-10-22 pilot. It
loads the supplied MEYE HDF5 architectures and weights; it does not reimplement
MEYE or change the installed pupil-analysis pipeline.

The [pilot report](../../treaty_docs/reports/meye_raw_mask_pilot_2026-10-22.md)
records methods, model provenance, findings, and limitations.

## Directory guide

Maintained source lives here. Downloads, local dependencies, and generated files
stay under the ignored `results/meye_pilot_2026-10-22/` directory:

| Path inside that directory | Contents |
| --- | --- |
| `upstream/` | Official MEYE `predict.py`, `utils.py`, README, and GPL license snapshots; not a full repository clone |
| `models/` | Downloaded pretrained models; the two HDF5 models were used for final inference |
| `deps/`, `tf_deps/` | Isolated local Python dependencies, including TensorFlow; not installed into the conda environment |
| `manifest.json` | Exact 85 input paths, IDs, and original image sizes |
| `summary.json`, `metrics.csv` | Model hashes, versions, timings, and raw-mask diagnostics |
| `probabilities/`, `masks/` | Native predictions and unfiltered thresholded masks |
| `comparisons/`, `contact_sheets/`, `index.html` | Visual comparisons and gallery |
| `target_comparison.png` | Detailed comparison for the user's example |
| `first_frame_channels.png`, `model_config.json` | Initial smoke-test diagnostics; superseded by the final TensorFlow comparison |

Original images remain in `images_test/`; they were neither copied nor extracted
again. The convenience sample contains 13 images from `images_test_hyunseok` and
eight each from the other nine input directories (six dated Purple folders and
`images_test_1`, `images_test_2`, `images_test_3`). Selection takes eight evenly
spaced indices in each sorted filename list, then adds the example and its two
neighbors on either side. This does not establish uniformly spaced video times.

## Run locally

From the repository root, using the existing local dependency folders:

```powershell
C:\Users\yzhao\miniconda3\envs\pupil_tracking\python.exe scripts/meye/run_comparison.py
```

This reruns inference and overwrites the dated pilot outputs. Input selection is
recomputed from the current `images_test/` contents; `manifest.json` records the
inputs actually used in the saved run. Preserve that manifest when interpreting
the existing results.

To rebuild detailed comparison figures from the saved manifest and predictions:

```powershell
C:\Users\yzhao\miniconda3\envs\pupil_tracking\python.exe scripts/meye/run_comparison.py --render-only
```

This helper depends on the existing local runtime and downloaded models. A fresh
clone alone cannot run it. Runtime setup details and the Windows TensorFlow
extraction workaround are recorded in the pilot report; no automatic installer
or production MEYE integration is provided.
