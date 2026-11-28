# MEYE pupil-only fine-tuning

Date: 2026-10-31. Status: training and full-image predictions complete; no default-model change.

## Purpose

The maintainer chose a practical adaptation trial: fine-tune MEYE and judge its
predictions against the model already in use. Our U-Net is not retrained. Its
larger local training exposure is an accepted disadvantage for MEYE, rather than
a reason to build a matched benchmark.

## Method

- Start from `meye-2025-03-12-Offline.h5`, the mouse-only 2025 checkpoint.
- Read `training_data_split.json` and `labeled_frames/` directly; do not change
  assignments or rely on the incomplete materialized folds.
- Train on 467 pairs from 19 sessions. Use the 144 pairs in five sessions assigned
  to development fold 0 for validation and checkpoint selection. Exclude four
  designated holdout pairs. No additional labeled data was created.
- Preserve MEYE's centered-square ROI, grayscale, native 256 x 256 input, bicubic
  image resizing, nearest-neighbor binary-mask resizing, and image division by 255.
  Every pair retains at least 99% of its annotated pupil in that crop.
- Optimize BCE on pupil channel 0 only. Freeze the classification layer and do not
  create targets for auxiliary outputs. Shared features change, so auxiliary
  eye/blink outputs are not validated for use after adaptation.
- Adam, initial learning rate 0.0001, batch size 8, seed 0, gradient-norm clipping
  at 1.0. Mild paired affine/horizontal-flip and image-only brightness/contrast
  augmentation. Plateau learning-rate reduction; maximum 40 epochs; early stopping
  after eight epochs without a mean validation IoU improvement above 0.0001.
- Select at fixed threshold 0.5. Keep the pretrained initial checkpoint as a
  candidate, and save the best epoch rather than automatically keeping the last.
- Keras 3.15.1 with PyTorch 2.10.0/CUDA on the local RTX 3070 Laptop GPU; TF32 off.

## Results

Training stopped after 28 epochs (about 11.5 minutes excluding initial setup),
selecting epoch 20. Mean per-image validation IoU rose from **0.320809 to 0.644852**;
mean Dice rose from **0.398987 to 0.739746**. Four sessions improve, but HQL095
degrades substantially. This is a useful adaptation candidate with a clear regression,
not a uniformly better model.

| Validation session | Images | Before IoU | Selected checkpoint IoU |
| --- | ---: | ---: | ---: |
| Green training, May 30 | 62 | 0.217 | 0.758 |
| Purple trial 5, Aug 12 15:46 | 30 | 0.155 | 0.678 |
| HQL086 sleep, Sep 9 | 11 | 0.559 | 0.895 |
| HQL086 sleep, Sep 12 | 3 | 0.296 | 0.768 |
| HQL095 sleep, Mar 24 | 38 | 0.555 | 0.352 |

These validation numbers describe adaptation of MEYE on this split. They do not
establish an independent test score or a quantitative advantage over our shipped
U-Net; that model was intentionally not retrained or rescored for this trial.

Verified finite/nonzero training gradients, changed pupil weights, unchanged frozen
classification weights, all 134 weight tensors through a checkpoint round trip,
and reproduction of selected validation IoU after reloading. The existing U-Net
checkpoint and split-manifest hashes remain unchanged.

## Practical visual review

All 12,943 original test PNGs have a new overlay and native binary mask in the
separate adapted-model directory. A fixed 12-frame gallery reuses saved pilot
U-Net predictions and original MEYE maps; our model was not retrained or rerun.

- Review **081**: adaptation corrects the original MEYE model's severe
  underestimation of a visibly dilated pupil.
- Review **000**, the user's original failure: adaptation retains the central
  pupil but reintroduces a large detached foreground region that the pretrained
  MEYE model had avoided.
- Other narrow-eye/reflection examples remain mixed, with missed or fragmented
  regions. These are qualitative observations on unlabeled test frames.

The adaptation is useful evidence, but does not establish a practical win over
our existing model. Keep the current default and review these failures before
considering replacement. No cleanup was used to hide the raw-mask regressions.

## Local artifacts and reproduction

- Maintained runner: [`scripts/meye/finetune.py`](../../scripts/meye/finetune.py).
- [Instructions](../../scripts/meye/README.md), including full-image prediction.
- Ignored training run: `checkpoints_exp/meye_mouse_2025_finetune_2026-10-31/`.
  `split.json` records roles, exact paths, image/mask hashes, and ROI coverage;
  `history.csv`, `run.json`, and validation JSON files retain the learning record.
- `best.pt` is a local weights checkpoint tied to the original architecture's path
  and SHA-256. The original HDF5 file must remain available.
  [`checkpoint_io.py`](../../scripts/meye/checkpoint_io.py) validates that hash and
  restores every weight tensor. Full `.keras` serialization stalled locally and
  was replaced with this tested tensor-weight format; no runtime was installed.
- Prediction destination: `images_test_prediction/meye_mouse_2025_finetuned_2026-10-31/`.
  Original pretrained predictions and historical U-Net overlays remain separate.
- `review/index.html`, `review/contact_sheet.png`, and twelve detailed figures
  provide the fixed visual review. `training_summary.png` in the training-run
  directory shows the learning curve and session-level before/after metrics.
- Output verification checked exact source-filename coverage, 12,943 overlays and
  12,943 raw masks, image formats and source hashes on 95 samples, and byte-identical
  serial/threaded exports on 16 samples. Four workers write independent images;
  model inference and thresholds are unchanged. The completed output checkpoint
  hash matches the training record.

No package integration, default-model replacement, or U-Net training is part of
this experiment.
