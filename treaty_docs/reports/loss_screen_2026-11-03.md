# BCE versus BCE plus soft Dice: first local-model screen

Date: 2026-11-03. Status: both runs and validation galleries complete; retain BCE
for the next augmentation experiment. No model promotion.

## Question and method

Does adding an overlap loss improve raw visible-pupil segmentation, especially
the dark-aperture error in `260807_3582_Purple_trial3`, without degrading other
recordings or increasing false foreground on closed-eye images?

- Train two fresh attention U-Nets: current BCE versus BCE plus soft Dice.
  Keep the 148-square resize/pad convention and all existing augmentation.
- Read the current manifest and original labeled pool directly. Fold 2 holds
  134 validation pairs in six sessions; 477 pairs in the other development folds
  train. Four outer-holdout pairs stay excluded. Materialized folds are not used.
- Preserve seed 0, batch size 8, Adam at 0.001, plateau scheduler (factor 0.5,
  patience 8), 200-epoch maximum, and stopping patience 20. Select checkpoints
  using image-mean validation IoU at fixed threshold 0.5 with minimum improvement
  0.0001; calibrate the selected checkpoint over the existing 0.50–0.90 grid.
  Both schedulers monitor their own objective's validation loss, following the
  current recipe. Learning-rate histories may therefore differ between losses.
- Candidate objective: pixel-mean BCE on every image plus mean per-image soft
  Dice loss on nonempty targets, with term weights 1 and smoothing 0.000001.
  Empty targets contribute BCE only. There are 28 empty training targets and
  14 empty validation targets. No class weighting or new augmentation is added.
- Use the `pupil_tracking` environment, PyTorch 2.10.0+cu128, and RTX 3070 Laptop
  GPU. Enable deterministic algorithms, disable cuDNN benchmarking and TF32,
  and use four CPU threads for both runs. The experiment records a seeded
  initial-state fingerprint and hashes the source files and every input pair.
- Validate source image/mask dimensions; use the existing loader's grayscale
  `>0` mask semantics. Palette masks with foreground gray 38 are legitimate.
  No training/validation session or exact source-image SHA-256 overlaps exist.

The primary comparison is raw-mask IoU at common threshold 0.5. Also report each
checkpoint's calibrated threshold, per-session and per-image scores, foreground
area ratios, and false foreground on empty targets. No morphology, component
filtering, or ellipse reconstruction is applied.

## Reproduction and artifacts

```powershell
C:\Users\yzhao\miniconda3\envs\pupil_tracking\python.exe -u scripts/run_loss_experiment.py
```

The [runner](../../scripts/run_loss_experiment.py) refuses to overwrite an existing
output directory. Use `--output-dir` for a new run, and `--fold`/`--seed` for a
separate confirmation. Run the comparison script with `--help` to inspect its defaults.

Ignored output: `checkpoints_exp/loss_screen_2026-11-03_fold2/`, containing
`experiment.json`, `split.json`, and separate `bce/` and `bce_dice/` runs with
`best.pth`, `best.json`, `train.log`, `evaluation.json`, `per_image.csv`, and raw
validation masks. `summary.json` records the comparison; `review/index.html`
shows every validation image beside its ground truth and both predictions.
The contact sheet selects the two worst BCE images per session, every negative,
and the maintainer's `frame_00007.png`; its selection is recorded explicitly.

## Results

Both runs finished in approximately 43.7 minutes combined, excluding initial
setup and final gallery rendering. BCE stopped at epoch 89 and selected epoch 69;
BCE plus Dice stopped at epoch 92 and selected epoch 72.

At the common threshold 0.5:

| Metric | BCE | BCE + Dice | Change |
| --- | ---: | ---: | ---: |
| Image-mean IoU, 134 frames | 0.599651 | 0.620657 | +0.021007 |
| Equal-session mean IoU, six sessions | 0.628454 | 0.574289 | -0.054164 |
| Image-mean Dice | 0.707739 | 0.727409 | +0.019670 |
| IoU on 120 nonempty targets | 0.569610 | 0.593068 | +0.023457 |
| Empty targets with any false foreground | 2 / 14 | 2 / 14 | unchanged |
| False foreground pixels on empty targets | 191 | 81 | -110 |

| Validation session | Frames | BCE IoU | BCE + Dice IoU | Change |
| --- | ---: | ---: | ---: | ---: |
| `260807_3582_Purple_trial3` | 29 | 0.799747 | 0.801193 | +0.001446 |
| `HQL073_250515` | 18 | 0.295637 | 0.335637 | +0.040000 |
| `HQL080_whiskerb_250722` | 13 | 0.677446 | 0.651277 | -0.026169 |
| `HQL086_whiskerb250923` | 12 | 0.685909 | 0.316361 | -0.369549 |
| `HQL088_sleep250929` | 1 | 0.753827 | 0.669804 | -0.084022 |
| `HQL097_sleep260321_010` | 61 | 0.558157 | 0.671464 | +0.113308 |

The gain in the largest session, HQL097, dominates the image-weighted result.
The equal-session mean declines, and the 12-frame HQL086 session regresses
substantially. This is not a consistent cross-recording improvement. On HQL086,
the mean predicted/target foreground area ratio falls from 0.705 to 0.322;
the inspected `frame_23630.png` is severely under-segmented by Dice (IoU
0.629 to 0.117). The one-frame HQL088 result has especially limited coverage.

Calibration gives the same broad conclusion. BCE selects threshold 0.55 and
image-mean IoU 0.601575; Dice selects 0.60 and 0.622153. Equal-session means are
0.621750 and 0.570810 respectively. Calibration does not repair the HQL086
regression (0.667504 to 0.302465).

The fresh baseline already segments the target Purple session well: mean IoU
0.799747 across 29 images, including 0.891892 on `frame_00007.png` (3 false-positive
and 9 missed pixels against 108 target pixels at the 148-square model grid).
Dice gives 0.899083 on that frame, with 1 false-positive and 10 missed pixels;
both raw masks locate the small pupil rather than the surrounding dark aperture.
This screen does not establish that changing BCE is necessary to correct that
example. It also does not identify why older model predictions failed.

Decision: retain BCE for the next isolated edge-obstruction experiment, followed
by the planned stronger-rotation experiment. Keep this Dice checkpoint as an
experimental artifact, rather than adopting the 1:1 recipe. If revisiting Dice,
check another fold and seed and investigate the HQL086 under-segmentation before
combining it with augmentation changes. The packaged model stays unchanged.

Inspected `review/001.png` (the target frame), `review/062.png` (HQL086 regression),
and `summary.png` (per-session bars and learning curves). The optional
`summary.png` is rendered by the saved local `plot_summary.py` beside the results;
the maintained runner produces the raw-mask gallery independently.

## Interpretation limits

This is one development fold and one seed, with validation reused for learning-rate
adjustment, early stopping, checkpoint selection, and threshold calibration. These
scores screen a recipe; they are not independent test performance. Review the
Purple session and clean sessions separately; confirm promising changes on another
fold and seed before changing the default. The existing packaged model, original
labeled pool, and split assignments remain untouched.

## Verification

- Repository-wide `python -m ruff check .` and `python -m black --check .` passed.
- Full `python -m pytest -q --basetemp .pytest_tmp_loss_full --tb=short` passed;
  the 19 focused loss, recipe-handoff, and preflight tests also passed using
  `--basetemp .pytest_tmp_loss_preflight`. The repo-local temp directories avoid
  a sandbox failure creating pytest's default numbered temp directory.
- The two-run training command exited successfully. Post-run
  `verify_results.py` records its audit in `verification.json`: all 615 original
  pairs, the manifest, six relevant source files, and three packaged checkpoint
  files retain their recorded hashes. The two saved configurations differ only
  in loss and output directory.
- Audited all 268 saved raw validation masks for dimensions/binary values and
  independently recomputed their IoU against resized source targets; CSV and
  summary values match. Reloaded checkpoint scores reproduce selected calibrated
  metadata. All 134 review panels and their HTML references exist.
- Inspected the target and regression overlays and the summary chart. Local
  documentation links and `git diff --check` passed. No commit, push, PR, or
  production checkpoint replacement was performed.
