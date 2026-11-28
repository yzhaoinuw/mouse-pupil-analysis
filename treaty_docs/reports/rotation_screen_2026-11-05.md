# Stronger rotation on fold 2

Status as of 2026-11-05. Training and both validation comparisons are complete.

This is the third matched screen after BCE plus soft Dice and BCE plus mottled
edge bands. It compares the saved plain BCE reference with fresh BCE training
using rotations drawn uniformly from −45° to +45° on 50% of training visits.
The reference couples a −15° to +15° rotation with a small scale jitter on 20%
of visits. The candidate draws rotation separately so the reference's scale
decisions and values stay matched. This changes both rotation frequency and
range, and separates the original rotation and scale decisions.

## Method

- Use the same fold 2, seed 0, initial weights, 477 training pairs, 134 validation
  pairs from six sessions, and four excluded trial-5 outer-holdout pairs as the
  [saved BCE baseline](loss_screen_2026-11-03.md). Keep batch size 8, Adam at
  0.001, the validation-loss learning-rate schedule, the 200-epoch cap, and
  20-epoch patience. Select checkpoints by image-mean IoU at threshold 0.5.
- Draw angles on demand after the existing pad, crop, and flip draws. A separate
  seeded random stream leaves the original image order and other random draws
  intact. Apply each affine once to both image and mask with bilinear and nearest
  interpolation respectively. Keep the 148-square model grid. The candidate
  uses BCE and the standard photometric augmentations.
- Compare raw masks on the original held-out images at 0.5 and at each calibrated
  threshold. Report image-mean and equal-session mean IoU, individual sessions,
  Purple trial 3, and false foreground on empty targets. A separate paired stress
  check rotates the validation inputs and labels at ±30° and ±45° to measure
  sensitivity to a known change in orientation.

A seeded replay of all 477 training pairs reproduced the original pipeline's
image and mask tensors with the rotation override disabled. Enabling it selected
235 draws and produced zero newly empty masks among the 449 positive reference
targets in that replay. The final random state of the original Python and Torch
streams was the same.

## Reproduction and artifacts

```powershell
C:\Users\yzhao\miniconda3\envs\pupil_tracking\python.exe -u scripts/run_augmentation_experiment.py --variant rotation
```

The [runner](../../scripts/run_augmentation_experiment.py) compares against the
saved baseline and writes under ignored
`checkpoints_exp/rotation_screen_2026-11-05_fold2/`. The candidate's checkpoint,
training log, and rotation counts go under `bce_rotation/`. The comparison
includes per-image results, raw masks, and `review/index.html` for side-by-side
inspection.

This screen uses one seed and one development fold. The original validation
frames also drive checkpoint selection, and their rotated copies share those
underlying images.

## Results

The candidate selected epoch 19 and stopped after 39 epochs. The saved BCE
reference selected epoch 69 and stopped after 89 under the same rule. Candidate
training and original-frame evaluation took about 4.1 minutes. The candidate
applied rotation on 9,248 of 18,603 draws (49.71%), with a maximum absolute angle
of 44.99°.

| Measure at threshold 0.5 | BCE | BCE with stronger rotation |
| --- | ---: | ---: |
| Image-mean IoU, 134 frames | 0.600 | 0.501 |
| Equal-session mean IoU, six sessions | 0.628 | 0.430 |
| Image-mean Dice | 0.708 | 0.624 |
| Empty labels with false foreground | 2 / 14 | 0 / 14 |
| False foreground pixels on empty labels | 191 | 0 |

| Validation session | Frames | BCE IoU | BCE with stronger rotation IoU |
| --- | ---: | ---: | ---: |
| Purple trial 3 | 29 | 0.800 | 0.524 |
| HQL073 | 18 | 0.296 | 0.421 |
| HQL080 whisker | 13 | 0.677 | 0.396 |
| HQL086 whisker | 12 | 0.686 | 0.190 |
| HQL088 sleep | 1 | 0.754 | 0.451 |
| HQL097 sleep | 61 | 0.558 | 0.599 |

The candidate calibrated at 0.50, the floor of the search grid. BCE calibrated
at 0.55 with image-mean IoU 0.602 and equal-session mean 0.622. The stronger
rotation checkpoint under-segments HQL086 heavily, with a mean predicted/target
area ratio of 0.190 versus 0.705 for BCE. On `frame_23630.png` it retains only
the center of the pupil (IoU 0.131 versus 0.629, `review/062.png`). Purple
`frame_00007.png` drops from 0.892 to 0.770 (`review/001.png`).

| Paired stress input | BCE image-mean IoU | BCE with stronger rotation image-mean IoU |
| --- | ---: | ---: |
| Original frames | 0.600 | 0.501 |
| −30° | 0.350 | 0.292 |
| +30° | 0.376 | 0.207 |
| −45° | 0.256 | 0.237 |
| +45° | 0.244 | 0.156 |
| Mean over four rotated copies per frame | 0.306 | 0.223 |

All 134 frames are represented at each angle. Rotating the labels leaves all
positive targets with visible pixels. The absolute IoU remains lower for the
candidate at every angle in this check. The early validation peak and shorter
run reflect the common stopping rule. The experiment bundles stronger rotation
frequency and range, so those settings would need separate runs to isolate.

| Fold 2 screen at threshold 0.5 | Image-mean IoU | Equal-session mean IoU | Purple IoU |
| --- | ---: | ---: | ---: |
| BCE reference | 0.600 | 0.628 | 0.800 |
| BCE plus soft Dice | 0.621 | 0.574 | 0.801 |
| BCE plus mottled edge bands | 0.569 | 0.606 | 0.767 |
| BCE plus stronger rotation | 0.501 | 0.430 | 0.524 |

Keep plain BCE as the reference. The three candidates fall short of its
equal-session mean on this fold and seed.

## Verification

Repository-wide Ruff, Black, `git diff --check`, and the full pytest suite passed.
An initial run of the existing LabelMe import test hit a Windows temporary-folder
rename error. The full suite passed on retry with `--basetemp .pytest_tmp_rotation_retry`.
The baseline evaluation reproduced its saved results. The artifact audit checked
615 input pairs, checkpoint and source hashes, 268 raw masks, and 134 gallery
references. Inspected the original Purple example and an HQL086 regression.
`verification.json` and `rotated_validation.json` record the audit and stress scores.
