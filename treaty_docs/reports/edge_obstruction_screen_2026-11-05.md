# Mottled edge obstructions on fold 2

Status as of 2026-11-05. Training and validation are complete. Keep BCE as the
reference for the separate rotation experiment.

The experiment tests whether adding mottled edge bands during training helps the
attention U-Net segment pupils in recordings like Purple trial 3. The maintainer
approved the appearance of the 50-frame preview and authorized training.

## Method

- Compare the saved fresh BCE baseline with a fresh BCE model that gets one new
  augmentation. Match fold 2, seed 0, initialization, batch size 8, Adam at 0.001,
  validation-loss learning-rate schedule, 200-epoch cap, and 20-epoch stopping
  patience. Select epochs by image-mean validation IoU at threshold 0.5.
- Train from 477 pairs and validate on 134 pairs across six sessions. Leave the
  four trial-5 outer-holdout pairs outside both partitions. Verify all 615 source
  pairs against the baseline manifest. Verify the baseline checkpoint, the
  original source files before the experiment edits, and the initial weights.
- After the existing paired augmentation, use a fresh seeded draw on each
  training fetch to attempt an obstruction with probability 0.30. An independent
  NumPy random stream preserves the baseline's image order and existing transform
  draws. Pick one of four edges uniformly and sample a curved, feathered band,
  spatially varying opacity, and mixed grayscale texture. The three preview
  textures vary in the size and intensity of their bright and dark spots.
- Reject any placement whose nonzero feathered footprint touches the transformed
  pupil label. Retry with shallower shapes near large pupils and use the original
  training input if none of 34 proposals on the sampled edge is usable. Preserve
  black padding and require at least 220 pixels to change by 12 grayscale levels
  for a placement to count. Record actual attempts and applications by edge.
- Score raw masks at threshold 0.5 and at each checkpoint's calibrated threshold.
  Use equal-session mean IoU as the main cross-recording metric. Compare Purple
  trial 3, each other session, and false foreground on the 14 empty targets.
  Before reviewing candidate predictions, inspect the source images and identify
  all 29 Purple frames with their upper band, the four HQL086 frames with a
  conspicuous vertical streak, and the other eight HQL086 frames. The streak is a
  separate stress case because it can cross the pupil itself.

## Reproduction and artifacts

```powershell
C:\Users\yzhao\miniconda3\envs\pupil_tracking\python.exe -u scripts/run_edge_obstruction_experiment.py
```

The [experiment runner](../../scripts/run_edge_obstruction_experiment.py) uses the
saved [BCE baseline](loss_screen_2026-11-03.md) and records results under ignored
`checkpoints_exp/edge_obstruction_screen_2026-11-05_fold2/`. The candidate's
weights, configuration, and augmentation counts go under `bce_edge/`.
`review_groups.json` records the input-based groups and `review/index.html` shows
the raw validation masks side by side with the source label.

This is a single-seed development screen. Purple trial 3 informed the visual
design of the augmentation. Its image pixels and labels are held out of model
training, and its validation scores also participate in checkpoint selection.

## Results

The candidate stopped at epoch 89 and selected epoch 69, matching the baseline.
Training and evaluation took about 19 minutes. The loader attempted a band on
12,670 of 42,453 training fetches (29.84%) and applied 12,508 (29.46%). All four
edges were represented, with 3,095 top, 3,175 right, 3,093 bottom, and 3,145 left.

| Measure at threshold 0.5 | BCE | BCE with edge bands |
| --- | ---: | ---: |
| Image-mean IoU, 134 frames | 0.600 | 0.569 |
| Equal-session mean IoU, six sessions | 0.628 | 0.606 |
| Image-mean Dice | 0.708 | 0.679 |
| Empty labels with false foreground | 2 / 14 | 3 / 14 |
| False foreground pixels on empty labels | 191 | 272 |

| Validation session | Frames | BCE IoU | BCE with edge bands IoU |
| --- | ---: | ---: | ---: |
| Purple trial 3 | 29 | 0.800 | 0.767 |
| HQL073 | 18 | 0.296 | 0.261 |
| HQL080 whisker | 13 | 0.677 | 0.633 |
| HQL086 whisker | 12 | 0.686 | 0.689 |
| HQL088 sleep | 1 | 0.754 | 0.763 |
| HQL097 sleep | 61 | 0.558 | 0.525 |

Both checkpoints calibrated to threshold 0.55. At that threshold, image-mean
IoU is 0.602 versus 0.569 and equal-session mean is 0.622 versus 0.600. The
candidate scores lower on the targeted Purple recording and four of six
sessions at threshold 0.5. It misses the planned criteria for advancing the
recipe on this fold.

Purple `frame_00007.png` changes from 0.892 to 0.874 IoU. The candidate misses
part of the visible pupil in `frame_07448.png` (0.853 to 0.658, `review/017.png`).
It adds a small false pupil region in an empty HQL097 frame (`frame_45356.png`,
`review/123.png`). HQL086 overall is close, but the four frames with a vertical
streak fall from 0.751 to 0.629, while its other eight rise from 0.654 to 0.719.

## Verification

Repository-wide Ruff and Black checks, `git diff --check`, and full pytest with
`--basetemp .pytest_tmp_edge_experiment --tb=short` passed. A paired replay of 96
training frames confirmed identical transformed targets and the same Torch and
Python random states, with no changed pupil or padding pixels. The artifact audit
verified all 615 source pairs, saved hashes, both calibrated scores, IoU and
false foreground recomputed from 268 raw masks, and 134 gallery references.
See `verification.json` in the run directory for the preselected group scores
and largest per-frame changes.

## Follow-up diagnosis

At threshold 0.5 on Purple trial 3, the candidate misses 1,648 of 11,718 labeled
pupil pixels versus 809 for BCE. False foreground falls from 1,196 to 1,114.
The main change on this recording is loss of pupil coverage.

A paired inference check added one seeded band per eligible edge to each of
the 105 validation frames from the other five sessions. Across 417 placements,
averaging variants within each frame, BCE mean IoU changes from 0.544 to 0.530
and the edge-band model changes from 0.514 to 0.519. The candidate's predictions
also agree more closely with its own original predictions across all placements
(0.921 versus 0.901 mask IoU). This suggests some robustness to the procedural
bands, with lower absolute IoU and weaker performance on the real Purple band.

On the 477 original training images, BCE and the edge-band model score 0.828
and 0.819 mean IoU, respectively, at threshold 0.5. Similar fit on seen images
and poorer held-out scores give limited evidence for a capacity bottleneck.
A matched width comparison with plain BCE would isolate capacity. The inference
checks use the existing checkpoints and one set of seeded perturbations.
