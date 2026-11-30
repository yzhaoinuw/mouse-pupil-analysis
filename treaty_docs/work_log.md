# Work Log

Prepend new session notes to the top of this file. The live log holds at most the 5 most recent unique calendar dates; older groups rotate into `work_log_archive/`.

## 2026-11-30

### Verify and deliver the decoder and selector experiments (Codex, GPT-6, effort and token budget not exposed)

- The maintainer requested committing and pushing `experiment/eye-label`.
  The branch includes the opt-in split decoder and the findings below. The
  selector candidates remain offline experiments. Checkpoints, per-frame
  scores, and build artifacts remain in the ignored experiment directories.
- Verification:
  - Ran `ruff check .`, `black --check .`, and `pytest -q
    --basetemp=checkpoints_exp/split_decoder_delivery_2026-11-30_tests`
    in the `pupil_tracking` environment. All passed.
  - Built the wheel and sdist with `python -m build --no-isolation --wheel
    --sdist`. Namespace verification passed for both archives. The packaged
    checkpoint, calibration metadata, and training log matched source bytes.

## 2026-11-29

### Compare pupil blob selectors on saved checkpoints (Codex, GPT-6, effort and token budget not exposed)

- Compared the current 20% overlap rule with radius scaling, lower overlap
  cutoffs, and a fallback that keeps the highest-mean-score raw component
  when the circle rejects every component. The raw mask was a reference.
  Used both decoder layouts on 611 seed-0 frames. For each selector family,
  picked settings on the other three folds using equal-session visible IoU
  with no increase in empty-frame false pupils, then scored the held fold.
- All folds and both decoder layouts chose a mean score of 0.65 within the
  fallback family at both a fixed 0.5 pupil threshold and the saved thresholds.
  At saved thresholds, the shared model improved from 0.6532 to 0.6718
  equal-session visible IoU and from 42 to 28 misses among 569 visible frames.
  Visible-mask equivalent-diameter MAE fell from 8.14 to 7.66 model pixels.
  The split improved from 0.6490 to 0.6608 and from 48 to 28 misses. Each
  retained the baseline's one false pupil among 42 empty targets.
- The fixed fallback also improved the seed-1 shared model from 0.5998 to
  0.6500 and from 32 to 10 misses, and the split from 0.5958 to 0.6420 and
  from 27 to seven misses among 285 visible frames. False positives stayed
  at one for the shared model and two for the split among 19 empty labels.
  Seed 1 reuses the fold 0 and 1 recordings and checks training variability.
- Radius scaling also helped. A fixed 1.25× radius reduced seed-0 shared
  misses from 42 to 33. The 2.25× setting reduced split misses in
  `HQL073_250515` from 17 to two, but increased split false pupils at the
  common threshold across all four folds. The fallback is the candidate for
  independent recording validation. All changes are local to the experiment.
- Verification:
  - Ran `compare_selectors.py` and `check_seed1.py` in the `pupil_tracking`
    environment from `checkpoints_exp/pupil_selector_2026-11-29/`. The scripts
    verified checkpoint hashes, label areas, frame identities, and agreement
    with prior current-selector metrics. The initial per-frame check against
    CPU raw IoUs was too tight for CUDA rounding near the threshold. Aggregate
    raw differences averaged below 0.00009 IoU, and the CUDA rule reproduced
    the prior miss and false-positive counts.
  - A separate CSV audit confirmed complete policy rows. The fallback left
    frames with retained components and frames with empty raw masks unchanged.
    Black and Ruff passed for both run-local scripts.

### Diagnose circle-selection misses before scheduling more training (Codex, GPT-6, effort and token budget not exposed)

- On the 18 visible-pupil frames from `HQL073_250515`, the split model had
  17 zero-overlap misses after circle selection. With the same raw mask and
  selector, substituting the label-derived radius alone reduced this to three.
  Substituting the label-derived center alone reduced it to nine. The full
  label-derived circle reduced misses to one, matching the raw mask. Median
  predicted radius was 8.28 model pixels versus 18.86 for the labeled circles.
- Across the 569 visible-pupil frames, label-derived circles improved the
  split's equal-session IoU from 0.6490 with predicted circles to 0.6800.
  They still produced 25 misses against 16 for raw masks at the same calibrated
  thresholds. This motivates checking radius calibration and a confidence-based
  fallback independently on saved models. Label-derived circles are a
  diagnostic on visible targets and supply no false-positive estimate for
  empty frames.
- Verification:
  - Used two in-memory `python.exe -` checks in the `pupil_tracking`
    environment. The four-fold check verified frame IDs, target and prediction
    areas, and raw IoUs against existing CSVs before applying
    `select_circle_components` to saved masks and `circle_targets`. The
    recording-specific check reloaded both fold-2 checkpoints on CPU and
    substituted x/y and radius independently while holding the masks fixed.

### Complete the late-split folds and test seed sensitivity (Codex, GPT-6, effort and token budget not exposed)

- The maintainer approved finishing seed 0 on folds 2 and 3 and checking a
  second seed. The repeat uses matched shared and split decoders on folds 1
  and 0 to revisit the initial large pupil gain and wide-aperture regression.
- Across all four seed-0 folds at pupil threshold 0.5, visible-pupil IoU rose
  from 0.5728 to 0.6093 by frame and from 0.6603 to 0.6639 by session. Tiny-pupil
  IoU improved in every fold and rose from 0.4282 to 0.5293 overall. Misses fell
  from 21 to 9 among 569 visible pupils and false pupils from 7 to 6 among 42
  empty pupil targets. Open-eye IoU fell from 0.8583 to 0.8440.
- With default circle selection at each model's calibrated threshold,
  tiny-pupil IoU rose from 0.4395 to 0.5196. Equal-session visible-pupil IoU
  moved from 0.6532 to 0.6490 and misses rose from 42 to 48. Fold 2 drove the
  increase, with 5 shared-model misses versus 19 split-model misses after
  selection. Only one of the 19 split misses was present in its raw mask.
  Sixteen of the 18 new split misses were from `HQL073_250515`.
- On the 22 closures, the split produced eye foreground in 10 frames versus
  22 for the shared model. Errors varied by recording and the worst predicted
  foreground area increased from 245 to 911 model pixels squared. The split
  cleared all 12 `HQL097_sleep260321_010` closures and produced 283–911 pixels
  of foreground for all nine `HQL103_sleep260521_010` closures.
- On the 304 paired seed-1 frames, raw tiny-pupil IoU rose from 0.4753 to
  0.5546 at threshold 0.5. After circle selection, the calibrated tiny-pupil
  IoU rose from 0.4152 to 0.5779, while equal-session visible-pupil IoU moved
  from 0.5998 to 0.5958. Fold 1 improved after selection (0.5400 to 0.5705)
  and fold 0 regressed (0.6476 to 0.6160). Open-eye IoU fell from 0.8695 to
  0.8481. Fold 0 again had the larger eye regression (0.8995 to 0.8512).
- The tiny-pupil gain repeated, but equal-session pupil accuracy after circle
  selection and open-eye accuracy favor keeping the shared decoder for the
  current workflow. Retain the split weights for controlled comparisons and
  inspect the selector failures before choosing a refit recipe.
- Verification:
  - Ran `run_cross_validation.py --eye-segmentation --geometry-loss
    --split-eye-decoder` with `--cv_folds 2`, then `--cv_folds 3`. Used the
    run-local `compare.py --fold 0 --fold 1 --fold 2 --fold 3` to verify matching
    data and settings and rescore all four selected models.
  - Used the same fold arguments with `compare_selection.py` on CUDA after
    CPU-only scoring exited with a Windows access violation. Both full scoring
    passes completed with `comparison_0_1_2_3.json` and
    `circle_selection_0_1_2_3.json` in the pilot run directory.
  - `run_seed1.py` trained both decoder layouts on folds 1 and 0 from scratch
    with seed 1 and the original CUDA recipe. Config checks confirmed only
    the seed, decoder flag, and output path differed from the seed-0 recipe.
    `compare_seed1.py` confirmed all four completed checkpoint hashes and
    matched frame identities and targets. It wrote `seed1_paired.json` with
    raw and selected metrics. Ruff and Black checks passed for all four
    run-local scripts.

### Screen separate pupil and eye refinement blocks (Codex, GPT-6, effort and token budget not exposed)

- The maintainer approved comparing the late decoder split with the saved
  joint model. The `--split-eye-decoder` variant shares the encoder, `37 × 37`
  spatial attention, circle head input, and both upsampling stages. Each mask
  has its own final `148 × 148` refinement block. Both blocks start with the
  same weights, and the model keeps the original seed stream and `[pupil, eye]`
  channel order. The split adds 27,840 trainable parameters.
- Across 304 held-out frames in folds 1 and 0, raw equal-session visible-pupil
  IoU at threshold 0.5 rose from 0.6558 to 0.6717. Fold 1 improved from 0.5270
  to 0.5745 and fold 0 moved from 0.7589 to 0.7495. Tiny-pupil IoU improved
  in both folds, from 0.4444 to 0.6193 across 64 frames. Zero-overlap misses
  fell from 5/285 to 0/285 and false pupils from 7/19 to 6/19.
- With default circle selection and calibrated pupil thresholds, equal-session
  visible-pupil IoU rose from 0.6387 to 0.6636, misses fell from 23/285 to
  16/285, and both variants had one false pupil in 19 empty frames. Circle
  center error rose from 6.70 to 7.54 model pixels before selection. At a
  common 0.5 threshold, circle selection exposed a fold 0 frame-IoU regression
  (0.7755 to 0.7086) that was smaller at each recipe's calibrated threshold.
- Open-eye IoU moved from 0.8740 to 0.8576. The fold 0 drop was largest
  in its largest-aperture quartile (0.9132 to 0.8667), where mean predicted
  area bias changed from −432 to −1,004 model pixels squared. Within-session
  aperture rank correlation was similar. There was only one closed eye in
  both folds, and both models predicted some eye foreground there.
- Keep the split as a candidate. The common-threshold tiny-pupil miss count
  reached zero on fold 1, so the screened failure mode did not motivate an
  attention-off run on that fold. Check folds 2 and 3 and a second seed before
  considering a refit, with eye aperture area and default pupil selection
  included in that decision.
- Verification:
  - Ran `run_cross_validation.py --eye-segmentation --geometry-loss
    --split-eye-decoder` with `--cv_folds 1`, then `--cv_folds 0`, in the
    `pupil_tracking` environment. The separate run folders are under
    `checkpoints_exp/pupil_eye_split_decoder_2026-11-29/`.
  - The run-local `compare.py` verified matching data hashes, fold assignments,
    settings, and shared checkpoint hashes. `compare_selection.py` rescored
    the same held-out frames with the inference circle selector. The run
    directory has `comparison.json`, `circle_selection.json`, per-frame scores,
    and the selected weights. A separate CSV check compared pupil area ratios
    across fold 0 sessions and measured eye area error and rank correlation.
  - Ruff, Black, and the full Pytest suite passed. A CPU probe matched shared
    weights, initial predictions, and RNG state and confirmed that eye-only
    loss updates its own refinement block and the shared upsampling features.
  - Built the local wheel and sdist with `python -m build --no-isolation
    --wheel --sdist`. Namespace verification passed and all three existing
    checkpoint assets matched the source bytes in both archives.

## 2026-11-28

### Diagnose the joint model’s visible-pupil regression (Codex, GPT-6, effort and token budget not exposed)

- Compared saved fold predictions on the 611 current CV frames. At the same
  0.5 pupil threshold, visible-pupil IoU fell from 0.6049 to 0.5728 and the
  number of labeled pupils with zero overlap increased from 10 to 21. False
  pupil masks on empty targets fell from 19 to 7. The baseline was trained on
  the earlier pupil targets and both runs used seed 0.
- Intersecting the calibrated joint pupil masks with the predicted eye masks
  at 0.5 left all 611 masks identical. Intersecting with labeled eye masks
  moved visible-pupil IoU from 0.5694 to 0.5708, with 21 zero-overlap misses
  in either case. The result supports prioritizing pupil feature refinement
  over adding an eye clip. A late decoder split is proposed to test whether
  separate full-resolution features can retain the advantages of both tasks.
- Verification:
  - Used `pupil_tracking` environment `python.exe -` to pair the baseline and
    joint frame CSVs and thresholded mask NPZs against the grouped fold
    manifest. Loaded targets with the training dataset and verified frame
    keys, mask areas, and the saved calibrated pupil IoUs before scoring both
    intersections. A second CSV pass checked 0.5 and calibrated scores by fold.

### Verify the experimental eye branch before its first push (Codex, GPT-6, effort and token budget not exposed)

- The maintainer requested committing and pushing `experiment/eye-label`.
  The branch delivers joint training and inference, editable annotation
  intake and mask regeneration, and the linked model-comparison records.
  The refit weights, review overlays, and batch-local lavender renderer
  live in ignored experiment directories.
- Verification:
  - Ruff and Black passed. The full Windows Pytest run passed with
    `--basetemp=checkpoints_exp/eye_label_push_2026-11-28_tests`. The earlier
    run with a missing parent for its temporary directory failed at fixture
    setup. The successful run used a temp directory directly under
    `checkpoints_exp/`.
  - Built the wheel and sdist with `python -m build --no-isolation --wheel --sdist`.
    Verified the shipped checkpoint, calibration, and training log byte for
    byte in both distributions. The namespace verifier passed for both.

### Refresh the review batch with confidence tint and rejection marks (Codex, GPT-6, effort and token budget not exposed)

- The maintainer chose the single-overlay preview. Replaced the overlays in
  `images_test_prediction/pupil_eye_2026-11-26/` for all 12,943 frames. The
  lavender tint scales from 5% at the 0.525 pupil threshold to 18% at a score
  of 1.0. It preserves Rec. 709 luma up to RGB rounding. Blobs rejected by
  the 20% circle-overlap rule get a thin dashed white outline.
- Rejection marks appear in 341 frames. The CSVs still measure the raw
  thresholded pupil masks, consistent with the earlier review batches.
- Verification:
  - The run-local `rerun_confidence_overlay.py` verified all ten folders,
    readable overlays and binary eye masks, and exact correspondence with CSV
    rows. All eye masks and measurement CSVs matched the previous full batch.
  - The refreshed sample matched its preview tile pixel for pixel. Inspected
    an overlay with multiple rejected blobs. Checked all 256 grayscale
    levels at five confidence values and measured a maximum luma rounding
    difference of 0.363 on the 8-bit scale.

## 2026-11-27

### Refresh the full review batch with thinner outlines (Codex, GPT-6, effort and token budget not exposed)

- The maintainer approved the second preview and requested replacing the
  review overlays in place. Reran all 12,943 frames with the same checkpoint
  and thresholds. The 444 × 444 overlays use one-pixel coral pupil and cyan
  eye contours at about 72% and 37% opacity, respectively. The dashed gold
  geometry style matches the previews.
- Verification:
  - `images_test_prediction/pupil_eye_2026-11-26/rerun_thin_outlines.py`
    completed all ten folders in the original results directory. Verified
    every overlay and eye mask and matched all input and CSV row names.
    All binary eye masks and measurement CSVs matched the previous full batch.
  - Reproduced all three demo and batch overlays with the same renderer.
    The large-pupil example differed by one thresholded eye pixel between
    three-frame preview and 32-frame inference batches. The pupil masks
    matched on all three examples.

### Preview outline-only review overlays (Codex, GPT-6, effort and token budget not exposed)

- The review batch uses a coral pupil contour with no fill, a soft cyan eye
  contour, and a dashed gold geometry circle. The masks use the original
  148 × 148 model grid. The overlays are drawn at 444 × 444 for thinner lines.
- The maintainer asked to see demo frames before the whole rerun. Paused the
  batch after three verified folders (4,857 of 12,943 frames). Use
  `images_test_prediction/pupil_eye_outline_2026-11-27/demo_frames/demo_frames.png`
  for the preview. The original batch is still available for comparison.
- Verification:
  - The run-local `run_review.py` verified all completed overlays and found
    identical binary eye masks and measurement CSVs for those three folders.
    Rendered and inspected a three-frame sheet with the same checkpoint,
    thresholds, and renderer. The paused ledger lists the verified folders.
