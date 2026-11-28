# Work Log

Prepend new session notes to the top of this file. The live log holds at most the 5 most recent unique calendar dates; older groups rotate into `work_log_archive/`.

## 2026-11-28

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
