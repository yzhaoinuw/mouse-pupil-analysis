# Next Steps

Use this file only for active follow-ups and decisions. Historical evidence belongs in
`work_log.md` and `reports/`.

## Currently Hot

- [Eye segmentation and decoder sharing](#eye-segmentation-and-decoder-sharing) —
  the late decoder split improved tiny pupils across seeds. The shared
  decoder leads on eye masks and slightly on pupil IoU after circle selection.
- [CPU soft-gating reliability](#cpu-soft-gating-reliability) — local workaround
  and strict numerical tests pass; verify on Linux CI with the next code push.
- [Targeted user failure cases](#targeted-user-failure-cases) — collect examples
  from v0.4.1 users before the next model improvement.
- [Circle-overlap blob selection](#circle-overlap-blob-selection) — review the
  accepted 20% rule on labeled predictions after integration into dev.
- [Treaty v0.9.1 feedback](#treaty-v091-feedback) — feedback posted; revisit the
  upstream fix when planning the next treaty update.
- [Pupil measurements during eyelid occlusion](#pupil-measurements-during-eyelid-occlusion) —
  defer axial measurements until the visible-pupil segmentation comparison.
- [Cross-recording generalization](#cross-recording-generalization) — diagnose the
  Purple-sleep failure and compare raw visible-pupil segmentation models.
- [Velocity quality control](#velocity-quality-control) — measure a mouse PLR constriction
  bound, then validate the quality thresholds on more recordings.
- [Frame recommendation](#frame-recommendation) — make its completed-CV-committee prerequisite
  clear wherever a fresh-clone user encounters it.

## Eye Segmentation and Decoder Sharing

Status: the root `labeled_frames/` is the single active pool, with 615 image/JSON
pairs across 25 sessions, 615 pupil masks (18 approved corrections), and 615 eye
masks (593 positive, 22 empty). The older versioned eye dataset was promoted here
on 2026-11-25 after the maintainer requested consolidation. Geometry remains at
the encoder bottleneck. Moving geometry into the decoder remains a separate
experiment.

- Editable masters are `labeled_frames/<session>/images/*.json`, beside their PNGs.
  Masks are derived into sibling `masks/` and `eye_masks/`. After edits run
  `training/regenerate_masks.py --dry-run`, then without the flag, then refresh
  split summaries with `training/prepare_splits.py` (no `--reassign`).
- Current root `training_data_split.json` preserves every session/fold/holdout
  assignment. `folds/` is a linked browsing view of all 615 current frames, not a
  second training source. The old physical 516-frame view is archived.
- Retired pools, train/validation image/mask folders, and completed annotation
  intake are under `data_archived/2026-11-25_before_consolidation/`. New intake
  goes to a fresh `frames_to_label/`. Sixteen uncertain pupil image/JSON pairs
  remain in active session `uncertain/` directories, outside training.
- Joint pupil/eye/geometry CV is complete in
  `checkpoints_exp/pupil_eye_geometry_cv_2026-11-25/`. Against the saved baseline
  rescored on current targets, equal-session pupil IoU was 0.668 versus 0.669.
  Visible-pupil frame IoU was 0.569 versus 0.607, with fewer false pupils on
  empty targets (4/42 versus 18/42). Open-eye IoU was 0.858, with eye foreground
  on all 22 closed-eye labels at threshold 0.5.
- The maintainer chose to use the existing comparison and refit on all 615
  frames. The full model is `checkpoints_exp/pupil_eye_geometry_all_615_2026-11-26/all_data_geometry.pth`.
  It loaded through the normal inference path and returned both masks and
  pupil geometry. Grouped CV provides the performance estimate for the recipe.
- Inspect closed and nearly closed eyes in the `images_test/` review batches
  and use labeled recordings outside the training pool for independent
  evaluation. The Nov. 26 folder index contains raw-mask measurements. The
  Nov. 30 folder index is the offline fallback batch and its
  `fallback_frames.csv` identifies the single affected frame.
- The matched `--split-eye-decoder` screen is complete for all four seed-0
  folds and both seed-1 repeat folds (1 and 0). Tiny-pupil IoU at 0.5 rose
  from 0.428 to 0.529 in the four-fold comparison and from 0.475 to 0.555
  in the repeat. After calibrated circle selection, equal-session visible
  pupil IoU moved from 0.653 to 0.649 and from 0.600 to 0.596, respectively.
  Open-eye IoU fell in both comparisons. Keep the split as an experiment.
  See the Nov. 29 work log and `checkpoints_exp/pupil_eye_split_decoder_2026-11-29/`.
- Use the shared decoder with the existing 20% circle-overlap selector.
  The maintainer declined the 0.65 fallback after reviewing the only extra
  mask in the full `images_test/` batch. See the Dec. 1 work log for the
  decision and the Nov. 29 work log for the offline comparison.
- An opt-in `0.5.0b1` wheel is available for local testing in
  `checkpoints_exp/pupil_eye_beta_2026-12-01/dist/`. The installed CLI smoke
  test produced eye masks and area measurements. Plain pip resolution still
  selects `0.4.1`. Rebuild the preview with the Dec. 2 eye measurements,
  overlay behavior, and CLI option removals. Choose a distribution channel
  before publishing.
- Check the fixed aspect-ratio thresholds and per-run width fences on
  independent labeled recordings, including near-closure, oblique views,
  and clipped eyes. The review batch has `fixed_threshold_flagged_frames.csv`
  and `width_outlier_frames.csv` under
  `images_test_prediction/eye_measurements_2026-12-02/`.
- Review wide-opening area errors on fold 0 and the large false eye areas on
  closed `HQL103_sleep260521_010` frames before choosing another architecture
  or refit. Train a pupil/geometry control on the current targets if a causal
  comparison against pupil-only segmentation is needed.
- Historical provenance/audits remain in `labeled_frames/dataset_manifest.json`
  and `checkpoints_exp/`. The archived source path map is recorded there. Active
  instructions and folder map are in `training/README.md`.

## CPU Soft-Gating Reliability

Status: investigated failed dev run `43148238321` at `cfa27fa`; its same-commit
main run and later dev/main runs passed. The sole failure was an experimental
soft-gate midpoint of 0.3754 instead of exactly 0.375 on Ubuntu/Python 3.10.
Matching dependency versions and a confirmed upstream MKL first-call sqrt race
make that race the leading explanation, not a directly reproduced local cause.

- The local fix uses `torch.hypot` to avoid MKL VML sqrt, retaining the exact
  boundary/midpoint assertions and checking fractional circles against scalar
  distances in float32/float64. Shipped inference does not call this helper.
- Include this fix in the next reviewed code push and verify the Linux matrix.
  No CI workflow, package dependency, published release, or remote ref changed.

## Targeted User Failure Cases

Status: the maintainer chose to release the approved pipeline as v0.4.1 and
prioritize targeted user data for a systemic model improvement. Thin-bridge
splitting and morphological opening are deferred; no extra cleanup is enabled.

- Collect original frames, all-head overlays, software version/command/checkpoint,
  expected visible-pupil boundaries, and recording/session identifiers.
- Follow `training/data_collection.md` for annotation and intake. Preserve recording
  grouping when evaluating model changes and include clean frames and tiny or
  partially occluded pupils alongside failure cases.
- Use the collected failure modes to choose the next model/data experiment.
- Joint training/fine-tuning is implemented locally through `--geometry-loss`
  (on by default in normal training/CV commands). Review this training update
  before including it in a subsequent release; v0.4.1 remains unchanged.

## Circle-Overlap Blob Selection

Status: the accepted 20% circle-overlap rule is integrated into `dev`. Keep every
whole 8-connected blob with at least 20% of its area inside the predicted circle,
with no circle expansion or confidence ranking. The existing checkpoint and 0.525
threshold isolate postprocessing from the proposed training change. Measurements
use all retained pixels; QC still reports confidence and fragmentation.

- Review `images_test_prediction/blob_selection_2026-11-11/` against
  `images_test_prediction/all_heads_2026-11-10/`, particularly the HQL090 frame
  `HQL090_sleep251012_010_eye_24367.png`, empty results, and fragmented pupils.
  That completed 12,950-image batch records the original 5% setting. The 20%
  runner defaults to `images_test_prediction/blob_selection_20pct_2026-11-11/`
  for a separate rerun; the existing 5% overlays are preserved.
- Compare with raw masks and the previous center/confidence/area selector on
  labeled fold predictions before claiming an accuracy improvement. Check
  per-session scores and empty-label false foreground; tune overlap or circle
  expansion only if the comparison supports it.
- Test radius-to-zero supervision on empty masks separately. Current geometry
  training ignores those frames, so its circle is not a trained presence signal.

## Treaty v0.9.1 Feedback

Status: template update applied locally; preview and apply matched without conflicts.
Evidence and reproducible rough edges are in
[`reports/treaty_v0.9.1_test_drive_2026-10-21.md`](reports/treaty_v0.9.1_test_drive_2026-10-21.md).

Feedback posted: [bug #30](https://github.com/yzhaoinuw/agent_collab_treaty/issues/30)
and a [diagnostic follow-up on #15](https://github.com/yzhaoinuw/agent_collab_treaty/issues/15#issuecomment-6328064722).
The [`reporting record`](reports/treaty_v0.9.1_upstream_feedback_2026-10-21.md)
contains the evidence and scope. Next action: recheck #30 when planning the next
treaty update. The traceback suggestion remains deferred; no local runtime work
or upstream PR is pending from this test drive.

## Pupil Measurements During Eyelid Occlusion

Status: deferred; not implemented or validated. The clarified priority is accurate
visible-pupil segmentation before cleanup or measurement. The two-axis idea below is
retained for later measurement work, not as a substitute for improving the masks.

Use horizontal pupil width (left/right edges) and visible vertical height directly.
Treat horizontal width as a pupil-size estimate while the widest horizontal section
remains visible; compare height/width with the usual open-eye ratio to flag possible
vertical occlusion. Eye orientation can also change the ratio, and severe occlusion
can reduce both measurements.

Do not pursue full-pupil ellipse reconstruction for this task. The maintainer reports
that prior attempts performed poorly with usable but imperfect masks, including
invented hooks or protrusions; contour fitting depends too heavily on their accuracy.

Next actions:

- Choose edge measurements that resist isolated mask protrusions; raw extrema can
  inflate either axis. Review representative imperfect masks before choosing a rule.
- Compare both axes and their ratio with the current area-based diameter on manually
  reviewed open-eye and partially occluded frames; define when width is unreliable.
- Keep the ratio's interpretation limited to possible occlusion: it neither measures
  eyelid opening directly nor distinguishes sleepiness from discomfort. Direct eye-opening
  measurement would require a separate eyelid-gap measurement if pursued.

## Cross-Recording Generalization

Status: open. On the weak Purple-sleep fold, the model can identify a dark eye aperture as the
pupil. Whether targeted augmentation reduces this error remains to be tested.

Priority as of 2026-11-03: the maintainer found no practical superiority from MEYE,
including the adaptation trial, and wants to improve our own model. The public
dataset's different framing/detail makes its benefit uncertain; keep it optional.
The first matched BCE-versus-BCE/Dice fold-2 screen is complete;
[results and artifacts](reports/loss_screen_2026-11-03.md). Dice improves image-mean
IoU from 0.600 to 0.621 but lowers equal-session mean from 0.628 to 0.574, including
a large HQL086 regression. Retain BCE for the separate edge-obstruction and
stronger-rotation experiments. No packaged-model change is selected.

Next actions:

- The maintainer approved the 50 before/after PNGs in
  `results/edge_obstruction_mottled_50_2026-11-05/`. The matched BCE edge band
  screen is complete. The candidate lowered equal-session mean IoU from 0.628 to
  0.606 and Purple trial 3 from 0.800 to 0.767, with false foreground on three
  rather than two of 14 empty labels. See [results](reports/edge_obstruction_screen_2026-11-05.md).
- The separate BCE screen with stronger rotation is complete. At ±45 degrees on
  50% of visits, it lowers equal-session mean IoU from 0.628 to 0.430 and Purple
  trial 3 from 0.800 to 0.524. Mean IoU on the ±30 and ±45 degree stress copies
  also drops (0.306 to 0.223). See [rotation and combined results](reports/rotation_screen_2026-11-05.md).
- Keep the plain BCE reference for any next experiment. All three proposed
  changes lower equal-session mean IoU on this fold and seed. Reuse its artifacts
  at `checkpoints_exp/loss_screen_2026-11-03_fold2/bce/` when sources and common
  settings still match. Confirm future gains on another fold and seed.
- If revisiting the 1:1 BCE/Dice recipe, investigate HQL086 under-segmentation
  and repeat on another fold and seed before combining it with augmentation.
  Its improvement in the 61-frame HQL097 session dominates the image-weighted
  score; the Purple session is essentially unchanged (0.800 versus 0.801).
- The tested obstruction bands avoid pupil foreground. If later allowing
  true synthetic pupil occlusion, set the covered target pixels to background so
  supervision remains visible-pupil segmentation. Preserve explicit negative masks
  and handle empty targets deliberately in soft Dice; BCE still supervises negatives.
  Review natural obstruction failures and clean sessions, per-session IoU, and
  false foreground on no-visible-pupil images; component counts alone are not accuracy.
- Optional external-data route: use the public [MEYE dataset](https://zenodo.org/records/4488164), retained under
  ignored `data/meye/zenodo_4488164/`; [acquisition and initial audit](reports/meye_public_data_2026-11-03.md)
  are complete. Curate its head-fixed dark-pupil subset first;
  keep bright-pupil two-photon images separate. Inspect blink/occlusion labels for
  compatibility with visible-pupil segmentation before training. Consider external
  pretraining followed by local-data fine-tuning, with validation grouped by local
  session; dataset access does not establish an accuracy gain.
- Collect and label diverse dark-aperture recordings.
- Use the [test-session audit](reports/test_session_audit_2026-10-26.md) before
  calling `images_test/` training-exposed or held out: two dated Purple recordings
  have no session-key match, another has only an ambiguous parent match, and three
  labeled sessions (99 pairs) are missing from the materialized folds. Reconcile
  those folders and recover the parent session's provenance before fold-based
  evaluation; the final all-labeled checkpoint has no historical split hash.
- The fold-2 geometry-head screen is complete. With the gate off, auxiliary
  circle supervision raised equal-session IoU from 0.628 to 0.661 and reduced
  detached foreground. The learned gate lowered IoU to 0.575 by clipping
  true pupil pixels, especially in HQL086. Four-fold geometry CV is now
  complete at seed 0. Its recipe selected 100 epochs and threshold 0.525.
  The accepted all-615 refit was published in v0.4.0 on 2026-11-09 at threshold
  0.525, but packaging incorrectly retained only the segmentation export and
  runtime omitted the intended geometry selector. The dev correction
  packages both heads and enables learned-center component selection by default;
  publication of that correction remains pending.
  README Usage includes independent segmentation and geometry inspection examples,
  plus combined `--show-all-heads` overlays and explicit raw-segmentation inspection.
  The local comparison is available at
  `images_test_prediction/geometry_release_review_2026-11-06/index.html`.
  Full candidate overlays in the shipped v0.3.0 style are available under
  `images_test_prediction/geometry_release_2026-11-06/`.
  A learned-center selector raised four-fold mean per-session IoU to 0.698
  versus 0.671 raw and 0.699 with the existing selector. The maintainer clarified
  that this combined pipeline was the intended release behavior. Its overlays
  remain under `images_test_prediction/geometry_center_2026-11-06/`; the manifest
  identifies changed frames.
  See the [work log](work_log.md#complete-geometry-cv-and-train-the-release-candidate-codex-gpt-6-effort-and-token-budget-not-exposed).
- Resume the geometry-selector deep dive before a new release. The predicted
  center influences blob selection; the radius is currently diagnostic only.
  Full-image resize-and-pad overlay rendering is restored, including HQL088
  frame 58779. All test PNGs were regenerated through the README console command
  with unchanged measurements. The updated overlays are available under
  `images_test_prediction/all_heads_2026-11-10/`, retaining confidence colors and
  marking the final region with a dashed contour. Its manifest records coverage
  and analysis CSV paths; `run.json` records the commands and CLI logs. Prior
  removal statistics remain in `checkpoints_exp/cli_all_heads_2026-11-10/previous_cropped_manifest.csv`.
  Review Purple trial 8 frame 03279: area support makes the 76-pixel left blob
  score 0.429 and beat the closer, more confident 49-pixel right blob at 0.373.
  It removes 68 pixels across three components and is flagged uncertain/invalid.
  Compare confidence, area, center distance, and possible radius information
  against labeled validation frames before changing the selection rule.
- Run any loss, threshold, or architecture experiment against the same labeled pool and report
  results for each session.
- The [MEYE raw-mask pilot](reports/meye_raw_mask_pilot_2026-10-22.md) is complete:
  two pretrained MEYE models and the current model were run on 85 frames. The user's
  example improves, but the mouse-only model also severely underestimates a dilated
  pupil and returns many empty masks. Review the gallery and label an independent
  panel before selecting/calibrating a model. Evaluate raw boundaries and spurious/missed
  regions; keypoint detection/full-ellipse reconstruction do not meet this goal.
  The [runner and directory guide](../scripts/meye/README.md) separate maintained
  experiment code from ignored downloads/runtime/results; the saved manifest records
  the exact existing source frames.
- Both MEYE checkpoints have also processed all 12,943 original PNGs in the ten
  input folders. Review `images_test_prediction/meye_mouse_2025/` and
  `meye_published_2022/` alongside the relocated historical U-Net predictions in
  `unet_attention/`. Overlays and native raw masks are separate; no cleanup or
  blink gating was applied. These are unlabeled inference results, not accuracy
  validation. Historical U-Net outputs cover eight folders; the first two Aug 12
  folders had no existing U-Net prediction directories to move.
  The maintainer's Oct 31 scan found MEYE no better on the reviewed subset. Keep
  our model as the default; do not prioritize MEYE integration on that evidence.
  The [pilot report](reports/meye_raw_mask_pilot_2026-10-22.md) now distinguishes
  the 2022 checkpoint's 9,828 training examples from the 2025 model's unpublished,
  unverified training count.
- A prompt-assisted SAM 2 comparison remains optional and has not been run.
- The maintainer authorized MEYE fine-tuning only, explicitly skipping a matched
  U-Net retrain: the existing shipped model is the practical bar even though it
  trained on more local examples. The [completed training run](reports/meye_finetune_2026-10-31.md)
  adapts the 2025 pupil output using 467 training pairs and 144 validation pairs from existing manifest fold 0;
  four holdout pairs remain excluded. Use validation for stopping/checkpoint choice,
  then review new raw predictions beside the existing outputs. No rigorous matched
  comparison is required. Supervise only pupil channel 0, with no invented auxiliary
  labels. If adaptation provides no practical gain, prioritize our model's
  BCE-versus-BCE/Dice ablation and failure-targeted data before another model search.
  The selected epoch 20 improves validation mean IoU from 0.321 to 0.645, but HQL095
  declines from 0.555 to 0.352. Review the new predictions, including that regression,
  before choosing a replacement. All 12,943 frames are exported under
  `images_test_prediction/meye_mouse_2025_finetuned_2026-10-31/`; start with its
  `review/index.html`. The large-pupil failure improves, but the original reported
  frame regains a detached false region after adaptation. Our shipped model was
  not retrained or rescored and remains the default.
- Other training changes remain deferred: pretrained encoder adaptation and
  boundary/hard-example or contrastive supervision are possible later experiments.
  The [model review](reports/pupil_model_options_2026-10-22.md)
  records SAM/SAM 2, CSA-CNN, and DINOv3 evidence and its limits; no winner is selected.
- Prioritize our model and expanding its training data over implementing CSA-CNN from its paper. Official
  CSA-CNN code/weights were not located; a reproduction would require explicit design
  choices. If later pursuing a lightweight training experiment, compare a pretrained
  MobileNetV2-style mask model with CE/Dice before adding attention/contrastive losses.
  SAM 2.1 Tiny is 38.9M parameters / 156 MB versus our 0.467M / 1.9 MB; measure runtime
  and memory before considering it for deployment.

## Velocity Quality Control

Status: mean segmentation confidence is diagnostic only; the extra 0.90
confidence rejection/warning was removed. Pixel thresholding and weighted centers
are unchanged. Empty-mask, circularity, border, and temporal-area checks remain.

Next actions:

- Measure a mouse PLR maximum constriction velocity on this rig.
- Validate the quality thresholds on additional recordings before treating them as universal.
- Consider smoothing only after measuring center jitter and preserving fast REM movements.
- Review `images_test_prediction/HQL090_centers_2026-11-11/HQL090_sleep251012_010_eye/`
  and the matching center table/plot under `results/HQL090_centers_2026-11-11/`.
  This is the requested sparse-frame center inspection, not a velocity run.

## Frame Recommendation

Status: shipped. The recommender uses the latest completed local cross-validation committee in
`checkpoints_exp/cv`.

Next action:

- Make that local-committee prerequisite clear wherever a fresh-clone user encounters the tool.

## Deferred Until After v0.3.0

- Remove the deprecated `dataset.py` and `generate_pupil_mask_prediction` shims.
- Decide whether public plots should use `pupil_diameter_input_pixels`.

## Settled Constraints

- Keep recording sessions intact across folds; `training_data_split.json` records the training
  assignments.
- Keep the Purple trial-5 outer-holdout session separate.
- Package data must contain only `mouse_pupil_analysis`; CI and release checks protect this.
