# Initial joint pupil and eye pipeline

Date: 2026-11-18. Branch: `experiment/eye-label`, created from dev `85e9a57` with
the existing uncommitted geometry-training/documentation work preserved. This
session does not commit, push, open a PR, or publish a model.

## Implemented behavior

- Optional `--eye-segmentation` in training/CV and saved recipes enables two
  overlapping sigmoid channels in the fixed order `[pupil, eye]`. The eye is the
  filled visible eyelid opening, including the pupil. Geometry still branches
  from the original encoder bottleneck and supervises only pupil-derived circles.
- `--eye-loss-weight` controls the independent eye loss (initial default 1).
  Reviewed empty masks are negatives; missing/uncertain eye targets are ignored.
  Both masks share all spatial transforms. Pupil-based checkpoint selection and
  calibration are retained; eye validation metrics are separate and use 0.5.
  Eye metrics are null without reviewed validation eyes. A training split without
  any reviewed eye targets is rejected instead of exporting an unsupervised head.
- `training/import_eye_labels.py` validates the workspace, hashes, existing pupil
  polygons where available, and canonical session identities before writing
  reviewed `eye_masks/`. It preserves pupil data and split assignments. Explicit
  uncertainty removes an older eye target; unreviewed entries are skipped.
  New-session Labelme import also separates pupil and eye polygons correctly.
- Checkpoint loading detects one versus two mask channels. Fine-tuning can retain
  both channels or add a freshly initialized eye filter while copying the original
  pupil filter, shared network, and applicable geometry weights. Eye mode remains
  opt-in, including backward-compatible older recipes. Package provenance records
  eye settings when enabled; the existing shipped checkpoint is not replaced.
- Joint inference separates pupil and eye arrays before pupil selection/QC.
  `eye_thresh` / `--eye-thresh` defaults to 0.5 independently of pupil calibration.
  Artificial padding is excluded from eye masks. The CSV adds eye areas in model
  and input-image pixel-squared units only for joint checkpoints. Requested
  overlays show cyan eye boundaries and save binary PNGs under `eye_masks/`.
  Eye outputs do not clip or otherwise constrain the pupil.

## Local data and verification evidence

Imported the 13 reviewed HQL090 masks from the 615-frame workspace. The other
602 remain unreviewed and do not train the eye channel. All original source
images, pupil masks, the frozen split record, and packaged weights were checked
against their pre-import/pre-training hashes and are unchanged.

A real CLI one-epoch fine-tune ran on all 615 current pairs using the existing
checkpoint and 13 eye targets. Both segmentation filters and the original
geometry head changed. The segmentation-only and full-geometry exports produce
bit-identical segmentation logits. Actual `run-pupil-analysis` CLI inference on
all 13 frames produced eye-area columns, 13 overlays, and 13 binary eye PNGs.
One overlay was visually inspected for rendering. The eye head is still poorly
trained after this plumbing run; this is not a model-accuracy result.

Recipe, initial fingerprints, exports, inference outputs, and verification JSON:
`checkpoints_exp/eye_pipeline_smoke_2026-11-18/`. A source/document baseline from
before branch changes is under `checkpoints_exp/eye_label_baseline_2026-11-18/`.
Generated data and experiment outputs remain local and ignored.

Automated coverage exercises original-data preservation, whole-batch validation,
closed/uncertain/unreviewed semantics, synchronized augmentation, zero eye-loss
gradients for unknown targets, sparse validation aggregation, checkpoint
upgrade/downgrade, geometry preservation, independent thresholds, padding/area
conversion, real training/inference, and CV recipe/package provenance.

All 255 tests pass, including 17 new eye cases. Repository Ruff and Black pass
with the unrelated local pre-commit cache excluded. Explicit wheel/sdist builds
pass with `--no-isolation`; namespace checks pass and all three original packaged
assets match their source bytes in both archives. The initial default build via
sdist hit Windows path length under the deep temporary folder; building wheel
and sdist explicitly from source avoided it. Source-only eye utilities and tests
are present in the sdist. No build is published.

## Next experiment

Continue eye annotation across sessions before model evaluation. The sole
eye-labeled session is in CV fold 1, so that fold currently has no eye-labeled
training session. Same-pool checkpoint initialization in the smoke is not
leakage-free cross-validation. Keep geometry at its current attachment while
establishing the pupil/eye baseline. Eye threshold 0.5 is not yet calibrated.

See [the training guide](../../training/README.md#experimental-pupil-and-eye-segmentation)
for import and training commands.
