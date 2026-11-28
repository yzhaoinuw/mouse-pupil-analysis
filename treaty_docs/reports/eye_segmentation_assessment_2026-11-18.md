# Eye segmentation and decoder-shared geometry assessment

Date: 2026-11-18. Scope: initial assessment and annotation-workspace preparation.
The subsequent pipeline implementation is recorded in
[eye_pipeline_2026-11-18.md](eye_pipeline_2026-11-18.md). Original pupil data and
the packaged checkpoint remain unchanged; 13 new eye masks are now imported.

## Accepted sequence and labeling workspace

The maintainer chose to add eye labels to the existing data, then implement and
validate joint pupil/eye segmentation while keeping geometry at its current
encoder bottleneck. Decoder sharing is deferred until this pipeline works. The
factorial comparison below remains a possible later experiment, not phase-one work.

Prepared `frames_to_label/eye_reannotation/` with copies of all 615 current
training images across their original 25 sessions. Start with
`HQL090_sleep251012/images/` (13 frames) and proceed session by session. Each
image has an editable Labelme JSON beside it. Reused 582 original pupil JSONs
only after their image pixels and rasterized pupil targets matched current data:
360 from original intake recording folders, 166 from `images_train/`, and 56
from `images_validation/`. The latter two locations were missed in the first
preparation pass and recovered afterward, preserving any existing working shapes
and flags. All 13 starting-session frames now display their original pupil shapes.
The other 33 frames have empty editable pupil shapes while their existing pupil
PNGs remain authoritative: 29 in `260807_3582_Purple_trial3` and four in
`260812_3582_Purple_trial5`. Original JSONs for those 33 were not located in the
repository search. None require a pupil redraw to add an eye annotation.

Workspace `manifest.json` maps every copy to its original image/pupil mask,
hashes, session, fold, and holdout status. It is preparation metadata, not the
training split authority. `README.md` gives labeling instructions. Working JSONs
have two image-level flags: `no_visible_eye` for a confirmed empty opening and
`eye_uncertain` for an unreliable boundary. A polygon labeled `eye` marks a
positive target; no eye polygon with both flags false means unreviewed. These
semantics are chosen for the upcoming importer extension, not supported by the
current importer. Keep existing pupil labels/markers independent.

Labelme is installed at
`C:\Users\yzhao\miniconda3\envs\image_segmentation\Scripts\labelme.exe`;
the pupil-training environment does not currently include it. Open one session's
`images/` folder, create the eye polygon, and save its JSON beside the image.

### Current fold copies versus the complete labeled pool

Read-only audit on 2026-11-18 confirmed that `folds/` has 516 images and 516
matching masks, with no annotation JSONs: cv1 114, cv2 160, cv3 134, cv4 104,
and holdout four. Each existing fold pair matches its canonical pair byte for
byte. The complete `labeled_frames/` pool and `training_data_split.json` contain
615 pairs. The 99 absent from these older fold copies are 30 from Purple trial-5
15:46, 20 from Purple trial-5 15:05, and 49 from Purple trial-7. Do not count
`folds/` as the complete current annotation pool or use it to populate reannotation.
No fold folders were refreshed during this audit.

Original JSONs matched to the current training pool are distributed as follows:

| Original source folder | Current training annotations matched |
| --- | --- |
| `images_train/` | 166 |
| `images_validation/` | 56 |
| `frames_to_label/260812_3582_Purple_trial5_2026-08-12T15-46-08.054-1/extracted_frames/` | 30 |
| `frames_to_label/260812_3582_Purple_trial5_2026-08-12T15-05-55.154-1/recommended/` | 20 |
| `frames_to_label/260817_3582_Purple_trial7_2026-08-17T15-38-08.117-1/extracted_frames/` | 49 |
| `frames_to_label/HQL095_sleep260324_010/extracted_frames/` | 38 |
| `frames_to_label/HQL096_sleep260320_007/extracted_frames/` | 102 |
| `frames_to_label/HQL097_sleep260321_010/extracted_frames/` | 61 |
| `frames_to_label/HQL103_sleep260521_010/extracted_frames/` | 60 |
| Total recovered original annotations | 582 |

These counts exclude uncertain/nontraining annotations and duplicate source
copies. The labeling workspace has 615 JSONs: 582 with recovered pupil labels
and 33 placeholders referencing existing authoritative pupil masks in its manifest.

## Target and annotation policy

The maintainer confirmed that **eye** means the visible opening between the
eyelids, including the pupil. The proposed targets are overlapping binary masks:
`pupil` and `eye`. A pupil pixel can be positive in both channels. Independent
sigmoid outputs and separately weighted binary losses fit this definition.
An exclusive three-class representation would instead need to distinguish
background, eye excluding pupil, and pupil, then union the latter two for eye area.

Proposed Labelme workflow:

- Keep existing pupil annotations/masks and add an `eye` polygon to the same
  source image. Retain source JSONs as editable annotation masters.
- Outline the eyelid aperture, without reconstructing an eyeball behind closed
  lids. Decide a consistent policy for whiskers crossing the aperture; a filled
  aperture without small whisker/reflection holes is a useful starting convention.
- An open eye with no visible pupil can have a valid eye polygon and an explicit
  negative pupil target. A fully closed opening has an explicit empty eye target;
  a visible narrow slit remains a positive eye target.
- Represent missing/unreviewed or uncertain eye labels separately from reviewed
  empty labels, using the workspace flags described above. Per-target validity
  would also allow a clear eye label when the pupil boundary is uncertain.
- Preserve image coordinates, existing session identity, and fold/holdout
  assignments during reannotation. Do not import copies as new recording sessions.
- First label a varied pilot covering different sessions, open/partial/closed
  eyes, small pupils, blur, low contrast, and obstructions. Review boundaries and
  containment overlays before annotating the rest of the pool.

Labelme supports multiple labeled shapes in one JSON; the restriction is in this
repository's importer, not the annotation format. See the
[official Labelme project](https://github.com/wkentaro/labelme) and its
[semantic segmentation example](https://github.com/wkentaro/labelme/tree/main/examples/semantic_segmentation).

## Implementation constraints identified before the change

The following records the pre-change assessment. Joint pipeline support is now
implemented on `experiment/eye-label`; see the implementation report above for
current behavior. Geometry's decoder attachment remains a future experiment.

- `mouse_pupil_analysis/unet.py` accepts `out_channels`; a two-channel forward
  pass already produces `[1, 2, 148, 148]`. A shared decoder with two final
  pixel classifiers is the smallest model extension; separate full decoders are
  unnecessary for the first experiment.
- `training/labelme_json2png.py` accepts only `pupil`, `no_visible_pupil`, and
  `uncertain`, and requires one distinct label kind per annotation. It rejects
  `eye` now; adding it to the allowed set alone still leaves the mixed-label
  rejection. Its import command intentionally refuses existing sessions.
- `SegmentationDataset` loads one grayscale mask and converts every nonzero
  value to foreground. A single PNG with class IDs 1 and 2 would be collapsed.
  It needs aligned pupil/eye targets, per-target validity, and identical spatial
  augmentation for the image and both masks.
- A compatible proposed layout keeps `masks/` for pupil and adds `eye_masks/`
  plus annotation/validity metadata. Reannotation needs a reviewed update path
  for existing frames, including any materialized fold copies, rather than
  relabeling them as new sessions. This layout is a recommendation, not adopted.
- Training, metrics, threshold calibration, checkpoint architecture metadata,
  loading/fine-tuning, prediction records, overlays, and requested eye-area
  outputs also need channel-aware changes. Current inference assumes a single
  probability map. Preserve pupil measurements' channel semantics explicitly.
- Existing encoder/decoder weights and the pupil output filter can initialize
  the new model; initialize the eye filter separately. Legacy checkpoint loading
  must remain explicit. Moving geometry changes its input and requires head
  adaptation/reinitialization; merely relaxing strict loading is insufficient.

The local pool currently contains 615 image/mask pairs across 25 sessions. Its
16 JSONs are uncertain annotations; normal imported trainable pairs retain raster
masks rather than their editable JSONs. The original recording folders under
`frames_to_label/` (excluding the new workspace) have 377 JSONs (319 pupil,
42 no-visible-pupil, 16 uncertain shapes). Older editable originals also remain
in `images_train/` (166) and `images_validation/` (56), despite those folders'
derived-data role. Preserve these annotation originals. Reuse original JSONs
where available; otherwise retain the existing pupil PNG and add the eye
annotation without requiring the pupil to be redrawn.

## Geometry sharing

Current `GeometryUNet.forward_with_geometry` reads the final encoder feature
map. At 148-square input the encoder maps are 148, 74, and 37 pixels square;
geometry reads the 128-channel 37-square map, pools to a spatial 4-square grid,
and regresses center x/y and radius. It retains spatial information, but shares
no decoder layers. Geometry loss already supervises the shared encoder.

A first experiment can branch geometry after `up1` and `conv1`, where features
are 64 channels at 74-square resolution. Geometry loss would then train the
encoder and first decoder block; the remaining decoder produces pupil/eye
logits at 148-square resolution. Adapt geometry's channel count and spatial
pooling. A final-decoder attachment is another ablation, not an assumed upgrade.

Sharing changes the training gradient path. It does not feed the predicted
circle into the pupil logits. For explicit inference-time localization guidance,
a later experiment could predict a coarse pupil-center heatmap and concatenate
it with later decoder features. A spatial heatmap also supports differentiable
coordinate extraction; see [DSNT](https://arxiv.org/abs/1801.07372). Radius can
remain separately regressed. This is more involved than moving the branch.

Keep the visible-pupil objective: current geometry targets are minimum enclosing
circles computed from transformed pupil masks, not anatomical full-pupil circle
annotations. Empty pupil masks currently contribute no geometry regression loss.
An eye label does not make the circle a trained pupil-presence signal.

## Expected benefit and comparison

Eye supervision could teach aperture boundaries and distinguish a dark eye
opening from pupil foreground. It supplies new annotation information, whereas
current geometry targets are derived from existing pupil masks. This is a
plausible benefit, not an accuracy result; tasks can compete and the much larger
eye target should have its own loss weight and metrics. Shared/task-specific
feature designs have established precedent in
[MTAN](https://arxiv.org/abs/1803.10704), but do not establish an improvement here.

Use the same pupil training pairs, session splits, initialization policy, and
training budget for a small factorial comparison:

| Variant | Segmentation targets | Geometry attachment |
| --- | --- | --- |
| A | Pupil | Current encoder bottleneck |
| B | Pupil and eye | Current encoder bottleneck |
| C | Pupil | First decoder block |
| D | Pupil and eye | First decoder block |

Mask unavailable eye targets out of their loss and metrics. Compare raw pupil
IoU/Dice, per-session and difficult-case results, empty-pupil false foreground,
eye IoU/boundary quality, and geometry errors. Calibrate each channel on validation
data only. Also evaluate the existing circle selection separately, so
postprocessing cannot conceal whether the raw pupil head improved. An initial
screen can select experiments; use the existing session-held-out protocol for
promotion. Do not introduce hard eye clipping during this comparison, since an
undersegmented eye could remove correct pupil pixels.

## Verification performed

- Inspected the current model, importer, augmentation/dataset, trainer,
  checkpoint loader, session-split code, and relevant project documentation.
- Ran an in-memory forward/backward probe using the `pupil_tracking` environment:
  confirmed encoder/decoder feature sizes and two-channel UNet output. A loss
  using only current circle predictions reaches encoder parameters and leaves
  both decoder blocks and the output classifier without gradients.
- Counted the local training pairs and intake annotation labels without changing
  them. No training or accuracy comparison was run.
- Preparation verified all 615 copied image hashes, original pupil-mask hashes,
  JSON payloads, and matching image/JSON inventories. Source and training data
  were not modified. Inspected the installed Labelme source for directory input,
  polygon creation, and loading/saving image flags.
