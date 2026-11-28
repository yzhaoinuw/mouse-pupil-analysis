# Test-session membership audit

Date: 2026-10-26. Scope: current original PNGs in `images_test/`,
`training_data_split.json`, `labeled_frames/`, and the existing materialized `folds/`.

## Finding

We cannot confirm that every test recording has already been used for training.
There are 12,943 original PNGs in ten input directories. Membership of a session
in the labeled pool is different from inclusion of every test frame, and current
materialized folds are incomplete relative to the split manifest.

Both the manifest and labeled pool contain 615 image/mask pairs. `folds/` contains
516 pairs including four holdout pairs (512 in CV folders). Every counted image has
a matching mask. All 516 materialized images are pixel-identical to their same-key
labeled-pool counterparts. Three sessions account for all 99 missing materialized pairs.
No fold assignment or training data was changed during this audit.

## Dated Purple recordings

| Input recording (timestamp) | Input frames | Labeled pool / manifest | Current materialized folds |
| --- | ---: | --- | --- |
| Aug 12 trial 5, 15:05:55.154 | 150 | 20 pairs; fold index 3 / cv4 | Missing |
| Aug 12 trial 5, 15:11:53.134 | 2,091 | Only a broader trial-5 parent key; exact recording unresolved | No timestamp-specific session |
| Aug 12 trial 5, 15:46:08.054 | 2,616 | 30 pairs; fold index 0 / cv1 | Missing |
| Aug 17 trial 7, 15:13:36.863 | 1,788 | No matching session key | Absent |
| Aug 17 trial 7, 15:38:08.117 | 1,811 | 49 pairs; fold index 3 / cv4 | Missing |
| Aug 19 trial 8, 16:01:52.356 | 1,796 | No matching session key | Absent |

The broad `260812_3582_Purple_trial5` parent contains four holdout pairs. Its name
does not establish which timestamped recording supplied them. It must not be
silently treated as a match for the 15:11 recording.

The other four input folders have matching session keys in both the manifest and
materialized folds: `images_test_1` (945 frames), `images_test_2` (935),
`images_test_3` (16, two animal/date/condition session keys), and
`images_test_hyunseok` (795, twelve session keys). Some session keys combine several
recording prefixes; this establishes the declared session grouping, not the exact
training history of every recording or individual frame.

## Exact frame overlap and checkpoint limits

Decoded grayscale dimensions plus SHA-256 identify 79 test inputs as pixel-identical
to labeled-pool images: 20 from the Aug 12 15:05 recording, ten from Aug 12 15:46,
and 49 from Aug 17 15:38. There were no pixel-identical matches to current fold
images. A missing hash match does not establish independence: crops, resizes,
different encodings/compression, or other preparation may change pixels.

The packaged `615pupils_thresh=0.5_iou=0.6080` checkpoint metadata and training log
record an all-labeled refit on 615 pairs, including sessions normally excluded from
CV. The metadata has no split-manifest hash. Therefore the incomplete current
`folds/` tree cannot establish the historical training set of these final weights;
nor can this audit certify a clean held-out test set.

## Reproduction and local evidence

Run `python scripts/audit_test_sessions.py` with the `pupil_tracking` environment.
The helper normalizes optional `pupil_recording` text and checks the longest session
prefix; timestamped siblings make a broad parent-only match explicitly ambiguous.

Detailed per-recording results and the manifest hash are in ignored
`images_test_prediction/session_audit.json` and `session_audit.csv`.
`relocation_manifest.json` records paths, sizes, and SHA-256 values for all 10,702
historical U-Net output files moved out of `images_test/`; their contents were
verified unchanged after relocation.

Next: resolve the broad trial-5 provenance and reconcile materialized folds with
the current manifest before using those folders for evaluation. Keep the test
recordings with absent session keys as candidates for a separate evaluation panel,
subject to checking historical training provenance.
