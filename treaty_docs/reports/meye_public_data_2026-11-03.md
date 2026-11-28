# Public MEYE data acquisition

Date: 2026-11-03. Status: acquired and inspected; no training or ingestion.

The maintainer found no practical superiority from pretrained or adapted MEYE and
redirected work toward improving our own model. Its public data are available for
that purpose even though MEYE itself is not being promoted.

## Available versus unavailable

The [public version 1 dataset](https://zenodo.org/records/4488164) contains 11,897
image/mask pairs: 5,061 head-fixed mouse, 2,551 two-photon mouse, and 4,285 human.
Its metadata declare CC BY 4.0. The
[paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC8489024/) describes head-fixed
dark pupils and potentially bright pupils during two-photon recordings; labels
were drawn using ellipses or polygons.

The [release](https://github.com/fabiocarrara/meye/releases/tag/v0.1.1) still calls
the 2025 mouse-only training dataset unpublished. The public archive therefore
does not reproduce that model's full training pool. The previously downloaded
2022 training details also reference an additional `newDataset` directory, so the
public version 1 archive must not be called that checkpoint's complete dataset.

## Local acquisition and checks

All local paths below are relative to repository root and ignored:

- `data/meye/zenodo_4488164/NN_human_mouse_eyes.zip`: original 246,351,685 bytes;
  MD5 `ea9c8f53a285c08c9789d97280ad39ec` matches the publisher.
- `raw/NN_human_mouse_eyes/` within that directory: original archive contents,
  with safe extraction paths checked. Actual inputs are JPEGs, masks are PNGs.
- `record.json`: original Zenodo API metadata, including creators and license.
- `mouse_annotations.csv` and `head_fixed_annotations.csv`: filtered indexes,
  with originals preserved in the extracted archive layout.
- `inspection.json`, `inspect_dataset.py`, `mouse_review.png`,
  `review_selection.json`, and `README.md`: local audit and inspection artifacts.

All 11,897 indexed image/mask paths exist. All mouse pair dimensions agree and
their red-channel targets are binary 0/255. Head-fixed data have 29 subject IDs,
841 blink flags, 776 empty masks, and 90 blink-flagged nonempty masks. Two-photon
data have four subject IDs and no blink flags.

Two ingestion issues need attention:

- CSV width/height are reversed for all non-square mouse images (3,346 head-fixed,
  1,952 two-photon). Read actual dimensions; preserve coordinate conventions.
- In a 24-example convenience review, some partly closed-eye masks appear rounded
  beyond the visible eyelid opening (09/10), while others are clipped. This is a
  label-policy compatibility concern, not a quantified dataset-wide error rate.

## Next experiment

Curate head-fixed examples first, including appropriate closures/negatives, and
audit occluded labels against our visible-pupil policy. Prepare paired ROIs without
changing our 148-square model convention. An external-data pretraining stage followed
by local-data fine-tuning is a candidate; retain local session-grouped validation
and avoid letting the larger external pool dominate local adaptation.

Keep bright-pupil images separate initially. Preserve external provenance and subject
IDs. Our labeled pool, fold manifest, checkpoints, and predictions remain unchanged.

Verification: downloaded official Zenodo API metadata and archive; checked publisher
MD5 and archive extraction paths; ran the local `inspect_dataset.py` over all indexed
paths and all mouse masks; inspected the saved contact sheet; checked Git ignores,
documentation links, rotation preservation, and whitespace. No package tests or
training were run because no runtime or training code changed.
