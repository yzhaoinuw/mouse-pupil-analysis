# Pupil model and training options

Reviewed 2026-10-22. The initial literature review did not run models. The subsequently
authorized [MEYE pilot](meye_raw_mask_pilot_2026-10-22.md) tested two pretrained models
on 85 local frames, followed by full-collection predictions. On 2026-10-31 the
maintainer authorized pupil-only MEYE fine-tuning and explicitly skipped retraining
our model for a matched comparison. Training runs under `scripts/meye/`; package
integration remains deferred.

## Practical conclusion

The user clarified the priority: accurate segmentation of the visible pupil, including
eyelid clipping, judged on raw masks before cleanup or diameter extraction. Do not
substitute idealized ellipse reconstruction or keypoint tracking for this objective.
MEYE remains a mouse-trained segmentation comparison. Pretrained SAM/SAM 2 and
stronger mask-training objectives are additional candidates. NeuroPupil, Pupil-DLC,
and ellipse-output methods below are retained as earlier research, outside the current
primary objective. MEYE adaptation is now authorized; other training changes remain
deferred. The completed MEYE pilot improves the
specific reported failure but also exposes substantial misses; no replacement is selected.

## Follow-up: progress specific to visible-pupil masks

### Pretrained segmentation rather than learning from scratch

The SAM 2 pupil study evaluates raw masks on human VR/mobile eye datasets using one
point prompt per video and no task-specific fine-tuning. Table 1 reports pupil IoU
0.8997 on OpenEDS2019 and 0.9233 on OpenEDS2020, compared with specialist scores
0.956 and 0.9517 respectively. Thus it is a credible low-annotation alternative,
not a demonstration that generic SAM 2 beats specialist models universally. The
model uses learned video memory; this is part of segmentation, not subsequent mask
morphology or ellipse fitting. Mouse transfer, severe closure, and the need for
corrective prompts remain to be tested. Its point-prompt requirement also differs
from a fully automatic single-frame segmentation API.

- [Paper and full evaluation](https://arxiv.org/html/2410.08926v2)
- [Authors' long-video implementation](https://github.com/dcnieho/segment-anything-2)

A 2025 mouse neuroscience study describes fine-tuning SAM for pupil masks, freezing
the encoder and adapting the decoder with DiceFocalLoss. Extended Data Figure 2
describes manually labeling outlier frames and their neighbors and returning them
to training. This supports transfer learning and targeted failure correction as
practical mouse-specific strategies; the study is not a head-to-head architecture
benchmark establishing superiority to our U-Net. The primary article's full web text
was intermittently inaccessible; indexed methods and figure text were available.
[Paper](https://www.nature.com/articles/s41593-025-02069-z),
[indexed full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC12699989/).

### Global context and better pixel-level supervision

CSA-CNN (ETRA 2024) retains a U-Net-style encoder/decoder, adding self-attention,
pixel-level contrastive learning, and a difficulty-weighted CE/Dice objective based
on area and edge agreement with labels. It predicts a pixel mask rather than ellipse
parameters. Table 1 reports IoU 0.63 versus 0.55 for its base MobileNet-U-Net on
human ElSe/ExCuSe testing. This is evidence of an improvement under that protocol,
not proof of near-perfect masks or mouse transfer. Audit annotation conventions for
occlusion and code/weight availability before adoption; availability was not verified.
[Author-uploaded paper](https://www.researchgate.net/publication/381154630_CSA-CNN_A_Contrastive_Self-Attention_Neural_Network_for_Pupil_Segmentation_in_Eye_Gaze_Tracking),
[publisher record](https://doi.org/10.1145/3649902.3653351).

### Newer transformers are not automatically better pupil segmenters

A July 2026 preprint adapts pretrained DINOv3 ViT-Small features with attention
refinement and a convolutional pixel decoder, comparing against U-Net and SegFormer
on human anterior-eye images. Overall seven-class mIoU improves to 85.55%, but the
pupil-class IoU is 91.4 +/- 1.8 versus 91.9 +/- 0.4 for EfficientNet-B5 U-Net.
Do not advertise the overall anatomical-segmentation gain as a pupil-specific win.
Frozen-backbone experiments illustrate an adaptation option but underperform full
fine-tuning in this study. The paper reports no mouse results.
[Paper, Tables 1 and 2](https://arxiv.org/html/2607.27087v1).

The pretrained MEYE comparison is complete. The maintainer authorized the next
practical step: adapt the mouse-only 2025 pupil output and review its predictions
beside the existing U-Net outputs, without retraining our model. A prompt-assisted
SAM 2 pilot and other training changes remain optional later steps.

## Current baseline

### Size and implementation feasibility follow-up

Measured locally: the current attention U-Net has 467,331 parameters and its packaged
checkpoint is 1,901,199 bytes. The official SAM 2 repository lists 38.9 million
parameters for SAM 2/2.1 Tiny and 224.4 million for Large. HEAD requests to the
official checkpoint host returned 156,008,466 bytes for SAM 2.1 Tiny and 898,083,611
for SAM 2.1 Large. Original SAM ViT-H is 2,564,550,879 bytes. These are decimal file
sizes, not GPU memory requirements; no checkpoint bodies were downloaded.
Tiny has about 83 times our current parameter count. Its standard configuration uses
1024-pixel inputs, so parameter/file size alone cannot predict runtime or memory at
our much smaller source-image size. No local SAM speed/VRAM benchmark was run.

- [Official SAM 2 model sizes](https://github.com/facebookresearch/sam2#model-description)
- [Tiny configuration](https://github.com/facebookresearch/sam2/blob/main/sam2/configs/sam2.1/sam2.1_hiera_t.yaml)
- [Original SAM checkpoints](https://github.com/facebookresearch/segment-anything#model-checkpoints)

CSA-CNN's paper describes MobileNetV2-inspired inverted residual blocks, Q/K/V
self-attention, encoder/decoder skip connections, a segmentation head, and an
auxiliary pixel-embedding head for contrastive training. Section 3.2 supplies the
CE/Dice, difficulty, and contrastive objectives; training describes a pixel-embedding
memory bank. The embedding objective is training machinery rather than a required
postprocessing step. A PyTorch implementation from these building blocks is feasible,
but exact author reproduction requires resolving implementation details, checking
loss notation, and reproducing data/augmentation settings. Do not invent an official
parameter count or promise it is as cheap as our present U-Net; attention costs must
be measured.

Searching the paper, the first author's project page, and targeted public-code results
did not establish an official CSA-CNN implementation or pretrained weights. The author
page links the paper but no accompanying CSA-CNN code. Other projects named CSA-CNN
are not evidence of this paper's implementation.
[Author page](https://soumilchugh.github.io/projects.html).

Suggested next step remains a pretrained MEYE raw-mask comparison on representative
failures, requiring no new training. For a subsequent lightweight training experiment,
use a pretrained MobileNetV2-style encoder with a pixel-mask decoder and CE/Dice,
then add attention and contrastive training separately. Label this a CSA-CNN-inspired
experiment until fidelity is established. SAM 2.1 Tiny is an optional external quality
reference; its larger resource cost does not yet justify adopting it for deployment.

The repository uses a compact U-Net with two downsampling stages and optional spatial
attention, 148 x 148 inputs, and binary cross-entropy training. The packaged model was
trained from scratch on 615 labeled pairs. Its filename's 0.6080 is the mean grouped-CV
macro IoU used to choose the recipe, not a fresh evaluation of the final weights.
See `mouse_pupil_analysis/unet.py`, `training/_trainer.py`, and the packaged checkpoint
JSON. Scores from other papers use different data and metrics and cannot be ranked
against this number directly.

## Mouse-specific candidates

### MEYE: first comparison for segmentation masks

The published model uses a U-Net variant with additional eye/blink prediction outputs.
The paper's dataset contains 11,897 images, including 7,612 mouse images; its training
uses augmentation and binary cross-entropy. This is evidence against treating our
loss choice or the U-Net family alone as the explanation for poor masks. The paper
compares U-Net with DeepLabv3+ backbones and selects U-Net for its speed/quality tradeoff.

The official release also lists `meye-2025-03-12-Offline.h5`, a mice-only pretrained
model trained on an unpublished dataset. Its dataset should not be equated with the
published mixed-species dataset. Public model listings were checked; inference was not.

- [Paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC8489024/)
- [Code and prediction instructions](https://github.com/fabiocarrara/meye)
- [Model release](https://github.com/fabiocarrara/meye/releases/tag/v0.1.1)

### NeuroPupil: direct pupil edges rather than a complete mask

The 2026 preprint describes SLEAP/U-Net prediction of four pupil boundary keypoints:
top, bottom, left, and right. It reports training on 400 annotated images from 200
mouse videos and benefits from pooling animals and recording conditions. These are
keypoint annotations, not 400 dense segmentation masks. The representation directly
matches the proposed axial measurements and avoids requiring a good full mask.

The authors' repository links a pretrained animal model; the Zenodo record lists a
475.9 MB archive. This is an available comparison, not merely a training recipe.
Treat the study as preliminary and verify performance on new animals/recordings and
partially closed eyes; do not interpret confidence or reported precision as proof of
accurate hidden-pupil reconstruction.

- [Preprint](https://www.biorxiv.org/content/10.64898/2026.05.14.725098v1)
- [Indexed manuscript](https://pmc.ncbi.nlm.nih.gov/articles/PMC13228439/)
- [Code and pretrained model links](https://github.com/yyildirimlab/NeuroPupil)
- [Animal model record](https://zenodo.org/records/21298222)

### Pupil-DLC: broader mouse training and a pretrained general model

The journal abstract reports 21,909 annotated frames from more than 140 mouse videos
across awake and drug-induced states. It predicts landmarks, then fits an ellipse;
it is not a pixel-mask segmentation replacement. The repository advertises a
pretrained General Model plus individual-model and fine-tuning workflows. It currently
documents Python 3.8, DeepLabCut 2.2.3, and TensorFlow below 2.11, so runtime compatibility
would need checking separately from our existing environment.

The January preprint reports an earlier 19,500-frame dataset; keep the versions distinct.
PubMed records online publication on July 4, 2026, with a November 2026 issue date.

- [Journal abstract and dates](https://pubmed.ncbi.nlm.nih.gov/42401399/)
- [Code and model workflow](https://github.com/Valyriverse/Pupil-DLC)
- [Earlier preprint](https://www.biorxiv.org/content/10.64898/2026.01.18.700183v1)

## Architecture and training ideas for later

RITnet combines U-Net and DenseNet and uses cross-entropy, generalized Dice,
boundary-aware, and surface losses. These provide a concrete published training
comparison for boundary errors rather than an ad hoc shape penalty. Its demonstrated
benchmark is human OpenEDS eye segmentation, not our mouse setup, and it does not
guarantee elliptical predictions. [Paper](https://arxiv.org/html/1910.00694v1)

EllSeg learns full elliptical structures; CondSeg predicts ellipse parameters and an
eye-region mask, with a differentiable visibility-conditioned segmentation objective.
These are relevant ways to learn shape and occlusion jointly rather than fit a flawed
predicted contour afterward. Their human-eye benchmarks do not establish transfer to
our mice; CondSeg also requires eye-region supervision. Usable CondSeg code/weights
were not established in this review.
[EllSeg](https://arxiv.org/abs/2007.09600),
[CondSeg](https://arxiv.org/html/2408.17231v1).

## Further evaluation options

Use the same representative frames across open eyes, partial closure, small pupils,
reflections, and existing hook failures, including recordings absent from our training.
For the clarified goal, review adapted MEYE raw masks with our existing predictions;
SAM 2 remains untested.
Assess mask IoU/Dice, boundary errors, detached false-positive regions, missed pupil
regions, catastrophic failures, and fraction of usable frames before any cleanup.
Axis errors can be a subsequent downstream measure. Keep visible
boundary labels separate from any inferred hidden full-pupil boundary. Match each
external model's documented preprocessing and map outputs to common input coordinates;
leave our checkpoint's 148 x 148 contract unchanged. No model has been selected.
