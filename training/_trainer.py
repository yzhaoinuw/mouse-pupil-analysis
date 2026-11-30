# -*- coding: utf-8 -*-
"""Train or fine-tune the pupil-segmentation UNet.

Run this script with terminal arguments for a command-line workflow, or run it
without arguments to use the editable configuration block at the bottom.
Importing the module is side-effect free.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from mouse_pupil_analysis.augmentation import SegmentationDataset, paired_image_mask_paths
from mouse_pupil_analysis.pupil_predictions import load_unet_checkpoint
from mouse_pupil_analysis.unet import UNet

from . import prepare_splits as data_splits
from ._geometry import GEOMETRY_LOSS_WEIGHT, GeometryUNet, circle_regression_loss

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LABELED_FRAMES_DIR = PROJECT_ROOT / "labeled_frames"

SIZE_BIN_NAMES = ("tiny", "medium", "large")
DEVICE_CHOICES = ("auto", "cuda", "mps", "cpu")
SELECTION_METRICS = ("balanced_iou", "macro_iou")
SCHEDULER_METRICS = ("val_loss", "balanced_iou", "macro_iou")


def resolve_device(preference: str = "auto") -> torch.device:
    """Select the training device, preferring CUDA, then Apple MPS, then CPU.

    Apple silicon runs this model several times faster on MPS than on CPU. Its
    kernels are not bit-identical to the CPU ones, so a run reproduced on a
    different device matches closely rather than exactly; pass an explicit
    device when a run has to be repeated precisely.
    """
    if preference != "auto":
        return torch.device(preference)
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass(frozen=True)
class TrainingConfig:
    """Editable settings for one fresh-training or fine-tuning run."""

    labeled_frames_dir: Path = LABELED_FRAMES_DIR
    checkpoint_dir: Path | None = None
    finetune_checkpoint: Path | None = None
    split_manifest: Path | None = None
    fold: int | None = None
    train_all_labeled_frames: bool = False
    training_config_path: Path | None = None
    lr_milestones: tuple[int, ...] = ()
    prediction_threshold: float = 0.5
    use_attention: bool = True
    loss: str = "bce"
    batch_size: int = 8
    scratch_learning_rate: float = 1e-3
    finetune_learning_rate: float = 1e-4
    max_epochs: int = 200
    early_stopping_patience: int = 40
    scheduler_patience: int = 8
    min_improvement: float = 1e-4
    # Floored at 0.50 deliberately. Measured over the 24 grouped-fold checkpoints of
    # 2026-08-16: on the folds the model handles, the optimum never falls below 0.50 and
    # allowing lower gains exactly 0.0000 in 10 of 12 runs. Only the failing folds want
    # lower, where a low threshold over-predicts to scrape back IoU on a bad mask -- a
    # symptom to surface, not a calibration to adopt. A shipping calibration aimed at
    # diameter bias rather than IoU is a separate question and may legitimately go lower.
    threshold_candidates: tuple[float, ...] = (
        0.50,
        0.55,
        0.60,
        0.65,
        0.70,
        0.75,
        0.80,
        0.85,
        0.90,
    )
    tiny_max_diameter: float = 15.0
    large_min_diameter: float = 80.0
    low_circularity_cutoff: float = 0.45
    # ``balanced_iou`` averages the represented size bins equally. Under grouped folds a bin
    # can hold one or two images, so a single noisy image swings a third of the metric;
    # ``macro_iou`` averages over images instead and is what the first grouped sweep showed
    # to be the stabler selection signal. See reports/2026-08-16-selection-metric-repair.md.
    selection_metric: str = "macro_iou"
    # The learning-rate plateau signal. Driving it from a size-bin IoU let one spiking epoch
    # define the high-water mark and decay the rate to its floor while the model was still
    # improving; validation loss is the quantity the gradient actually descends.
    scheduler_metric: str = "val_loss"
    # Threshold used for the per-epoch selection comparison only. ``None`` restores the old
    # behaviour of selecting on the best of ``threshold_candidates``, which makes each epoch's
    # score a maximum over several draws before the epoch maximum is taken on top of it. The
    # metadata written for the winning epoch is always fully calibrated either way.
    selection_threshold: float | None = 0.5
    console_interval: int = 10
    seed: int = 0
    device: str = "auto"
    edge_obstruction_probability: float = 0.0
    rotation_override: tuple[float, float] | None = None
    # Preserve existing Python callers; the user-facing CLI enables this by default.
    geometry_loss: bool = False
    eye_segmentation: bool = False
    eye_loss_weight: float = 1.0
    split_eye_decoder: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.eye_segmentation, bool):
            raise ValueError("eye_segmentation must be true or false.")
        if not isinstance(self.split_eye_decoder, bool):
            raise ValueError("split_eye_decoder must be true or false.")
        if self.split_eye_decoder and not self.eye_segmentation:
            raise ValueError("split_eye_decoder requires eye segmentation.")
        if (
            not isinstance(self.eye_loss_weight, (int, float))
            or isinstance(self.eye_loss_weight, bool)
            or not math.isfinite(self.eye_loss_weight)
            or self.eye_loss_weight <= 0
        ):
            raise ValueError("eye_loss_weight must be finite and positive.")
        if self.eye_segmentation and self.edge_obstruction_probability:
            raise ValueError("Eye segmentation does not support the edge-obstruction experiment.")
        if not isinstance(self.geometry_loss, bool):
            raise ValueError("geometry_loss must be true or false.")
        if self.rotation_override is not None:
            degrees, probability = self.rotation_override
            if not 0 < degrees <= 180 or not 0 <= probability <= 1:
                raise ValueError(
                    "rotation_override needs degrees in (0, 180] and probability in [0, 1]."
                )
            if self.train_all_labeled_frames:
                raise ValueError("The rotation experiment requires validation-backed training.")
        if not 0 <= self.edge_obstruction_probability <= 1:
            raise ValueError("edge_obstruction_probability must be between 0 and 1.")
        if self.edge_obstruction_probability and self.train_all_labeled_frames:
            raise ValueError("The edge obstruction experiment requires validation-backed training.")
        if self.loss not in ("bce", "bce_dice"):
            raise ValueError("loss must be bce or bce_dice.")
        if self.device not in DEVICE_CHOICES:
            raise ValueError(f"device must be one of {', '.join(DEVICE_CHOICES)}.")
        if self.fold is not None and self.split_manifest is None:
            raise ValueError(
                "fold needs split_manifest: only a grouped manifest defines development folds."
            )
        if self.train_all_labeled_frames and (
            self.split_manifest is not None or self.fold is not None
        ):
            raise ValueError("all-labeled training does not use a fold-assignment record or fold.")
        if self.fold is not None and self.fold < 0:
            raise ValueError("fold must be nonnegative.")
        if self.batch_size <= 0 or self.max_epochs <= 0:
            raise ValueError("batch_size and max_epochs must be positive.")
        if self.scratch_learning_rate <= 0 or self.finetune_learning_rate <= 0:
            raise ValueError("Learning rates must be positive.")
        if self.early_stopping_patience <= 0 or self.scheduler_patience < 0:
            raise ValueError(
                "Early-stopping patience must be positive and scheduler patience nonnegative."
            )
        if not self.threshold_candidates or any(
            not 0 < threshold < 1 for threshold in self.threshold_candidates
        ):
            raise ValueError("threshold_candidates must contain probabilities between 0 and 1.")
        if self.selection_metric not in SELECTION_METRICS:
            raise ValueError(f"selection_metric must be one of {', '.join(SELECTION_METRICS)}.")
        if self.scheduler_metric not in SCHEDULER_METRICS:
            raise ValueError(f"scheduler_metric must be one of {', '.join(SCHEDULER_METRICS)}.")
        if self.selection_threshold is not None and not 0 < self.selection_threshold < 1:
            raise ValueError("selection_threshold must be a probability between 0 and 1.")
        if not 0 < self.prediction_threshold < 1:
            raise ValueError("prediction_threshold must be a probability between 0 and 1.")
        if any(epoch <= 0 or epoch >= self.max_epochs for epoch in self.lr_milestones):
            raise ValueError("lr_milestones must fall strictly between 0 and max_epochs.")
        if tuple(sorted(set(self.lr_milestones))) != self.lr_milestones:
            raise ValueError("lr_milestones must be sorted and unique.")
        if self.tiny_max_diameter >= self.large_min_diameter:
            raise ValueError("tiny_max_diameter must be smaller than large_min_diameter.")
        if self.min_improvement < 0:
            raise ValueError("min_improvement cannot be negative.")
        if self.console_interval <= 0:
            raise ValueError("console_interval must be positive.")

    @property
    def data_root(self) -> Path:
        """Return the project directory containing ``labeled_frames/``."""
        return Path(self.labeled_frames_dir).parent


@dataclass(frozen=True)
class ValidationReport:
    """Macro validation results at one candidate prediction threshold."""

    threshold: float
    macro_iou: float
    macro_dice: float
    balanced_iou: float
    size_iou: dict[str, float | None]
    low_circularity_iou: float | None
    eye_iou: float | None = None
    eye_dice: float | None = None
    eye_labeled_images: int = 0


class BCESoftDiceLoss(nn.Module):
    """BCE on all pixels plus mean per-image soft Dice on nonempty targets.

    Empty targets contribute BCE only, including in all-empty batches. Dice uses
    sigmoid probabilities without thresholding, with equal weight per positive
    image rather than pooling foreground across the batch. Both terms have weight 1.
    """

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = nn.functional.binary_cross_entropy_with_logits(logits, targets)
        probabilities = torch.sigmoid(logits).flatten(1)
        targets = targets.flatten(1)
        area = targets.sum(dim=1)
        intersection = (probabilities * targets).sum(dim=1)
        dice = (2 * intersection + 1e-6) / (probabilities.sum(dim=1) + area + 1e-6)
        nonempty = (area > 0).to(dice.dtype)
        dice_loss = ((1 - dice) * nonempty).sum() / nonempty.sum().clamp_min(1)
        return bce + dice_loss


class JointSegmentationLoss(nn.Module):
    """Independent pupil/eye losses; an all-negative sentinel denotes an unknown eye."""

    def __init__(self, pupil_loss: nn.Module, eye_weight: float):
        super().__init__()
        self.pupil_loss = pupil_loss
        self.eye_weight = eye_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        pupil, eye, _ = self.components(logits, targets)
        return pupil + self.eye_weight * eye

    def components(self, logits: torch.Tensor, targets: torch.Tensor):
        """Expose task means so validation can aggregate each labeled population."""
        if logits.shape != targets.shape or logits.shape[1] != 2:
            raise ValueError("Joint segmentation requires aligned [pupil, eye] channels.")
        pupil = self.pupil_loss(logits[:, :1], targets[:, :1])
        known = (targets[:, 1] >= 0).flatten(1).all(dim=1)
        if not known.any():
            return pupil, logits[:, 1].sum() * 0, 0
        eye = self.pupil_loss(logits[known, 1:2], targets[known, 1:2])
        return pupil, eye, int(known.sum())


def make_criterion(config: TrainingConfig) -> nn.Module:
    """Construct the configured training/validation loss; BCE remains the default."""
    base = BCESoftDiceLoss() if config.loss == "bce_dice" else nn.BCEWithLogitsLoss()
    return JointSegmentationLoss(base, config.eye_loss_weight) if config.eye_segmentation else base


def make_split_datasets(
    config: TrainingConfig,
) -> tuple[SegmentationDataset, SegmentationDataset]:
    """Return the ``(train, validation)`` datasets this run's configuration selects.

    Both datasets come from the grouped manifest and no session spans the boundary.
    ``run_cross_validation.py`` supplies a fold; the ordinary training workflow supplies no fold and
    therefore uses the manifest's validation session.
    """
    if config.split_manifest is None:
        raise ValueError("Validation-backed training requires a fold-assignment record.")
    manifest = data_splits.load_manifest(config.split_manifest)
    if config.fold is None:
        train, validation = data_splits.validation_holdout_paths(manifest, config.data_root)
        if not validation[0]:
            raise ValueError(
                "The manifest has no validation session. Add one with training/prepare_splits.py, "
                "or run CV and train the generated all-labeled configuration."
            )
    else:
        train, validation = data_splits.fold_paths(manifest, config.fold, config.data_root)
    options = {"segment_eye": True} if config.eye_segmentation else {}
    return (
        SegmentationDataset(train[0], train[1], augment=True, **options),
        SegmentationDataset(validation[0], validation[1], augment=False, **options),
    )


def make_all_labeled_dataset(config: TrainingConfig) -> SegmentationDataset:
    """Return every valid image/mask pair beneath ``labeled_frames/``.

    This is the trusted production-training path selected by a CV-generated training
    configuration. It intentionally does not read ``training_data_split.json``.
    """
    image_paths: list[Path] = []
    mask_paths: list[Path] = []
    labeled_frames_dir = Path(config.labeled_frames_dir)
    for session_dir in sorted(path for path in labeled_frames_dir.iterdir() if path.is_dir()):
        images_dir = session_dir / "images"
        masks_dir = session_dir / "masks"
        if images_dir.is_dir() and masks_dir.is_dir():
            images, masks = paired_image_mask_paths(images_dir, masks_dir)
            image_paths.extend(images)
            mask_paths.extend(masks)
    if not image_paths:
        raise FileNotFoundError(f"No paired images and masks found under {labeled_frames_dir}.")
    options = {"segment_eye": True} if config.eye_segmentation else {}
    return SegmentationDataset(image_paths, mask_paths, augment=True, **options)


def _check_eye_training(config: TrainingConfig, dataset) -> None:
    if config.eye_segmentation and hasattr(dataset, "eye_mask_paths"):
        count = sum(path.is_file() for path in dataset.eye_mask_paths)
        if not count:
            raise ValueError(
                "The training split has no reviewed eye masks. Import eye labels "
                "from training sessions before enabling --eye-segmentation."
            )
        print(f"Reviewed eye targets in training: {count}/{len(dataset)} (others ignored).")


def split_description(config: TrainingConfig) -> str:
    """Return a one-line description of the fold assignment a run used."""
    if config.train_all_labeled_frames:
        return f"all labeled sessions under {Path(config.labeled_frames_dir).name}/ (fold assignments ignored)"
    if config.split_manifest is None:
        raise ValueError("Validation-backed training requires a fold-assignment record.")
    manifest = data_splits.load_manifest(config.split_manifest)
    name = Path(config.split_manifest).name
    if config.fold is None:
        validation = data_splits.validation_holdout_sessions(manifest)
        test_gate = data_splits.holdout_sessions(manifest)
        suffix = (
            f"; outer test holdout excluded: {', '.join(sorted(test_gate))}" if test_gate else ""
        )
        if validation:
            return (
                f"{name} validation holdout: {len(validation)} session(s): "
                f"{', '.join(sorted(validation))}{suffix}"
            )
        return f"{name} all development sessions, no validation session{suffix}"
    held_out = data_splits.fold_sessions(manifest, config.fold)
    gate = data_splits.holdout_sessions(manifest)
    suffix = f", gate sessions excluded entirely: {', '.join(sorted(gate))}" if gate else ""
    return (
        f"{name} fold {config.fold}/{manifest['n_folds']}, "
        f"holding out {len(held_out)} session(s): {', '.join(sorted(held_out))}{suffix}"
    )


def size_bin_labels(
    diameters: np.ndarray,
    tiny_max_diameter: float,
    large_min_diameter: float,
) -> np.ndarray:
    """Assign model-space target diameters to tiny, medium, or large bins."""
    diameters = np.asarray(diameters, dtype=float)
    if tiny_max_diameter >= large_min_diameter:
        raise ValueError("tiny_max_diameter must be smaller than large_min_diameter.")
    return np.select(
        [diameters <= tiny_max_diameter, diameters >= large_min_diameter],
        ["tiny", "large"],
        default="medium",
    )


def per_image_overlap_scores(
    probabilities: torch.Tensor,
    targets: torch.Tensor,
    threshold: float,
    epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-image IoU and Dice instead of a batch-area-weighted score."""
    predictions = probabilities > threshold
    targets = targets > 0.5
    dimensions = tuple(range(1, predictions.ndim))
    intersection = (predictions & targets).sum(dim=dimensions).float()
    predicted_area = predictions.sum(dim=dimensions).float()
    target_area = targets.sum(dim=dimensions).float()
    union = predicted_area + target_area - intersection
    iou = torch.where(union > 0, intersection / (union + epsilon), torch.ones_like(union))
    denominator = predicted_area + target_area
    dice = torch.where(
        denominator > 0,
        2.0 * intersection / (denominator + epsilon),
        torch.ones_like(denominator),
    )
    return iou, dice


def _target_diameters(targets: torch.Tensor) -> np.ndarray:
    dimensions = tuple(range(1, targets.ndim))
    areas = (targets > 0.5).sum(dim=dimensions).cpu().numpy().astype(float)
    return np.sqrt(4.0 * areas / math.pi)


def _low_circularity_targets(targets: torch.Tensor, cutoff: float) -> np.ndarray:
    low_circularity = []
    for target in (targets > 0.5).cpu().numpy():
        mask = np.asarray(target).squeeze().astype(np.uint8)
        area = int(mask.sum())
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        perimeter = sum(cv2.arcLength(contour, closed=True) for contour in contours)
        circularity = 0.0 if area == 0 or perimeter <= 0 else 4.0 * math.pi * area / perimeter**2
        low_circularity.append(circularity < cutoff)
    return np.asarray(low_circularity, dtype=bool)


def evaluate_thresholds(
    probabilities: torch.Tensor,
    targets: torch.Tensor,
    thresholds: tuple[float, ...],
    tiny_max_diameter: float,
    large_min_diameter: float,
    low_circularity_cutoff: float,
    metric: str = "macro_iou",
) -> ValidationReport:
    """Score every candidate threshold and return the one maximising ``metric``.

    With a single candidate this is a plain evaluation at that threshold, which is how the
    per-epoch selection comparison uses it.
    """
    if not thresholds:
        raise ValueError("At least one threshold candidate is required.")
    if metric not in SELECTION_METRICS:
        raise ValueError(f"metric must be one of {', '.join(SELECTION_METRICS)}.")
    eye_iou = eye_dice = None
    eye_count = 0
    if probabilities.shape[1] == 2 and targets.shape[1] == 2:
        known = (targets[:, 1] >= 0).flatten(1).all(dim=1)
        eye_count = int(known.sum())
        if eye_count:
            eye_scores = per_image_overlap_scores(
                probabilities[known, 1:2], targets[known, 1:2], 0.5
            )
            eye_iou, eye_dice = (float(score.mean()) for score in eye_scores)
    # Model selection and pupil threshold calibration keep their original meaning.
    probabilities, targets = probabilities[:, :1], targets[:, :1]
    diameters = _target_diameters(targets)
    size_labels = size_bin_labels(diameters, tiny_max_diameter, large_min_diameter)
    low_circularity = _low_circularity_targets(targets, low_circularity_cutoff)
    reports = []

    for threshold in thresholds:
        iou, dice = per_image_overlap_scores(probabilities, targets, threshold)
        iou_values = iou.cpu().numpy()
        size_iou: dict[str, float | None] = {}
        represented_bin_scores = []
        for label in SIZE_BIN_NAMES:
            selected = size_labels == label
            score = float(iou_values[selected].mean()) if selected.any() else None
            size_iou[label] = score
            if score is not None:
                represented_bin_scores.append(score)

        low_circularity_iou = (
            float(iou_values[low_circularity].mean()) if low_circularity.any() else None
        )
        reports.append(
            ValidationReport(
                threshold=float(threshold),
                macro_iou=float(iou.mean()),
                macro_dice=float(dice.mean()),
                balanced_iou=float(np.mean(represented_bin_scores)),
                size_iou=size_iou,
                low_circularity_iou=low_circularity_iou,
                eye_iou=eye_iou,
                eye_dice=eye_dice,
                eye_labeled_images=eye_count,
            )
        )

    return max(
        reports,
        key=lambda report: (
            getattr(report, metric),
            report.macro_iou,
            -abs(report.threshold - 0.7),
        ),
    )


def _metric_text(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def _jsonable_config(config: TrainingConfig) -> dict[str, object]:
    values = asdict(config)
    for key in (
        "labeled_frames_dir",
        "checkpoint_dir",
        "finetune_checkpoint",
        "split_manifest",
        "training_config_path",
    ):
        value = values[key]
        values[key] = None if value is None else str(value)
    return values


def file_sha256(path: Path) -> str:
    """Return a stable fingerprint for a manifest, checkpoint, or other run input."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def training_mode(config: TrainingConfig) -> str:
    """Return ``fine_tune`` or ``scratch`` for the configured run."""
    return "fine_tune" if config.finetune_checkpoint is not None else "scratch"


def initial_learning_rate(config: TrainingConfig) -> float:
    """Return the learning rate the run starts from, selected by training mode."""
    return (
        config.finetune_learning_rate
        if config.finetune_checkpoint is not None
        else config.scratch_learning_rate
    )


def _geometry_config(config: TrainingConfig, geometry_head: bool | None) -> TrainingConfig:
    """Honor the original experiment keyword as an override of the new setting."""
    return config if geometry_head is None else replace(config, geometry_loss=geometry_head)


def _build_training_model(config: TrainingConfig, device: torch.device) -> UNet:
    """Reuse compatible weights when changing the segmentation or geometry heads."""
    model_type = GeometryUNet if config.geometry_loss else UNet
    channels = 2 if config.eye_segmentation else 1
    decoder_options = {"out_channels": channels, "split_eye_decoder": config.split_eye_decoder}
    if config.finetune_checkpoint is None:
        return model_type(use_attention=config.use_attention, **decoder_options).to(device)

    previous = load_unet_checkpoint(Path(config.finetune_checkpoint), device)
    previous_split = previous.eye_conv2 is not None
    if (
        isinstance(previous, GeometryUNet) == config.geometry_loss
        and previous.outc.out_channels == channels
        and previous_split == config.split_eye_decoder
    ):
        return previous
    model = model_type(use_attention=previous.use_attention, **decoder_options).to(device)
    weights = previous.state_dict()
    if previous.outc.out_channels != channels:
        adapted = model.state_dict()
        for key in ("outc.weight", "outc.bias"):
            adapted[key][0] = weights[key][0]
            weights[key] = adapted[key]
    if config.split_eye_decoder and not previous_split:
        weights.update(
            {f"eye_{key}": value for key, value in weights.items() if key.startswith("conv2.")}
        )
    elif previous_split and not config.split_eye_decoder:
        weights = {key: value for key, value in weights.items() if not key.startswith("eye_conv2.")}
    if config.geometry_loss:
        missing, unexpected = model.load_state_dict(weights, strict=False)
        if unexpected or any(not key.startswith("geometry_head.") for key in missing):
            raise ValueError("Checkpoint has incompatible segmentation weights.")
    else:
        # Do not ship an unsupervised geometry head that could steer inference.
        model.load_state_dict(
            {key: value for key, value in weights.items() if not key.startswith("geometry_head.")}
        )
    return model


def run_header(
    config: TrainingConfig,
    training_examples: int,
    device: torch.device | None = None,
) -> dict[str, object]:
    """Return the config plus the run facts checkpoint packaging needs.

    ``training/package_checkpoint.py`` reads these fields, so a packaged
    checkpoint can be rebuilt from its run folder instead of hand-assembled.
    The resolved device is recorded because MPS, CUDA, and CPU kernels do not
    produce bit-identical results.
    """
    return _jsonable_config(config) | {
        "training_examples": training_examples,
        "training_mode": training_mode(config),
        "device_used": None if device is None else device.type,
        "geometry_head": config.geometry_loss,
        "geometry_loss_weight": GEOMETRY_LOSS_WEIGHT if config.geometry_loss else 0.0,
        "segmentation_channels": ["pupil", "eye"] if config.eye_segmentation else ["pupil"],
        "eye_prediction_threshold": 0.5 if config.eye_segmentation else None,
    }


def _default_checkpoint_dir(config: TrainingConfig) -> Path:
    """Return a collision-safe default directory for one training run."""
    run_kind = "ft" if config.finetune_checkpoint is not None else "scratch"
    learning_rate = initial_learning_rate(config)
    learning_rate_text = (
        f"{learning_rate:.0e}".replace("e-0", "e-").replace("e+0", "e").replace("e+", "e")
    )
    name = f"{run_kind}_natural_lr{learning_rate_text}_s{config.seed}"
    if config.fold is not None:
        name = f"{name}_f{config.fold}"
    elif config.train_all_labeled_frames:
        name = f"{name}_all_data"
    candidate = config.data_root / "checkpoints_exp" / name
    index = 2
    while candidate.exists():
        candidate = config.data_root / "checkpoints_exp" / f"{name}_{index}"
        index += 1
    return candidate


def _prepare_run_dir(config: TrainingConfig) -> Path:
    """Create the requested empty output directory for one run."""
    run_dir = (
        Path(config.checkpoint_dir)
        if config.checkpoint_dir is not None
        else _default_checkpoint_dir(config)
    )
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(
            f"Training checkpoint_dir is not empty: {run_dir}. Choose an empty directory."
        )
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _write_metadata(
    path: Path,
    config: TrainingConfig,
    report: ValidationReport,
    epoch: int,
    learning_rate: float,
    training_examples: int,
    split: str | None = None,
) -> None:
    payload = {
        "run_name": path.parent.name,
        "training_mode": training_mode(config),
        "training_examples": training_examples,
        "split": split,
        "prediction_threshold": report.threshold,
        "best_epoch": epoch,
        "balanced_iou": report.balanced_iou,
        "macro_iou": report.macro_iou,
        "macro_dice": report.macro_dice,
        "size_iou": report.size_iou,
        "low_circularity_iou": report.low_circularity_iou,
        "eye_iou": report.eye_iou,
        "eye_dice": report.eye_dice,
        "eye_labeled_images": report.eye_labeled_images,
        "eye_prediction_threshold": 0.5 if config.eye_segmentation else None,
        "learning_rate": learning_rate,
        "segmentation_channels": ["pupil", "eye"] if config.eye_segmentation else ["pupil"],
        "config": _jsonable_config(config),
        "geometry_head": config.geometry_loss,
        "geometry_loss_weight": GEOMETRY_LOSS_WEIGHT if config.geometry_loss else 0.0,
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _collect_validation(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, torch.Tensor, torch.Tensor]:
    model.eval()
    total_loss = 0.0
    total_images = 0
    total_eye_loss = 0.0
    total_eye_images = 0
    probability_batches = []
    target_batches = []
    with torch.no_grad():
        for images, masks in val_loader:
            images, masks = images.to(device), masks.to(device)
            logits = model(images)
            batch_size = len(images)
            if isinstance(criterion, JointSegmentationLoss):
                pupil_loss, eye_loss, eye_count = criterion.components(logits, masks)
                total_loss += pupil_loss.item() * batch_size
                total_eye_loss += eye_loss.item() * eye_count
                total_eye_images += eye_count
            else:
                total_loss += criterion(logits, masks).item() * batch_size
            total_images += batch_size
            probability_batches.append(torch.sigmoid(logits).cpu())
            target_batches.append(masks.cpu())
    return (
        total_loss / total_images
        + (criterion.eye_weight * total_eye_loss / total_eye_images if total_eye_images else 0.0),
        torch.cat(probability_batches),
        torch.cat(target_batches),
    )


def evaluate_checkpoint(
    checkpoint_path: Path,
    config: TrainingConfig,
) -> tuple[float, ValidationReport]:
    """Evaluate one checkpoint with the same calibrated validation used in training."""
    _, val_dataset = make_split_datasets(config)
    device = resolve_device(config.device)
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        pin_memory=device.type == "cuda",
    )
    model = load_unet_checkpoint(Path(checkpoint_path), device)
    val_loss, probabilities, targets = _collect_validation(
        model,
        val_loader,
        make_criterion(config),
        device,
    )
    report = evaluate_thresholds(
        probabilities,
        targets,
        config.threshold_candidates,
        config.tiny_max_diameter,
        config.large_min_diameter,
        config.low_circularity_cutoff,
        config.selection_metric,
    )
    return val_loss, report


def run_all_labeled_training(config: TrainingConfig, *, geometry_head: bool | None = None) -> Path:
    """Train every labeled session with a CV-generated fixed configuration."""
    if not config.train_all_labeled_frames:
        raise ValueError("run_all_labeled_training needs train_all_labeled_frames=True.")
    config = _geometry_config(config, geometry_head)
    geometry_head = config.geometry_loss

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)

    train_dataset = make_all_labeled_dataset(config)
    _check_eye_training(config, train_dataset)
    split = split_description(config)
    print(f"Fold assignment: {split}")

    device = resolve_device(config.device)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        pin_memory=device.type == "cuda",
    )
    learning_rate = initial_learning_rate(config)
    model = _build_training_model(config, device)
    config = replace(config, use_attention=model.use_attention)

    run_dir = _prepare_run_dir(config)
    checkpoint_path = run_dir / "all_data.pth"
    metadata_path = run_dir / "all_data.json"
    log_path = run_dir / "train.log"
    print(f"Run directory: {run_dir}")
    print(f"Device: {device.type}")

    criterion = make_criterion(config)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    milestones = config.lr_milestones
    scheduler = (
        optim.lr_scheduler.MultiStepLR(optimizer, milestones=list(milestones), gamma=0.5)
        if milestones
        else None
    )
    with log_path.open("w", encoding="utf-8", buffering=1) as log_file:
        header = run_header(config, len(train_dataset), device) | {
            "workflow": "all_labeled_training",
            "prediction_threshold": config.prediction_threshold,
            "lr_milestones": milestones,
        }
        if geometry_head:
            header["geometry_loss_weight"] = GEOMETRY_LOSS_WEIGHT
        log_file.write(json.dumps(header, sort_keys=True) + "\n")
        for epoch in range(1, config.max_epochs + 1):
            model.train()
            total_loss = 0.0
            total_images = 0
            for images, masks in train_loader:
                images, masks = images.to(device), masks.to(device)
                optimizer.zero_grad(set_to_none=True)
                if geometry_head:
                    logits, circles = model.forward_with_geometry(images)
                    loss = criterion(logits, masks) + GEOMETRY_LOSS_WEIGHT * circle_regression_loss(
                        circles, masks
                    )
                else:
                    loss = criterion(model(images), masks)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(images)
                total_images += len(images)
            if scheduler is not None:
                scheduler.step()
            train_loss = total_loss / total_images
            current_lr = optimizer.param_groups[0]["lr"]
            log_line = f"Epoch {epoch:03d} | Train Loss: {train_loss:.4f} | LR: {current_lr:g}"
            if epoch == 1 or epoch % config.console_interval == 0 or epoch == config.max_epochs:
                print(log_line)
            log_file.write(log_line + "\n")

    weights = model.state_dict()
    geometry_metadata = {}
    if geometry_head:
        geometry_path = run_dir / "all_data_geometry.pth"
        torch.save(weights, geometry_path)
        geometry_metadata = {
            "geometry_head": True,
            "geometry_loss_weight": GEOMETRY_LOSS_WEIGHT,
            "geometry_checkpoint_sha256": file_sha256(geometry_path),
        }
        weights = {
            key: value for key, value in weights.items() if not key.startswith("geometry_head.")
        }
    torch.save(weights, checkpoint_path)
    payload = {
        "run_name": run_dir.name,
        "workflow": "all_labeled_training",
        "training_mode": training_mode(config),
        "training_examples": len(train_dataset),
        "trained_epochs": config.max_epochs,
        "prediction_threshold": config.prediction_threshold,
        "lr_milestones": list(milestones),
        "split": split,
        "training_config_sha256": (
            file_sha256(config.training_config_path)
            if config.training_config_path is not None
            else None
        ),
        "checkpoint_sha256": file_sha256(checkpoint_path),
        "config": _jsonable_config(config),
        "segmentation_channels": ["pupil", "eye"] if config.eye_segmentation else ["pupil"],
        "eye_prediction_threshold": 0.5 if config.eye_segmentation else None,
        **geometry_metadata,
    }
    metadata_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"All-labeled weights: {checkpoint_path}")
    if geometry_head:
        print(f"Geometry weights: {geometry_path}")
    print(f"Training metadata: {metadata_path}")
    return checkpoint_path


def run_training(config: TrainingConfig, *, geometry_head: bool | None = None) -> Path:
    """Run training and return the stable path holding the best model weights."""
    config = _geometry_config(config, geometry_head)
    geometry_head = config.geometry_loss
    if config.train_all_labeled_frames:
        return run_all_labeled_training(config)

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)

    train_dataset, val_dataset = make_split_datasets(config)
    _check_eye_training(config, train_dataset)
    rotation_transform = None
    if config.rotation_override is not None:
        rotation_transform = train_dataset.affine_pair
        rotation_transform.override_rotation(*config.rotation_override, seed=config.seed)
    obstruction_dataset = None
    if config.edge_obstruction_probability:
        from ._edge_obstruction import EdgeObstructionDataset

        obstruction_dataset = EdgeObstructionDataset(
            train_dataset, config.edge_obstruction_probability, config.seed
        )
        train_dataset = obstruction_dataset
    split = split_description(config)
    print(f"Fold assignment: {split}")

    training_examples = len(train_dataset)

    device = resolve_device(config.device)
    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        pin_memory=pin_memory,
    )

    learning_rate = initial_learning_rate(config)
    model = _build_training_model(config, device)
    config = replace(config, use_attention=model.use_attention)

    run_dir = _prepare_run_dir(config)
    checkpoint_path = run_dir / "best.pth"
    metadata_path = run_dir / "best.json"
    log_path = run_dir / "train.log"
    print(f"Run directory: {run_dir}")
    print(f"Device: {device.type}")

    criterion = make_criterion(config)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        # Validation loss is minimised; the IoU metrics are maximised.
        mode="min" if config.scheduler_metric == "val_loss" else "max",
        factor=0.5,
        patience=config.scheduler_patience,
        min_lr=learning_rate * 0.5**5,
    )

    best_selection_score = -math.inf
    patience_counter = 0
    with log_path.open("w", encoding="utf-8", buffering=1) as log_file:
        header = run_header(config, training_examples, device)
        if geometry_head:
            header["geometry_loss_weight"] = GEOMETRY_LOSS_WEIGHT
        log_file.write(json.dumps(header, sort_keys=True) + "\n")
        for epoch in range(1, config.max_epochs + 1):
            model.train()
            total_train_loss = 0.0
            total_train_images = 0
            for images, masks in train_loader:
                images, masks = images.to(device), masks.to(device)
                if geometry_head:
                    logits, circles = model.forward_with_geometry(images)
                    loss = criterion(logits, masks) + GEOMETRY_LOSS_WEIGHT * circle_regression_loss(
                        circles, masks
                    )
                else:
                    loss = criterion(model(images), masks)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_train_loss += loss.item() * len(images)
                total_train_images += len(images)

            train_loss = total_train_loss / total_train_images
            val_loss, probabilities, targets = _collect_validation(
                model,
                val_loader,
                criterion,
                device,
            )
            report = evaluate_thresholds(
                probabilities,
                targets,
                config.threshold_candidates,
                config.tiny_max_diameter,
                config.large_min_diameter,
                config.low_circularity_cutoff,
                config.selection_metric,
            )
            # The reported threshold is calibrated over every candidate, but selecting on that
            # maximum makes each epoch's score a max over several draws, and the epoch maximum is
            # then taken on top of it. Compare epochs at one fixed threshold instead.
            selection_report = (
                report
                if config.selection_threshold is None
                else evaluate_thresholds(
                    probabilities,
                    targets,
                    (config.selection_threshold,),
                    config.tiny_max_diameter,
                    config.large_min_diameter,
                    config.low_circularity_cutoff,
                    config.selection_metric,
                )
            )
            selection_score = getattr(selection_report, config.selection_metric)
            scheduler.step(
                val_loss
                if config.scheduler_metric == "val_loss"
                else getattr(report, config.scheduler_metric)
            )
            current_lr = optimizer.param_groups[0]["lr"]

            log_line = (
                f"Epoch {epoch:03d} | Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | Macro Dice: {report.macro_dice:.4f} | "
                f"Macro IoU: {report.macro_iou:.4f} | Balanced IoU: {report.balanced_iou:.4f} | "
                f"Threshold: {report.threshold:.2f} | Tiny: {_metric_text(report.size_iou['tiny'])} | "
                f"Medium: {_metric_text(report.size_iou['medium'])} | "
                f"Large: {_metric_text(report.size_iou['large'])} | "
                f"Low-circularity: {_metric_text(report.low_circularity_iou)} | LR: {current_lr:g}"
            )
            show_epoch = epoch == 1 or epoch % config.console_interval == 0
            if show_epoch:
                print(log_line)
            log_file.write(log_line + "\n")

            improved = selection_score > best_selection_score + config.min_improvement
            if improved:
                best_selection_score = selection_score
                patience_counter = 0
                torch.save(model.state_dict(), checkpoint_path)
                _write_metadata(
                    metadata_path,
                    config,
                    report,
                    epoch,
                    current_lr,
                    training_examples,
                    split,
                )
                if show_epoch:
                    print("Best model updated.")
            else:
                patience_counter += 1
                if show_epoch:
                    print(
                        f"Patience: {patience_counter}/{config.early_stopping_patience} "
                        f"(best {config.selection_metric} {best_selection_score:.4f})"
                    )
                if patience_counter >= config.early_stopping_patience:
                    print("Early stopping triggered; the best checkpoint remains saved.")
                    break

    if obstruction_dataset is not None:
        (run_dir / "edge_obstruction_stats.json").write_text(
            json.dumps(obstruction_dataset.stats(), indent=2) + "\n", encoding="utf-8"
        )
    if rotation_transform is not None:
        rotation_stats = {
            "draws": rotation_transform.rotation_draws,
            "applied": rotation_transform.rotations_applied,
            "max_abs_degrees": rotation_transform.max_abs_rotation,
        }
        (run_dir / "rotation_stats.json").write_text(
            json.dumps(rotation_stats, indent=2) + "\n", encoding="utf-8"
        )

    # The calibrated threshold landing on the grid edge means the optimum is somewhere
    # outside it. At the low edge that reflects the image-weighted majority of the
    # validation set wanting more pixels predicted -- which says nothing about the minority.
    # Measured on 2026-08-16 fold 1: the threshold sat on the floor because the 32-image
    # session under-predicted (0.72x the labeled area), while the two sessions that
    # actually failed were over-predicting by 4.8x and 7.8x and needed the opposite. One
    # global threshold cannot serve sessions whose errors point in different directions.
    calibrated = json.loads(metadata_path.read_text(encoding="utf-8"))["prediction_threshold"]
    low, high = min(config.threshold_candidates), max(config.threshold_candidates)
    if calibrated == low:
        print(
            f"WARNING: calibrated threshold {calibrated:.2f} is the lowest candidate, so this "
            "run wanted to go lower still. That is driven by whichever sessions supply the most "
            "validation images, and can coexist with severe over-segmentation elsewhere. Check "
            "the per-session scores, and the predicted-to-labeled area ratio, before trusting "
            "this checkpoint."
        )
    elif calibrated == high:
        print(
            f"WARNING: calibrated threshold {calibrated:.2f} is the highest candidate, so the "
            f"calibration is censored by the fixed grid at {calibrated:.2f}."
        )

    print(f"Training log: {log_path}")
    print(f"Threshold and validation metadata: {metadata_path}")
    return checkpoint_path
