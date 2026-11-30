# -*- coding: utf-8 -*-
"""Generate pupil-segmentation predictions from PNG images.

The public functions in this module can be imported by another workflow or run
directly using the editable configuration at the bottom of the file.
"""

import json
import logging
import math
import os
import re
import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader
from tqdm import tqdm

from mouse_pupil_analysis.extract_frames import ExtractedFrame
from mouse_pupil_analysis.geometry import GeometryUNet, select_circle_components
from mouse_pupil_analysis.preprocessing import (
    MODEL_IMAGE_SIZE,
    InferenceDataset,
    model_to_input_length,
    resize_scale,
    resize_with_pad,
)
from mouse_pupil_analysis.unet import UNet

logger = logging.getLogger(__name__)

_IOU_RE = re.compile(r"iou=(0\.\d+)")
_THRESHOLD_RE = re.compile(r"(?:pred_)?thresh(?:old)?=(0(?:\.\d+)?|1(?:\.0+)?)")
_NUMERIC_SUFFIX_RE = re.compile(r"(\d+)$")
_CENTER_MARKER_OPACITY = 0.35
_CENTER_MARKER_RADIUS = 3
DEFAULT_PREDICTION_THRESHOLD = 0.7

# A binary mask gives pupil area; the reported diameter is that of the circle with
# the same area, so diameter = sqrt(4 / pi * area).
_EQUIVALENT_CIRCLE_FACTOR = 4.0 / math.pi


def select_central_component(
    probability_map: np.ndarray,
    binary_mask: np.ndarray,
) -> np.ndarray:
    """Select one confidence-weighted, centre-favoured foreground component.

    This is deliberately a soft spatial prior, not a shape gate: an eyelid-occluded
    pupil may be crescent-shaped. Component area saturates quickly so a large distant
    artifact cannot automatically beat a compact, central pupil.
    """
    probabilities = np.asarray(probability_map, dtype=np.float32).squeeze()
    mask = np.asarray(binary_mask, dtype=bool).squeeze()
    if probabilities.ndim != 2 or mask.ndim != 2 or probabilities.shape != mask.shape:
        raise ValueError("Probability map and binary mask must be matching two-dimensional arrays.")

    component_count, labels, stats, centers = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8),
        connectivity=8,
    )
    if component_count <= 2:
        return mask

    height, width = mask.shape
    image_center_x = (width - 1) / 2
    image_center_y = (height - 1) / 2
    max_center_distance = math.hypot(image_center_x, image_center_y)
    best_label = 0
    best_score = -math.inf
    for label in range(1, component_count):
        component = labels == label
        area = int(stats[label, cv2.CC_STAT_AREA])
        center_x, center_y = centers[label]
        distance = math.hypot(center_x - image_center_x, center_y - image_center_y)
        centrality = max(0.0, 1.0 - distance / max_center_distance)
        confidence = float(probabilities[component].mean())
        area_support = 1.0 - math.exp(-area / 64.0)
        score = confidence * area_support * (0.5 + centrality)
        if score > best_score:
            best_score = score
            best_label = label
    return labels == best_label


def default_num_workers() -> int:
    """Cap dataloader workers at the historical default without oversubscribing."""
    return min(4, os.cpu_count() or 1)


@dataclass(frozen=True)
class PupilPrediction:
    """One transient model prediction and its frame metadata."""

    frame: ExtractedFrame
    probability_map: np.ndarray
    binary_mask: np.ndarray
    estimated_pupil_diameter: float
    original_size: tuple[int, int]
    geometry_circle: tuple[float, float, float] | None = None
    measure_all_components: bool = False
    eye_probability_map: np.ndarray | None = None
    eye_binary_mask: np.ndarray | None = None

    @property
    def eye_area_model_pixels(self) -> int | None:
        return None if self.eye_binary_mask is None else int(self.eye_binary_mask.sum())

    @property
    def eye_area_input_pixels(self) -> float | None:
        if self.eye_binary_mask is None:
            return None
        scale = model_to_input_length(1.0, *self.original_size)
        return float(self.eye_binary_mask.sum() * scale**2)

    @property
    def image_name(self) -> str:
        return self.frame.image_path.name

    @property
    def pupil_diameter_input_pixels(self) -> float:
        """Equivalent-circle diameter expressed in *input-image* pixels.

        ``estimated_pupil_diameter`` is measured in the 148 x 148 model image, whose
        scale depends on the input frame's dimensions. This property inverts the
        resize-and-pad geometry to restore the scale of the image that was supplied.

        The unit is the supplied image, not necessarily the source video. Frames
        extracted from a video are full source frames, so the two coincide. Frames
        passed through ``image_dir`` are whatever the caller prepared: if they were
        already cropped or resized to 148 x 148, this equals
        ``estimated_pupil_diameter``.

        Pixels are still not physically calibrated. Comparing across recordings is
        only meaningful when their optics and working distance match, or after
        applying a per-recording scale factor this package does not infer.
        """
        width, height = self.original_size
        return model_to_input_length(self.estimated_pupil_diameter, width, height)


def find_default_checkpoint() -> Path:
    """Return the packaged checkpoint with the highest IoU in its filename."""
    checkpoint_dir = resources.files("mouse_pupil_analysis") / "checkpoints"
    best: tuple[float, str] | None = None
    for entry in checkpoint_dir.iterdir():
        if not entry.name.endswith(".pth"):
            continue
        match = _IOU_RE.search(entry.name)
        if not match:
            continue
        iou = float(match.group(1))
        if best is None or iou > best[0]:
            best = (iou, entry.name)

    if best is None:
        raise FileNotFoundError("No packaged checkpoints found.")

    # torch.load needs a real filesystem path. Resolving it here, rather than inside
    # a resources.as_file() block, avoids handing back a path whose temporary file
    # has already been cleaned up.
    checkpoint = checkpoint_dir / best[1]
    if not hasattr(checkpoint, "__fspath__"):
        raise RuntimeError(
            "The packaged checkpoint is not available as a real file, which happens "
            "when the package is imported from a zipped archive. Install "
            "mouse-pupil-analysis normally, or pass an explicit checkpoint path."
        )
    return Path(checkpoint)


def resolve_prediction_threshold(
    checkpoint_path: Path,
    requested_threshold: float | None = None,
    fallback: float = DEFAULT_PREDICTION_THRESHOLD,
) -> float:
    """Resolve an explicit, calibrated-metadata, filename, or fallback threshold."""
    checkpoint_path = Path(checkpoint_path)
    if requested_threshold is not None:
        threshold = float(requested_threshold)
        if not 0 < threshold < 1:
            raise ValueError("Prediction threshold must be between 0 and 1.")
        return threshold

    metadata_path = checkpoint_path.with_suffix(".json")
    if not metadata_path.is_file() and checkpoint_path.name == "all_data_geometry.pth":
        metadata_path = checkpoint_path.with_name("all_data.json")
    if metadata_path.is_file():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            threshold = float(metadata["prediction_threshold"])
            if not 0 < threshold < 1:
                raise ValueError("calibrated threshold is outside (0, 1)")
            logger.info(
                "Using calibrated prediction threshold %.3g from %s", threshold, metadata_path
            )
            return threshold
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            logger.warning("Ignoring invalid threshold metadata in %s: %s", metadata_path, error)

    match = _THRESHOLD_RE.search(checkpoint_path.name)
    if match:
        threshold = float(match.group(1))
        if 0 < threshold < 1:
            logger.info("Using prediction threshold %.3g from the checkpoint filename", threshold)
            return threshold

    if not 0 < fallback < 1:
        raise ValueError("Fallback prediction threshold must be between 0 and 1.")
    logger.info(
        "Checkpoint has no calibrated threshold metadata; using fallback %.3g",
        fallback,
    )
    return float(fallback)


def __getattr__(name: str):
    """Resolve ``DEFAULT_CHECKPOINT`` on first access rather than at import time."""
    if name == "DEFAULT_CHECKPOINT":
        return find_default_checkpoint()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def load_unet_checkpoint(checkpoint_path: Path, device: torch.device) -> UNet:
    """Load a checkpoint into a matching UNet, in eval mode on ``device``.

    Whether the checkpoint uses spatial attention is read from its own weights
    rather than assumed, so a custom ``--checkpoint`` trained without attention
    loads correctly instead of failing on a state-dict key mismatch.
    """
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if not isinstance(state_dict, dict):
        raise ValueError(
            f"{checkpoint_path} does not contain a state dict. Export the model with "
            "torch.save(model.state_dict(), path)."
        )

    use_attention = any(key.startswith("att.") for key in state_dict)
    has_geometry = any(key.startswith("geometry_head.") for key in state_dict)
    split_eye_decoder = any(key.startswith("eye_conv2.") for key in state_dict)
    model_type = GeometryUNet if has_geometry else UNet
    output_weight = state_dict.get("outc.weight")
    if (
        not isinstance(output_weight, torch.Tensor)
        or output_weight.ndim != 4
        or output_weight.shape[0] not in (1, 2)
    ):
        raise ValueError(
            "Checkpoint is not compatible: expected one pupil channel or [pupil, eye] channels."
        )
    model = model_type(
        use_attention=use_attention,
        out_channels=output_weight.shape[0],
        split_eye_decoder=split_eye_decoder,
    )
    try:
        model.load_state_dict(state_dict)
    except RuntimeError as error:
        raise ValueError(
            f"{checkpoint_path} is not compatible with this UNet architecture. "
            "It may come from a different model version. Original error: "
            f"{error}"
        ) from error

    logger.info("Loaded checkpoint %s (attention: %s).", Path(checkpoint_path).name, use_attention)
    model.to(device)
    model.eval()
    return model


def _numeric_suffix(path: Path) -> tuple[int, str]:
    match = _NUMERIC_SUFFIX_RE.search(path.stem)
    if match:
        return int(match.group(1)), path.name
    return 0, path.name


def frames_from_image_directory(image_dir: Path) -> list[ExtractedFrame]:
    """Build ordered frame metadata for the PNG files in an image directory."""
    image_paths = sorted(Path(image_dir).glob("*.png"), key=_numeric_suffix)
    suffix_matches = [_NUMERIC_SUFFIX_RE.search(path.stem) for path in image_paths]
    if image_paths and all(match is not None for match in suffix_matches):
        suffixes = [int(match.group(1)) for match in suffix_matches if match is not None]
        index_offset = 1 if min(suffixes) >= 1 else 0
        source_frame_indices = [suffix - index_offset for suffix in suffixes]
    else:
        source_frame_indices = list(range(len(image_paths)))

    return [
        ExtractedFrame(
            image_path=image_path,
            source_frame_index=source_frame_indices[index],
            extraction_index=index,
        )
        for index, image_path in enumerate(image_paths)
    ]


def _encode_thresholded_confidence(
    probability_map: np.ndarray,
    pred_thresh: float,
    binary_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Encode threshold-passing confidence from yellow (low) to red (high)."""
    probabilities = np.asarray(probability_map, dtype=np.float32).squeeze()
    if probabilities.ndim != 2:
        raise ValueError("Probability map must be two-dimensional after squeezing.")
    if not 0 < pred_thresh < 1:
        raise ValueError("Prediction threshold must be between 0 and 1.")

    passed = probabilities > pred_thresh
    if binary_mask is not None:
        selected = np.asarray(binary_mask, dtype=bool).squeeze()
        if selected.shape != probabilities.shape:
            raise ValueError("Binary mask must match the probability map shape.")
        passed &= selected
    encoded = np.zeros(probabilities.shape, dtype=np.uint8)
    normalized = (probabilities[passed] - pred_thresh) / (1.0 - pred_thresh)
    encoded[passed] = np.clip(np.rint(normalized * 254.0) + 1.0, 1.0, 255.0).astype(np.uint8)
    return encoded


def _confidence_heatmap_colors(encoded_confidence: np.ndarray) -> np.ndarray:
    """Map encoded confidence to yellow, orange, and red RGB anchors."""
    normalized = (encoded_confidence.astype(np.float32) - 1.0) / 254.0
    green = np.where(
        normalized <= 0.5,
        255.0 - 180.0 * normalized,
        330.0 * (1.0 - normalized),
    )
    return np.column_stack(
        [
            np.full(normalized.shape, 255.0),
            np.clip(np.rint(green), 0.0, 255.0),
            np.zeros(normalized.shape),
        ]
    ).astype(np.uint8)


def _draw_dashed_contours(image: Image.Image, contours: list[np.ndarray]) -> Image.Image:
    """Mark selected outlines with a thin, translucent white dash every six pixels."""
    layer = image.copy()
    draw = ImageDraw.Draw(layer)
    for points in contours:
        if len(points) == 0:
            continue
        if len(points) == 1:
            draw.point(tuple(points[0]), fill="white")
            continue
        points = np.vstack((points, points[0]))
        distance = np.concatenate(
            ([0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1)))
        )
        for start in np.arange(0.0, distance[-1], 6.0):
            end = min(start + 3.0, distance[-1])
            endpoints = np.column_stack(
                [np.interp([start, end], distance, points[:, axis]) for axis in range(2)]
            )
            # Include intervening corners so a dash follows the contour rather
            # than cutting across the blob at changes in direction.
            vertices = points[(distance > start) & (distance < end)]
            dash = np.vstack((endpoints[0], vertices, endpoints[1]))
            draw.line([tuple(point) for point in dash], fill="white", width=1)
    return Image.blend(image, layer, 0.5)


def _save_mask_overlays(
    image_frames: list[ExtractedFrame],
    confidence_maps: dict[str, np.ndarray],
    output_mask_dir: Path,
    mask_transparency: float,
    tracking_dataframe: pd.DataFrame | None = None,
    geometry_circles: dict[str, tuple[float, float, float]] | None = None,
    selected_contours: dict[str, list[np.ndarray]] | None = None,
    eye_masks: dict[str, np.ndarray] | None = None,
) -> None:
    output_mask_dir.mkdir(parents=True, exist_ok=True)
    tracking_rows = {}
    if tracking_dataframe is not None:
        tracking_rows = tracking_dataframe.set_index("image_name").to_dict(orient="index")

    for frame in image_frames:
        image_name = frame.image_path.name
        if image_name not in confidence_maps:
            continue

        with Image.open(frame.image_path) as original:
            display_image = resize_with_pad(original.convert("L"), target_size=MODEL_IMAGE_SIZE)
        grayscale = np.asarray(display_image, dtype=np.uint8)
        rgb = np.stack([grayscale] * 3, axis=-1)
        display_confidence = confidence_maps[image_name]
        if display_confidence.shape != grayscale.shape:
            raise ValueError("Confidence map must match the model-image shape.")
        mask = display_confidence > 0

        tracking_row = tracking_rows.get(image_name)
        is_valid = tracking_row is None or bool(tracking_row["segmentation_valid"])
        blended = rgb.copy()
        if mask.any():
            heatmap_colors = _confidence_heatmap_colors(display_confidence[mask])
            blended[mask] = (
                (1 - mask_transparency) * rgb[mask] + mask_transparency * heatmap_colors
            ).astype(np.uint8)
        overlay_image = Image.fromarray(blended)
        if eye_masks is not None and image_name in eye_masks:
            contours, _ = cv2.findContours(
                eye_masks[image_name].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            draw = ImageDraw.Draw(overlay_image)
            for contour in contours:
                points = [tuple(point) for point in contour.reshape(-1, 2)]
                if points:
                    draw.line(points + points[:1], fill="cyan", width=1)

        if selected_contours is not None:
            overlay_image = _draw_dashed_contours(overlay_image, selected_contours[image_name])

        if geometry_circles is not None:
            center_x, center_y, radius = geometry_circles[image_name]
            draw = ImageDraw.Draw(overlay_image)
            draw.ellipse(
                (
                    center_x - radius,
                    center_y - radius,
                    center_x + radius,
                    center_y + radius,
                ),
                outline="yellow",
                width=1,
            )
            draw.line((center_x - 3, center_y, center_x + 3, center_y), fill="yellow")
            draw.line((center_x, center_y - 3, center_x, center_y + 3), fill="yellow")
        elif tracking_row is not None and np.isfinite(tracking_row["raw_center_x_model_pixels"]):
            center_x = float(tracking_row["raw_center_x_model_pixels"])
            center_y = float(tracking_row["raw_center_y_model_pixels"])
            center_color = "cyan" if is_valid else "yellow"
            marker_layer = overlay_image.copy()
            draw = ImageDraw.Draw(marker_layer)
            draw.line(
                (
                    center_x - _CENTER_MARKER_RADIUS,
                    center_y,
                    center_x + _CENTER_MARKER_RADIUS,
                    center_y,
                ),
                fill=center_color,
                width=1,
            )
            draw.line(
                (
                    center_x,
                    center_y - _CENTER_MARKER_RADIUS,
                    center_x,
                    center_y + _CENTER_MARKER_RADIUS,
                ),
                fill=center_color,
                width=1,
            )
            overlay_image = Image.blend(
                overlay_image,
                marker_layer,
                _CENTER_MARKER_OPACITY,
            )

        overlay_image.save(output_mask_dir / image_name)


class MaskOverlayAccumulator:
    """Retain compact confidence maps until tracking-aware overlays can be saved."""

    def __init__(
        self,
        output_mask_dir: Path,
        pred_thresh: float,
        mask_transparency: float,
        show_all_heads: bool = False,
        geometry_head_only: bool = False,
    ) -> None:
        if geometry_head_only and show_all_heads:
            raise ValueError("Choose only one of geometry_head_only or show_all_heads.")
        self.output_mask_dir = Path(output_mask_dir)
        self.pred_thresh = pred_thresh
        self.mask_transparency = mask_transparency
        self.geometry_head_only = geometry_head_only
        self.eye_masks: dict[str, np.ndarray] = {}
        self.confidence_maps: dict[str, np.ndarray] = {}
        self.selected_contours: dict[str, list[np.ndarray]] | None = {} if show_all_heads else None
        self.geometry_circles: dict[str, tuple[float, float, float]] | None = (
            {} if show_all_heads or geometry_head_only else None
        )

    def add(self, prediction: PupilPrediction) -> None:
        """Encode one float probability map as a compact uint8 confidence map."""
        if prediction.eye_binary_mask is not None and not self.geometry_head_only:
            self.eye_masks[prediction.image_name] = prediction.eye_binary_mask.copy()
        if self.geometry_circles is not None:
            if prediction.geometry_circle is None:
                raise ValueError("Geometry overlays require geometry predictions.")
            self.geometry_circles[prediction.image_name] = prediction.geometry_circle
        if self.geometry_head_only:
            self.confidence_maps[prediction.image_name] = np.zeros(
                prediction.binary_mask.shape, dtype=np.uint8
            )
            return
        self.confidence_maps[prediction.image_name] = _encode_thresholded_confidence(
            prediction.probability_map,
            self.pred_thresh,
            None if self.selected_contours is not None else prediction.binary_mask,
        )
        if self.selected_contours is not None:
            contours, _ = cv2.findContours(
                prediction.binary_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            self.selected_contours[prediction.image_name] = [
                contour.reshape(-1, 2) for contour in contours
            ]

    def save(
        self,
        image_frames: list[ExtractedFrame],
        tracking_dataframe: pd.DataFrame | None = None,
    ) -> None:
        """Write all accumulated overlays, optionally with tracking markers."""
        _save_mask_overlays(
            image_frames,
            self.confidence_maps,
            self.output_mask_dir,
            self.mask_transparency,
            tracking_dataframe=tracking_dataframe,
            geometry_circles=self.geometry_circles,
            selected_contours=self.selected_contours,
            eye_masks=self.eye_masks,
        )
        if self.eye_masks:
            directory = self.output_mask_dir / "eye_masks"
            directory.mkdir(exist_ok=True)
            for name, mask in self.eye_masks.items():
                Image.fromarray(mask.astype(np.uint8) * 255).save(directory / name)


def iter_pupil_predictions(
    checkpoint_path: Path,
    image_frames: list[ExtractedFrame],
    pred_thresh: float | None = None,
    batch_size: int = 32,
    num_workers: int | None = None,
    prefer_central_component: bool = False,
    show_progress: bool = False,
    prefer_geometry_component: bool | None = None,
    require_geometry: bool = False,
    eye_thresh: float = 0.5,
) -> Iterator[PupilPrediction]:
    """Yield predictions from one model pass without retaining float maps.

    ``show_progress`` is off by default so importing code stays quiet. The console
    scripts turn it on.
    """
    pred_thresh = resolve_prediction_threshold(checkpoint_path, pred_thresh)
    if not 0 < eye_thresh < 1:
        raise ValueError("eye_thresh must be between 0 and 1.")
    if num_workers is None:
        num_workers = default_num_workers()
    if not image_frames:
        raise FileNotFoundError("No PNG images were provided for pupil analysis.")

    image_paths = [frame.image_path for frame in image_frames]
    frame_by_name = {frame.image_path.name: frame for frame in image_frames}
    # Read each header once here so tracking and diameter conversion share the
    # lookup instead of reopening every frame downstream.
    size_by_name = {}
    for frame in image_frames:
        with Image.open(frame.image_path) as original:
            size_by_name[frame.image_path.name] = original.size

    logger.info("Building dataloader with batch size = %d.", batch_size)
    test_dataset = InferenceDataset(image_paths)
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    logger.info("Loading UNet model...")
    device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    logger.info("Using inference device: %s.", device)
    model = load_unet_checkpoint(checkpoint_path, device)
    has_geometry = isinstance(model, GeometryUNet)
    if prefer_geometry_component and prefer_central_component:
        raise ValueError("Choose only one component-selection method.")
    use_geometry_selection = (
        has_geometry and not prefer_central_component
        if prefer_geometry_component is None
        else prefer_geometry_component
    )
    if (require_geometry or use_geometry_selection) and not has_geometry:
        raise ValueError(
            "This option requires a full geometry checkpoint. Pass --checkpoint pointing to "
            "a checkpoint containing geometry_head weights."
        )
    logger.info("Geometry-based component selection: %s.", use_geometry_selection)

    progress = tqdm(
        total=len(test_dataset),
        desc="Segmenting pupil images...",
        unit="image",
        disable=not show_progress,
    )
    try:
        with torch.inference_mode():
            for images, names in test_loader:
                images = images.to(device)
                circles = None
                if has_geometry:
                    logits, geometry = model.forward_with_geometry(images)
                    circles = geometry.cpu().numpy()
                else:
                    logits = model(images)
                probabilities = torch.sigmoid(logits).cpu().numpy()
                eye_probabilities = probabilities[:, 1] if probabilities.shape[1] == 2 else None
                probabilities = probabilities[:, :1]
                batch_binary_masks = probabilities > pred_thresh
                for index, name in enumerate(names):
                    binary_mask = batch_binary_masks[index].squeeze()
                    eye_mask = None
                    if eye_probabilities is not None:
                        eye_mask = eye_probabilities[index] > eye_thresh
                        width, height = size_by_name[name]
                        sx, sy, left, top = resize_scale(width, height)
                        content = np.zeros_like(eye_mask)
                        content[top : top + round(height * sy), left : left + round(width * sx)] = (
                            True
                        )
                        eye_mask &= content
                    circle = (
                        tuple(float(value) for value in circles[index])
                        if circles is not None
                        else None
                    )
                    if use_geometry_selection:
                        binary_mask = select_circle_components(binary_mask, circle)
                    if prefer_central_component:
                        binary_mask = select_central_component(
                            probabilities[index].squeeze(),
                            binary_mask,
                        )
                    area = int(binary_mask.sum())
                    diameter = math.sqrt(area * _EQUIVALENT_CIRCLE_FACTOR)
                    yield PupilPrediction(
                        frame=frame_by_name[name],
                        probability_map=probabilities[index].squeeze(),
                        binary_mask=binary_mask,
                        estimated_pupil_diameter=float(diameter),
                        original_size=size_by_name[name],
                        geometry_circle=circle,
                        measure_all_components=bool(use_geometry_selection),
                        eye_probability_map=(
                            None if eye_probabilities is None else eye_probabilities[index]
                        ),
                        eye_binary_mask=eye_mask,
                    )
                    progress.update(1)
    finally:
        progress.close()


def generate_pupil_predictions(
    checkpoint_path: Path,
    image_frames: list[ExtractedFrame],
    output_mask_dir: Path | None = None,
    pred_thresh: float | None = None,
    batch_size: int = 32,
    mask_transparency: float = 0.05,
    prefer_central_component: bool = False,
    show_progress: bool = False,
    show_all_heads: bool = False,
    prefer_geometry_component: bool | None = None,
    geometry_head_only: bool = False,
) -> list[tuple[str, float]]:
    """Generate diameter results and optional overlays without tracking."""
    if show_all_heads and output_mask_dir is None:
        raise ValueError("show_all_heads requires output_mask_dir.")
    if geometry_head_only and output_mask_dir is None:
        raise ValueError("geometry_head_only requires output_mask_dir.")
    if geometry_head_only and show_all_heads:
        raise ValueError("Choose only one of geometry_head_only or show_all_heads.")
    pred_thresh = resolve_prediction_threshold(checkpoint_path, pred_thresh)
    overlay_accumulator = None
    if output_mask_dir is not None:
        overlay_accumulator = MaskOverlayAccumulator(
            output_mask_dir,
            pred_thresh,
            mask_transparency,
            show_all_heads=show_all_heads,
            geometry_head_only=geometry_head_only,
        )

    diameter_results = []
    for prediction in iter_pupil_predictions(
        checkpoint_path,
        image_frames,
        pred_thresh=pred_thresh,
        batch_size=batch_size,
        prefer_central_component=prefer_central_component,
        show_progress=show_progress,
        require_geometry=show_all_heads or geometry_head_only,
        prefer_geometry_component=prefer_geometry_component,
    ):
        diameter_results.append((prediction.image_name, prediction.estimated_pupil_diameter))
        if overlay_accumulator is not None:
            overlay_accumulator.add(prediction)

    if overlay_accumulator is not None:
        overlay_accumulator.save(image_frames)
    return diameter_results


def generate_pupil_mask_prediction(
    checkpoint_path: Path,
    image_dir: Path,
    output_mask_dir: Path | None = None,
    pred_thresh: float | None = None,
    batch_size: int = 32,
    mask_transparency: float = 0.05,
    prefer_central_component: bool = False,
) -> list[tuple[str, float]]:
    """Deprecated. Prefer :func:`mouse_pupil_analysis.analyze_frames`.

    Kept as a thin wrapper over ``generate_pupil_predictions`` for existing scripts.
    ``analyze_frames`` additionally writes the analysis table and plot and returns a
    DataFrame instead of a list of tuples.
    """
    warnings.warn(
        "generate_pupil_mask_prediction is deprecated; use mouse_pupil_analysis.analyze_frames "
        "for the full pipeline, or frames_from_image_directory plus "
        "generate_pupil_predictions for diameters only.",
        DeprecationWarning,
        stacklevel=2,
    )
    image_frames = frames_from_image_directory(Path(image_dir))
    return generate_pupil_predictions(
        checkpoint_path,
        image_frames,
        output_mask_dir=output_mask_dir,
        pred_thresh=pred_thresh,
        batch_size=batch_size,
        mask_transparency=mask_transparency,
        prefer_central_component=prefer_central_component,
    )


if __name__ == "__main__":
    # Edit these values, then run this file directly.
    project_root = Path(__file__).resolve().parents[1]
    image_dir = project_root / "images_test" / "images_test_1"
    checkpoint_path = find_default_checkpoint()
    output_mask_dir = (
        project_root
        / "images_test_prediction"
        / "unet_attention"
        / f"predicted_masks_{image_dir.name}"
    )
    pred_thresh = None  # Use checkpoint calibration; set a float to override it.
    batch_size = 32
    mask_transparency = 0.05
    prefer_central_component = False  # Keep one centre-favoured component when needed.

    image_frames = frames_from_image_directory(image_dir)
    predictions = generate_pupil_predictions(
        checkpoint_path,
        image_frames,
        output_mask_dir=output_mask_dir,
        pred_thresh=pred_thresh,
        batch_size=batch_size,
        mask_transparency=mask_transparency,
        prefer_central_component=prefer_central_component,
    )
    logger.info("Generated predictions for %d images.", len(predictions))
