"""Assemble and write the user-facing analysis table."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from mouse_pupil_analysis.extract_frames import ExtractedFrame
from mouse_pupil_analysis.eye_measurements import EyeOpening
from mouse_pupil_analysis.plotting import plot_analysis


class DiameterRow(NamedTuple):
    """One frame's pupil diameter and optional eye measurements."""

    image_name: str
    estimated_pupil_diameter: float
    pupil_diameter_input_pixels: float
    # Keep the positional area fields used by offline review callers.
    eye_area_model_pixels: float | None = None
    eye_area_input_pixels: float | None = None
    eye_opening: EyeOpening | None = None


logger = logging.getLogger(__name__)

_LOW_EYE_ASPECT_RATIO = 0.20
_HIGH_EYE_ASPECT_RATIO = 1.50
_MIN_EYE_WIDTH_REFERENCE_FRAMES = 30
_EYE_WIDTH_IQR_MULTIPLIER = 3.0
_MIN_EYE_WIDTH_MARGIN_FRACTION = 0.05

DIAMETER_COLUMNS = [
    "image_name",
    "estimated_pupil_diameter",
    "pupil_flag",
]

_TRACKING_COLUMN_NAMES = {
    "timestamp_seconds": "timestamp",
    "center_x_pixels": "pupil_center_x",
    "center_y_pixels": "pupil_center_y",
    "speed_pixels_per_second": "pupil_speed",
}

VELOCITY_COLUMNS = [
    *DIAMETER_COLUMNS[:-1],
    *_TRACKING_COLUMN_NAMES.values(),
    "pupil_flag",
]

_PUPIL_FLAG_NAMES = {
    "low_component_dominance": "fragmented_mask",
    "low_component_circularity": "irregular_shape",
    "component_touches_border": "touches_border",
}


def build_analysis_table(
    results,
    image_frames: list[ExtractedFrame],
    tracking_dataframe: pd.DataFrame | None = None,
    segmentation_dataframe: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Build the compact output table and its one-based frame numbers.

    Returns the table exactly as it should be written to CSV, plus the displayed
    source-frame numbers that every plot panel shares as its x axis.
    """
    source_index_by_name = {
        frame.image_path.name: frame.source_frame_index for frame in image_frames
    }
    missing = [row.image_name for row in results if row.image_name not in source_index_by_name]
    if missing:
        raise KeyError(
            f"{len(missing)} prediction(s) have no matching extracted frame, "
            f"starting with {missing[0]!r}."
        )

    result_rows = [
        {
            "image_name": row.image_name,
            "estimated_pupil_diameter": row.pupil_diameter_input_pixels,
            "source_frame_index": source_index_by_name[row.image_name],
            "estimated_eye_area": getattr(row, "eye_area_input_pixels", None),
            "eye_opening": getattr(row, "eye_opening", None),
        }
        for row in results
    ]
    result_dataframe = pd.DataFrame(result_rows).sort_values(
        "source_frame_index", kind="stable", ignore_index=True
    )

    output = result_dataframe[["image_name", "estimated_pupil_diameter"]].copy()
    output["pupil_flag"] = ""
    quality = tracking_dataframe if tracking_dataframe is not None else segmentation_dataframe
    columns = DIAMETER_COLUMNS
    if quality is not None:
        ordered = quality.set_index("image_name").loc[output["image_name"]].reset_index(drop=True)
        output["pupil_flag"] = (
            ordered["quality_reason"]
            .fillna("")
            .astype(str)
            .map(
                lambda reasons: ";".join(
                    _PUPIL_FLAG_NAMES.get(reason, reason)
                    for reason in reasons.split(";")
                    if reason != "empty_mask"
                )
            )
        )
        if tracking_dataframe is not None:
            for original, name in _TRACKING_COLUMN_NAMES.items():
                output[name] = ordered[original]
            columns = VELOCITY_COLUMNS

    output = output[columns].copy()
    _append_eye_measurements(output, result_dataframe)
    frame_numbers = result_dataframe["source_frame_index"].to_numpy(dtype=int) + 1
    return output, frame_numbers


def _append_eye_measurements(output: pd.DataFrame, results: pd.DataFrame) -> None:
    by_name = results.set_index("image_name")
    if results["estimated_eye_area"].notna().any():
        output["estimated_eye_area"] = output["image_name"].map(by_name["estimated_eye_area"])

    if not results["eye_opening"].notna().any():
        return

    openings = output["image_name"].map(by_name["eye_opening"])
    counts = openings.map(lambda opening: getattr(opening, "blob_count", np.nan))
    width = openings.map(lambda opening: getattr(opening, "width", np.nan))
    height = openings.map(lambda opening: getattr(opening, "height", np.nan))
    output["eye_width"] = width
    output["eye_height"] = height
    # Every nonempty pixel bounding box has positive width.
    ratios = height / width.where(width.gt(0))
    output["eye_aspect_ratio"] = ratios

    low_ratio = ratios.lt(_LOW_EYE_ASPECT_RATIO)
    high_ratio = ratios.gt(_HIGH_EYE_ASPECT_RATIO)
    fragmented = counts.gt(1)
    reference_widths = width[
        counts.eq(1) & ratios.between(_LOW_EYE_ASPECT_RATIO, _HIGH_EYE_ASPECT_RATIO)
    ]
    width_outlier = _eye_width_outliers(width, reference_widths)
    reasons = pd.Series(
        np.select([low_ratio, high_ratio], ["low_aspect_ratio", "high_aspect_ratio"], default=""),
        index=output.index,
    )
    reasons = reasons.mask(fragmented, ("multiple_blobs;" + reasons).str.rstrip(";"))
    reasons = reasons.mask(width_outlier, (reasons + ";width_outlier").str.lstrip(";"))
    output["eye_flag"] = reasons


def _eye_width_outliers(widths: pd.Series, reference_widths: pd.Series) -> pd.Series:
    """Flag unusually narrow or wide eye masks relative to the current run."""
    if len(reference_widths) < _MIN_EYE_WIDTH_REFERENCE_FRAMES:
        return pd.Series(False, index=widths.index)

    q1, median, q3 = np.quantile(reference_widths, [0.25, 0.5, 0.75])
    # Discrete bounding boxes can give zero IQR in a steady recording.
    margin = max(_EYE_WIDTH_IQR_MULTIPLIER * (q3 - q1), _MIN_EYE_WIDTH_MARGIN_FRACTION * median)
    # Treat widths that land on a fence after resize rounding as in range.
    rounding_tolerance = median * 1e-12
    lower = q1 - margin - rounding_tolerance
    upper = q3 + margin + rounding_tolerance
    return widths.gt(0) & (widths.lt(lower) | widths.gt(upper))


def write_analysis_outputs(
    results,
    image_frames: list[ExtractedFrame],
    result_dir: Path,
    exp_name: str,
    tracking_dataframe: pd.DataFrame | None = None,
    segmentation_dataframe: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, Path, Path]:
    """Write one compact analysis table and one frame-indexed plot.

    Returns the written table alongside both output paths, so a caller does not
    have to read the CSV back to inspect the results.
    """
    analysis_table, frame_numbers = build_analysis_table(
        results,
        image_frames,
        segmentation_dataframe=segmentation_dataframe,
        tracking_dataframe=tracking_dataframe,
    )

    result_dir = Path(result_dir)
    csv_path = result_dir / f"{exp_name}_pupil_analysis.csv"
    analysis_table.to_csv(csv_path, index=False)

    figure = plot_analysis(
        analysis_table,
        frame_numbers,
        include_tracking=tracking_dataframe is not None,
    )
    plot_path = result_dir / f"{exp_name}_pupil_analysis.png"
    # Figure was built without pyplot, so there is no global registry to clean up.
    figure.savefig(plot_path, dpi=200)

    logger.info("Saved analysis CSV:  %s", csv_path)
    logger.info("Saved analysis plot: %s", plot_path)
    return analysis_table, csv_path, plot_path
