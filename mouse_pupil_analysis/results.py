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
from mouse_pupil_analysis.tracking import pupil_visibility


class DiameterRow(NamedTuple):
    """One frame's pupil diameter and optional eye measurements."""

    image_name: str
    estimated_pupil_diameter: float
    pupil_diameter_input_pixels: float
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
    "pupil_diameter_input_pixels",
    "pupil_visibility",
    "segmentation_status",
    "quality_reason",
]

VELOCITY_COLUMNS = [
    "image_name",
    "estimated_pupil_diameter",
    "pupil_diameter_input_pixels",
    "pupil_visibility",
    "timestamp_seconds",
    "center_x_pixels",
    "center_y_pixels",
    "speed_pixels_per_second",
    "tracking_status",
    "quality_reason",
]


def tracking_status(tracking_dataframe: pd.DataFrame) -> pd.Series:
    """Reduce detailed quality evidence to valid, warning, or invalid."""
    valid = tracking_dataframe["segmentation_valid"].astype(bool)
    reasons = tracking_dataframe["quality_reason"].fillna("").astype(str)
    return pd.Series(
        np.select(
            [~valid, reasons.ne("")],
            ["invalid", "warning"],
            default="valid",
        ),
        index=tracking_dataframe.index,
        dtype="object",
    )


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
            "estimated_pupil_diameter": row.estimated_pupil_diameter,
            "pupil_diameter_input_pixels": row.pupil_diameter_input_pixels,
            "source_frame_index": source_index_by_name[row.image_name],
            "eye_area_model_pixels": getattr(row, "eye_area_model_pixels", None),
            "eye_area_input_pixels": getattr(row, "eye_area_input_pixels", None),
            "eye_opening": getattr(row, "eye_opening", None),
        }
        for row in results
    ]
    result_dataframe = pd.DataFrame(result_rows).sort_values(
        "source_frame_index",
        kind="stable",
    )

    if tracking_dataframe is None:
        if segmentation_dataframe is None:
            ordered_segmentation = result_dataframe.copy()
            ordered_segmentation["pupil_visibility"] = "not_evaluated"
            ordered_segmentation["segmentation_valid"] = True
            ordered_segmentation["quality_reason"] = ""
        else:
            ordered_segmentation = (
                segmentation_dataframe.set_index("image_name")
                .loc[result_dataframe["image_name"]]
                .reset_index()
            )
        ordered_segmentation["segmentation_status"] = tracking_status(ordered_segmentation)
        ordered_segmentation["quality_reason"] = (
            ordered_segmentation["quality_reason"].fillna("").astype(str)
        )
        output_dataframe = ordered_segmentation[DIAMETER_COLUMNS].reset_index(drop=True)
        _append_eye_measurements(output_dataframe, result_dataframe)
        frame_numbers = result_dataframe["source_frame_index"].to_numpy(dtype=int) + 1
        return output_dataframe, frame_numbers

    ordered_tracking = (
        tracking_dataframe.set_index("image_name").loc[result_dataframe["image_name"]].reset_index()
    )
    ordered_tracking["tracking_status"] = tracking_status(ordered_tracking)
    ordered_tracking["quality_reason"] = ordered_tracking["quality_reason"].fillna("").astype(str)
    if "pupil_visibility" not in ordered_tracking:
        ordered_tracking["pupil_visibility"] = [
            pupil_visibility(row) for row in ordered_tracking.to_dict(orient="records")
        ]
    output_dataframe = ordered_tracking[VELOCITY_COLUMNS].copy()
    _append_eye_measurements(output_dataframe, result_dataframe)
    frame_numbers = ordered_tracking["source_frame_index"].to_numpy(dtype=int) + 1
    return output_dataframe, frame_numbers


def _append_eye_measurements(output: pd.DataFrame, results: pd.DataFrame) -> None:
    by_name = results.set_index("image_name")
    if results["eye_area_model_pixels"].notna().any():
        for name in ("eye_area_model_pixels", "eye_area_input_pixels"):
            output[name] = output["image_name"].map(by_name[name])

    if not results["eye_opening"].notna().any():
        return

    openings = output["image_name"].map(by_name["eye_opening"])
    for name in EyeOpening._fields:
        output[name] = openings.map(lambda opening: getattr(opening, name, np.nan))

    counts = output["eye_component_count"]
    width = output["eye_width_input_pixels"]
    # Every nonempty pixel bounding box has positive width.
    ratios = output["eye_height_input_pixels"] / width.where(width.gt(0))
    output["eye_aspect_ratio"] = ratios

    low_ratio = ratios.lt(_LOW_EYE_ASPECT_RATIO)
    high_ratio = ratios.gt(_HIGH_EYE_ASPECT_RATIO)
    empty = counts.eq(0)
    fragmented = counts.gt(1)
    reference_widths = width[
        counts.eq(1) & ratios.between(_LOW_EYE_ASPECT_RATIO, _HIGH_EYE_ASPECT_RATIO)
    ]
    width_outlier = _eye_width_outliers(width, reference_widths)
    output["eye_segmentation_status"] = np.select(
        [counts.isna(), empty, fragmented | low_ratio | high_ratio | width_outlier],
        ["not_evaluated", "invalid", "warning"],
        default="valid",
    )
    reasons = pd.Series(
        np.select([low_ratio, high_ratio], ["low_aspect_ratio", "high_aspect_ratio"], default=""),
        index=output.index,
    )
    reasons = reasons.mask(fragmented, ("multiple_components;" + reasons).str.rstrip(";"))
    reasons = reasons.mask(width_outlier, (reasons + ";width_outlier").str.lstrip(";"))
    output["eye_quality_reason"] = reasons.mask(empty, "empty_mask")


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
