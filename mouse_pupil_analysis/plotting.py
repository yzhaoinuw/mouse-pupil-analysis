"""Figures for pupil analysis results.

These functions return a Matplotlib figure rather than saving it, so they can be
reused to restyle or embed the standard panels elsewhere.

They construct ``Figure`` objects directly instead of going through ``pyplot``.
pyplot selects an interactive backend on import, which fails outright on headless
machines whose Tk installation is absent or broken, and it registers every figure
in a global list that a library has no business touching. Building the figure
directly avoids both, and needs no ``plt.close()`` to stay leak-free.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.figure import Figure


def plot_diameter(analysis_table: pd.DataFrame, frame_numbers: np.ndarray) -> Figure:
    """Plot pupil diameter against the one-based source-frame number."""
    include_eye = "eye_aspect_ratio" in analysis_table
    figure = Figure(figsize=(10, 8 if include_eye else 6))
    axes = figure.subplots(2 if include_eye else 1, 1, sharex=True, squeeze=False)[:, 0]
    _plot_pupil_diameter(axes[0], analysis_table, frame_numbers)
    if include_eye:
        _plot_eye_aspect_ratio(axes[1], analysis_table, frame_numbers)
    axes[-1].set_xlabel("Frame")
    figure.tight_layout()
    return figure


def plot_diameter_and_tracking(analysis_table: pd.DataFrame, frame_numbers: np.ndarray) -> Figure:
    """Plot pupil diameter, center, and speed on a shared frame axis."""
    include_eye = "eye_aspect_ratio" in analysis_table
    figure = Figure(figsize=(12, 11 if include_eye else 9))
    axes = figure.subplots(4 if include_eye else 3, 1, sharex=True)

    _plot_pupil_diameter(axes[0], analysis_table, frame_numbers)

    center_x = analysis_table.get("pupil_center_x", analysis_table.get("center_x_pixels"))
    center_y = analysis_table.get("pupil_center_y", analysis_table.get("center_y_pixels"))
    axes[1].plot(frame_numbers, center_x, label="x", linewidth=0.8)
    axes[1].plot(frame_numbers, center_y, label="y", linewidth=0.8)
    axes[1].set_ylabel("Center\n(pixels)")
    axes[1].legend(loc="upper right")

    speed = analysis_table.get("pupil_speed", analysis_table.get("speed_pixels_per_second"))
    axes[2].plot(frame_numbers, speed, linewidth=0.8)
    axes[2].set_ylabel("Speed\n(pixels/s)")

    if include_eye:
        _plot_eye_aspect_ratio(axes[3], analysis_table, frame_numbers)
    axes[-1].set_xlabel("Frame (1-based)")
    figure.tight_layout()
    return figure


def _plot_with_flags(axis, frame_numbers, values, flags) -> None:
    axis.plot(frame_numbers, values, linewidth=0.8)
    if flags is None:
        return
    flagged = flags.fillna("").ne("") & flags.ne("empty_mask") & values.notna()
    if flagged.any():
        axis.scatter(
            frame_numbers[flagged], values[flagged], color="#F59E0B", s=16, label="flagged"
        )
        axis.legend(loc="best")


def _plot_pupil_diameter(axis, analysis_table: pd.DataFrame, frame_numbers: np.ndarray) -> None:
    diameter = analysis_table.get(
        "pupil_diameter_input_pixels", analysis_table["estimated_pupil_diameter"]
    )
    flags = analysis_table.get("pupil_flag", analysis_table.get("quality_reason"))
    _plot_with_flags(axis, frame_numbers, diameter, flags)
    axis.set_ylabel("Pupil diameter\n(pixels)")
    axis.set_title("Pupil Analysis")


def _plot_eye_aspect_ratio(axis, analysis_table: pd.DataFrame, frame_numbers: np.ndarray) -> None:
    flags = analysis_table.get("eye_flag", analysis_table.get("eye_quality_reason"))
    _plot_with_flags(axis, frame_numbers, analysis_table["eye_aspect_ratio"], flags)
    axis.set_ylabel("Eye height / width")


def plot_analysis(
    analysis_table: pd.DataFrame,
    frame_numbers: np.ndarray,
    include_tracking: bool,
) -> Figure:
    """Select the diameter-only or tracking layout."""
    if include_tracking:
        return plot_diameter_and_tracking(analysis_table, frame_numbers)
    return plot_diameter(analysis_table, frame_numbers)
