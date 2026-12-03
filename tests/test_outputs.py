from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mouse_pupil_analysis.extract_frames import ExtractedFrame
from mouse_pupil_analysis.eye_measurements import EyeOpening, measure_eye_opening
from mouse_pupil_analysis.pupil_predictions import frames_from_image_directory
from mouse_pupil_analysis.results import DiameterRow, build_analysis_table, write_analysis_outputs


def _frames(tmp_path: Path) -> list[ExtractedFrame]:
    return [
        ExtractedFrame(tmp_path / f"eye_{index + 1:05d}.png", index, index) for index in range(3)
    ]


def _results() -> list[DiameterRow]:
    # Frames are 296 x 148, so the model image is half scale and input-pixel
    # diameters are twice the model-pixel values.
    return [
        DiameterRow("eye_00001.png", 10.0, 20.0),
        DiameterRow("eye_00002.png", 11.0, 22.0),
        DiameterRow("eye_00003.png", 12.0, 24.0),
    ]


def _segmentation() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "image_name": ["eye_00001.png", "eye_00002.png", "eye_00003.png"],
            "source_frame_index": [0, 1, 2],
            "estimated_pupil_diameter": [10.0, 11.0, 12.0],
            "pupil_diameter_input_pixels": [20.0, 22.0, 24.0],
            "pupil_visibility": [
                "visible",
                "visible",
                "partially_visible_or_uncertain",
            ],
            "segmentation_valid": [True, True, False],
            "quality_reason": ["", "low_component_dominance", "low_component_circularity"],
        }
    )


def test_image_directory_uses_one_based_filename_as_source_frame(tmp_path: Path):
    (tmp_path / "eye_00001.png").touch()
    (tmp_path / "eye_00020.png").touch()

    frames = frames_from_image_directory(tmp_path)

    assert [frame.source_frame_index for frame in frames] == [0, 19]


def test_diameter_only_writes_one_compact_analysis_output(tmp_path: Path):
    _table, csv_path, plot_path = write_analysis_outputs(
        _results(),
        _frames(tmp_path),
        tmp_path,
        "eye",
        segmentation_dataframe=_segmentation(),
    )

    dataframe = pd.read_csv(csv_path)
    assert dataframe.columns.tolist() == [
        "image_name",
        "estimated_pupil_diameter",
        "pupil_diameter_input_pixels",
        "pupil_visibility",
        "segmentation_status",
        "quality_reason",
    ]
    assert dataframe["pupil_diameter_input_pixels"].tolist() == [20.0, 22.0, 24.0]
    assert dataframe["image_name"].tolist() == [
        "eye_00001.png",
        "eye_00002.png",
        "eye_00003.png",
    ]
    assert dataframe["segmentation_status"].tolist() == ["valid", "warning", "invalid"]
    assert dataframe["pupil_visibility"].tolist()[-1] == "partially_visible_or_uncertain"
    assert plot_path.name == "eye_pupil_analysis.png"
    assert plot_path.is_file()


def test_velocity_mode_appends_compact_tracking_fields(tmp_path: Path):
    tracking = pd.DataFrame(
        {
            "image_name": ["eye_00001.png", "eye_00002.png", "eye_00003.png"],
            "source_frame_index": [0, 1, 2],
            "timestamp_seconds": [0.0, 0.03, 0.06],
            "center_x_pixels": [100.0, 101.0, np.nan],
            "center_y_pixels": [80.0, 81.0, np.nan],
            "speed_pixels_per_second": [np.nan, 47.0, np.nan],
            "estimated_pupil_diameter": [10.0, 11.0, 12.0],
            "pupil_diameter_input_pixels": [20.0, 22.0, 24.0],
            "pupil_visibility": ["visible", "visible", "uncertain"],
            "segmentation_valid": [True, True, False],
            "quality_reason": ["", "abrupt_area_change", "component_touches_border"],
        }
    )
    _table, csv_path, plot_path = write_analysis_outputs(
        _results(),
        _frames(tmp_path),
        tmp_path,
        "eye",
        tracking_dataframe=tracking,
    )

    dataframe = pd.read_csv(csv_path, keep_default_na=False)
    assert dataframe.columns.tolist() == [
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
    assert dataframe["tracking_status"].tolist() == ["valid", "warning", "invalid"]
    assert dataframe.loc[2, "center_x_pixels"] == ""
    assert plot_path.name == "eye_pupil_analysis.png"
    assert plot_path.is_file()


def test_eye_measurements_use_largest_blob_and_original_axis_scales():
    mask = np.zeros((148, 148), dtype=bool)
    mask[20:30, 30:70] = True
    mask[35:55, 100:101] = True
    mask[30, 70] = True  # Diagonally connected to the largest component.

    width, height, count = measure_eye_opening(mask, (300, 151))
    assert count == 2
    assert width == pytest.approx(41 * 300 / 148)
    assert height == pytest.approx(11 * 151 / 74)
    assert measure_eye_opening(np.zeros_like(mask), (300, 151)) == EyeOpening(0.0, 0.0, 0)
    assert measure_eye_opening(None, (300, 151)) is None


def test_eye_quality_flags_extreme_ratios_and_fragmented_masks(tmp_path):
    cases = [
        (EyeOpening(100.0, 19.0, 1), "warning", "low_aspect_ratio"),
        (EyeOpening(100.0, 20.0, 1), "valid", ""),
        (EyeOpening(100.0, 80.0, 1), "valid", ""),
        (EyeOpening(100.0, 150.0, 1), "valid", ""),
        (EyeOpening(100.0, 151.0, 1), "warning", "high_aspect_ratio"),
        (EyeOpening(100.0, 19.0, 2), "warning", "multiple_components;low_aspect_ratio"),
        (EyeOpening(100.0, 151.0, 2), "warning", "multiple_components;high_aspect_ratio"),
        (EyeOpening(100.0, 61.0, 2), "warning", "multiple_components"),
        (EyeOpening(0.0, 0.0, 0), "invalid", "empty_mask"),
    ]
    frames = [
        ExtractedFrame(tmp_path / f"eye_{index + 1:05d}.png", index, index)
        for index in range(len(cases))
    ]
    rows = [
        DiameterRow(frame.image_path.name, 0.0, 0.0, eye_opening=opening)
        for frame, (opening, _, _) in zip(frames, cases)
    ]
    table, _ = build_analysis_table(rows[::-1], frames)
    assert table["eye_segmentation_status"].tolist() == [status for _, status, _ in cases]
    assert table["eye_quality_reason"].tolist() == [reason for _, _, reason in cases]
    assert table["eye_aspect_ratio"].iloc[0] == pytest.approx(0.19)
    assert table["eye_aspect_ratio"].iloc[4] == pytest.approx(1.51)
    assert np.isnan(table["eye_aspect_ratio"].iloc[-1])


@pytest.mark.parametrize("reference_count", [29, 30])
def test_eye_width_qc_uses_single_component_masks_within_ratio_range(tmp_path, reference_count):
    openings = [EyeOpening(100.0, 60.0, 1)] * (reference_count - 5) + [
        EyeOpening(50.0, 30.0, 1),
        EyeOpening(150.0, 90.0, 1),
        EyeOpening(96.0, 55.0, 1),
        EyeOpening(95.0 - 1e-13, 55.0, 1),
        EyeOpening(105.0 + 1e-13, 60.0, 1),
        EyeOpening(25.0, 4.0, 2),
        EyeOpening(15.0, 2.0, 1),
        EyeOpening(0.0, 0.0, 0),
    ]
    frames = [
        ExtractedFrame(tmp_path / f"eye_{index + 1:05d}.png", index, index)
        for index in range(len(openings))
    ]
    rows = [
        DiameterRow(frame.image_path.name, 0.0, 0.0, eye_opening=opening)
        for frame, opening in zip(frames, openings)
    ]
    table, _ = build_analysis_table(rows, frames)
    narrow, wide, similar, lower_edge, upper_edge, fragmented, near_closed, empty = table.iloc[
        -8:
    ].itertuples()
    if reference_count == 30:
        assert narrow.eye_quality_reason == wide.eye_quality_reason == "width_outlier"
        assert narrow.eye_segmentation_status == wide.eye_segmentation_status == "warning"
        assert fragmented.eye_quality_reason == "multiple_components;low_aspect_ratio;width_outlier"
        assert near_closed.eye_quality_reason == "low_aspect_ratio;width_outlier"
    else:
        assert narrow.eye_quality_reason == wide.eye_quality_reason == ""
        assert fragmented.eye_quality_reason == "multiple_components;low_aspect_ratio"
        assert near_closed.eye_quality_reason == "low_aspect_ratio"
    assert narrow.eye_width_input_pixels == 50
    assert wide.eye_width_input_pixels == 150
    assert similar.eye_segmentation_status == "valid"
    assert lower_edge.eye_segmentation_status == upper_edge.eye_segmentation_status == "valid"
    assert empty.eye_quality_reason == "empty_mask"
