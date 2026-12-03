"""Tests for the demo-GIF utility.

``media/make_gif.py`` is a maintainer script rather than part of the installed
package, so it is loaded from the repository by path. The load happens inside a
fixture so the suite still collects when the script is absent, such as when tests
are run against an installed wheel.
"""

from pathlib import Path
from runpy import run_path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MAKE_GIF_PATH = PROJECT_ROOT / "media" / "make_gif.py"


@pytest.fixture(scope="module")
def make_gif():
    if not MAKE_GIF_PATH.is_file():
        pytest.skip("media/make_gif.py is only available in a source checkout.")
    return run_path(str(MAKE_GIF_PATH))


def test_media_defaults_follow_repository_layout(make_gif):
    assert make_gif["PROJECT_ROOT"] == PROJECT_ROOT
    assert make_gif["DEFAULT_RUN_DIR"] == PROJECT_ROOT / "media" / "readme_demo"
    assert make_gif["DEFAULT_CSV"] == (
        PROJECT_ROOT / "media" / "readme_demo" / "pupil_analysis_for_gif.csv"
    )
    assert make_gif["DEFAULT_OVERLAY_DIR"] == (PROJECT_ROOT / "media" / "readme_demo" / "overlays")
    assert make_gif["DEFAULT_OUTPUT"] == (
        PROJECT_ROOT / "media" / "pupil_diameter_analysis_result_demo.gif"
    )
    assert make_gif["DEFAULT_START_FRAME"] == 7107
    assert make_gif["DEFAULT_END_FRAME"] == 7375
    assert make_gif["DEFAULT_SAMPLE_EVERY"] == 1
    assert make_gif["DEFAULT_FPS"] == 5.0


def test_diagnostic_segment_keeps_rejected_run_and_neighboring_endpoints(make_gif):
    values = np.arange(7, dtype=float)
    rejected = np.array([False, False, True, True, False, False, False])

    result = make_gif["diagnostic_segment"](values, rejected)

    np.testing.assert_allclose(
        result,
        np.array([np.nan, 1.0, 2.0, 3.0, 4.0, np.nan, np.nan]),
        equal_nan=True,
    )


def test_demo_overlay_uses_original_frame_and_darkens_high_confidence(make_gif):
    original = Image.new("L", (16, 10), color=150)
    confidence = np.zeros((8, 8), dtype=np.uint8)
    confidence[0, :] = 255  # Padding above the resized image.
    confidence[3, 1] = 1
    confidence[3, 3] = 255
    eye_contour = np.array([[5, 2], [6, 2], [6, 4], [5, 4]])

    overlay = make_gif["render_demo_overlay"](original, confidence, [eye_contour], (14, 8), 0.35)
    rgb = np.array(overlay)
    assert overlay.size == original.size
    np.testing.assert_array_equal(rgb[0, 0], [150, 150, 150])
    np.testing.assert_array_equal(rgb[2, 10], [0, 255, 255])
    np.testing.assert_array_equal(rgb[8, 14], [0, 170, 170])
    assert np.all(rgb[4, 6] < rgb[4, 2])


def test_square_demo_frame_spans_plot_stack(make_gif, tmp_path):
    table = pd.DataFrame(
        {
            "frame_number": [1, 2],
            "estimated_pupil_diameter": [30, 32],
            "pupil_center_x": [140, 142],
            "pupil_center_y": [75, 76],
            "eye_aspect_ratio": [0.4, 0.5],
        }
    )
    frame = np.full((156, 284, 3), 150, dtype=np.uint8)
    path = tmp_path / "demo.gif"
    make_gif["create_demo_gif"](table, [frame, frame], path, 5.0, 0.525)
    with Image.open(path) as gif:
        rgb = np.array(gif.convert("RGB"))

    # The gray frame must fill the square, including the rows aligned with the spines.
    frame_color = rgb[260, 100]
    filled = (rgb == frame_color).all(axis=2)
    black = rgb.max(axis=2) == 0
    image_rows = np.flatnonzero(filled[:, 15:75].all(axis=1))
    plot_rows = np.flatnonzero(black[:, 500:800].all(axis=1))
    top, bottom = image_rows[[0, -1]]
    np.testing.assert_allclose([top, bottom], plot_rows[[0, -1]], atol=1, rtol=0)
    image_width = filled[top, :350].sum()
    assert abs(image_width - (bottom - top + 1)) <= 1
