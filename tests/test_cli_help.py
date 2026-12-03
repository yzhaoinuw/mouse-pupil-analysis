# -*- coding: utf-8 -*-
"""
Created on Mon Jan 26 17:14:01 2026

@author: yzhao
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mouse_pupil_analysis import analyze_frames
from mouse_pupil_analysis.run_pupil_analysis import build_parser

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REMOVED_SELECTION_FLAGS = [
    "--raw-segmentation",
    "--raw_segmentation",
    "--prefer_geometry_component",
    "--prefer-geometry-component",
    "--prefer_central_component",
]


def _console_script(name: str) -> Path:
    """Return a console-script path from the active Python environment."""
    executable_dir = Path(sys.executable).parent
    if sys.platform == "win32":
        return executable_dir / "Scripts" / f"{name}.exe"
    return executable_dir / name


def test_cli_help_runs():
    # Uses the console-script entrypoint advertised in the README.
    proc = subprocess.run(
        [_console_script("run-pupil-analysis"), "--help"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--show-all-heads" in proc.stdout
    assert "--geometry-head-only" not in proc.stdout
    assert all(flag not in proc.stdout for flag in REMOVED_SELECTION_FLAGS)


def test_training_script_help_runs():
    proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "training" / "run_train.py"), "--help"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=PROJECT_ROOT,
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize("flag", REMOVED_SELECTION_FLAGS)
def test_cli_rejects_removed_selection_flags(flag, capsys):
    with pytest.raises(SystemExit) as error:
        build_parser().parse_args(["--image_dir", "frames", flag])
    assert error.value.code == 2
    assert f"unrecognized arguments: {flag}" in capsys.readouterr().err


def test_cli_uses_default_checkpoint_selection(tmp_path):
    frames = PROJECT_ROOT / "sample_data" / "unlabeled_frames" / "recording_250530"
    result_dir = tmp_path / "cli_results"
    command = [
        _console_script("run-pupil-analysis"),
        "--image_dir",
        frames,
        "--result_dir",
        result_dir,
        "--num_workers",
        "0",
    ]
    proc = subprocess.run(command, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert "Geometry-based component selection: True." in proc.stderr

    expected = analyze_frames(
        frames,
        result_dir=tmp_path / "api_results",
        num_workers=0,
    ).analysis_table
    actual = pd.read_csv(next(result_dir.glob("*.csv")))
    assert actual.image_name.tolist() == expected.image_name.tolist()
    np.testing.assert_allclose(
        actual.estimated_pupil_diameter, expected.estimated_pupil_diameter, rtol=0, atol=1e-12
    )
