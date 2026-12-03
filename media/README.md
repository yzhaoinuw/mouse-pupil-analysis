# README Demo GIF

This folder owns the animated pupil-analysis demo shown in the repository README:

- `pupil_diameter_analysis_result_demo.gif` is the promoted, tracked asset.
- `make_gif.py` builds the animation from the beta analysis CSV and its overlay images.

The local default source is deliberately minimal and gitignored:

```text
media/readme_demo/
  pupil_analysis_for_gif.csv
  overlays/                    # the 90 PNGs used by the promoted animation
```

Running `python media\make_gif.py` with no arguments rebuilds the promoted GIF from this
source. Large source recordings belong in `videos/`; alternate candidates and full analysis
runs are not part of the maintained demo workspace.

Run the commands below from the repository root. The script resolves its default paths relative
to the repository rather than the current working directory.

Activate the project environment first:

```powershell
conda activate pupil_tracking
```

## 1. Create the source analysis

Use the installed beta and a directory of consecutive source frames. The
helper runs the beta's normal analysis and draws the mask, center, and eye
outline on the original frames. The GIF fits each full frame into a square
panel aligned with the plots. Darker purple indicates higher pupil confidence.

```python
from pathlib import Path
from media.make_gif import prepare_demo_inputs

result = prepare_demo_inputs(
    Path(r"C:\path\to\eye_demo\frames"),
    Path(r"C:\path\to\eye_demo\results"),
    acquisition_fps=97,
)
print(result.csv_path)
```

Use the recording's actual acquisition rate. The source analysis runs on
consecutive frames before the animation samples the CSV.
The promoted demo uses the same 90 displayed frames from source frames
7107–7375, analyzed at 97 Hz and shown at 5 frames per second.

The CSV must contain:

- `image_name`
- `estimated_pupil_diameter`
- `pupil_center_x`
- `pupil_center_y`
- `eye_aspect_ratio`

Each `image_name` must also exist in the overlay folder. The demo plots eye
height divided by width.

## 2. Build a candidate GIF

Pass the analysis outputs explicitly when working on a new recording:

```powershell
python media\make_gif.py `
    --csv_path C:\path\to\eye_demo\results\eye_pupil_analysis.csv `
    --overlay_dir C:\path\to\eye_demo\overlays `
    --output C:\path\to\eye_demo\pupil_demo_candidate.gif `
    --start_frame 200 `
    --end_frame 2100 `
    --sample_every 20 `
    --fps 10 `
    --pred_thresh 0.525
```

The selected range and sampling interval must produce at least two frames. The main controls are:

| Option | Meaning | Default |
| --- | --- | ---: |
| `--start_frame` | First source-frame number eligible for the GIF | `7107` |
| `--end_frame` | Last source-frame number eligible for the GIF | `7375` |
| `--sample_every` | Keep every Nth eligible analysis row | `1` |
| `--fps` | GIF playback rate | `5` |
| `--pred_thresh` | Lower bound shown on the confidence legend | `0.525` |

Run `python media\make_gif.py --help` for the full interface.

## Use editable defaults

To use the local defaults, edit `DEFAULT_CSV`, `DEFAULT_OVERLAY_DIR`, and `DEFAULT_OUTPUT` near
the top of `make_gif.py`, then run the file directly. Its `if __name__ == "__main__":` block
invokes the same command-line workflow, so the generated animation behaves identically.

## 3. Review and promote

Inspect the entire candidate before replacing the tracked demo. Check that:

- The animation covers a useful pupil-size or motion transition.
- The mask confidence, center marker, and traces stay aligned.
- Playback is smooth and the file size is reasonable for GitHub.
- Frame sampling does not hide important quality-control events.

After review, regenerate directly to `media/pupil_diameter_analysis_result_demo.gif` or copy the approved candidate there. Keep large source videos, analysis outputs, and rejected candidates outside Git; only the selected README asset is intentionally tracked.
