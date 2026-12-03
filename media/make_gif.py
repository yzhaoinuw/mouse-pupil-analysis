"""Build the animated pupil-analysis demo used in the README."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from unittest.mock import patch

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import MaxNLocator
from PIL import Image, ImageDraw

# This script only writes a GIF; it never shows a window. Without this, pyplot picks
# an interactive backend at first figure creation and fails on any machine with no
# display or a broken Tk, such as a cluster node, a container, or SSH without X.
# Backend resolution is lazy, so setting it after the imports is still in time.
matplotlib.use("Agg")

MEDIA_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MEDIA_DIR.parent
DEFAULT_RUN_DIR = MEDIA_DIR / "readme_demo"
DEFAULT_CSV = DEFAULT_RUN_DIR / "pupil_analysis_for_gif.csv"
DEFAULT_OVERLAY_DIR = DEFAULT_RUN_DIR / "overlays"
DEFAULT_OUTPUT = MEDIA_DIR / "pupil_diameter_analysis_result_demo.gif"
DEFAULT_START_FRAME = 7107
DEFAULT_END_FRAME = 7375
DEFAULT_SAMPLE_EVERY = 1
DEFAULT_FPS = 5.0
DEFAULT_PRED_THRESHOLD = 0.525
MASK_TINT = 0.35
CONFIDENCE_CMAP = LinearSegmentedColormap.from_list(
    "pupil_confidence", ["#d7adff", "#9a70d1", "#684799"], N=255
)
REQUIRED_COLUMNS = {
    "image_name",
    "estimated_pupil_diameter",
    "pupil_center_x",
    "pupil_center_y",
    "eye_aspect_ratio",
}
LEGACY_COLUMNS = {
    "center_x_pixels": "pupil_center_x",
    "center_y_pixels": "pupil_center_y",
}
FRAME_NUMBER_PATTERN = re.compile(r"(\d+)(?=\.[^.]+$)")


def demo_confidence_colors(encoded: np.ndarray) -> np.ndarray:
    return CONFIDENCE_CMAP((encoded.astype(float) - 1) / 254, bytes=True)[:, :3]


def pad_demo_frame(image: np.ndarray) -> np.ndarray:
    """Center the entire source frame inside a square without resampling."""
    height, width = image.shape[:2]
    size = max(height, width)
    top = (size - height) // 2
    left = (size - width) // 2
    return np.pad(image, ((top, size - height - top), (left, size - width - left), (0, 0)))


def render_demo_overlay(
    original: Image.Image,
    confidence: np.ndarray,
    eye_contours: list[np.ndarray],
    center: tuple[float, float],
    tint: float,
) -> Image.Image:
    """Draw predictions on the original frame after undoing the model padding and resize."""
    from mouse_pupil_analysis.preprocessing import resize_scale

    width, height = original.size
    scale_x, scale_y, left, top = resize_scale(width, height, target_size=confidence.shape[1])
    resized_width = round(width * scale_x)
    resized_height = round(height * scale_y)
    content = Image.fromarray(confidence).crop(
        (left, top, left + resized_width, top + resized_height)
    )
    native_confidence = np.asarray(content.resize(original.size, Image.Resampling.NEAREST))

    rgb = np.array(original.convert("RGB"))
    mask = native_confidence > 0
    rgb[mask] = np.rint(
        (1 - tint) * rgb[mask] + tint * demo_confidence_colors(native_confidence[mask])
    )
    overlay = Image.fromarray(rgb)
    draw = ImageDraw.Draw(overlay)
    for contour in eye_contours:
        native = np.rint((contour - (left, top)) / (scale_x, scale_y)).astype(int)
        points = [tuple(point) for point in native]
        draw.line(points + points[:1], fill="cyan", width=1)
    if np.isfinite(center).all():
        x, y = map(round, center)
        draw.line((x - 5, y, x + 5, y), fill="#00aaaa", width=2)
        draw.line((x, y - 5, x, y + 5), fill="#00aaaa", width=2)
    return overlay


def _save_demo_overlays(
    image_frames,
    confidence_maps,
    output_mask_dir,
    mask_transparency,
    *,
    tracking_dataframe,
    eye_contours,
    **_diagnostic_layers,
) -> None:
    centers = tracking_dataframe.set_index("image_name")[["center_x_pixels", "center_y_pixels"]]
    output_mask_dir.mkdir(parents=True, exist_ok=True)
    for frame in image_frames:
        name = frame.image_path.name
        with Image.open(frame.image_path) as original:
            overlay = render_demo_overlay(
                original,
                confidence_maps[name],
                eye_contours.get(name, []),
                tuple(centers.loc[name]),
                mask_transparency,
            )
        overlay.save(output_mask_dir / name)


def prepare_demo_inputs(image_dir: Path, output_dir: Path, acquisition_fps: float):
    """Run the installed beta pipeline and render the demo on the supplied frames."""
    from mouse_pupil_analysis import analyze_frames

    with patch("mouse_pupil_analysis.pupil_predictions._save_mask_overlays", _save_demo_overlays):
        return analyze_frames(
            image_dir,
            result_dir=output_dir,
            output_mask_dir=output_dir / "overlays",
            calculate_velocity=True,
            acquisition_fps=acquisition_fps,
            mask_transparency=MASK_TINT,
            num_workers=0,
        )


def build_demo_gif_palette() -> Image.Image:
    """Preserve grayscale detail and the confidence continuum in the GIF."""
    grayscale = [
        (value, value, value) for value in np.rint(np.linspace(0, 255, 80)).astype(np.uint8)
    ]

    confidence_colors = [
        tuple(rgb[:3]) for rgb in CONFIDENCE_CMAP(np.linspace(0, 1, 40), bytes=True)
    ]

    overlay_colors = []
    for heatmap_color in CONFIDENCE_CMAP(np.linspace(0, 1, 6), bytes=True)[:, :3]:
        for gray in np.linspace(0, 255, 16):
            overlay_colors.append(
                tuple(
                    int(round((1 - MASK_TINT) * gray + MASK_TINT * heatmap_channel))
                    for heatmap_channel in heatmap_color
                )
            )

    plot_colors = [
        (43, 108, 176),
        (107, 70, 193),
        (221, 107, 32),
        (75, 85, 99),
        (156, 163, 175),
        (0, 139, 139),
        (0, 255, 255),
        (0, 170, 170),
        (15, 118, 110),
    ]
    colors = grayscale + confidence_colors + overlay_colors + plot_colors
    colors.extend([(255, 255, 255)] * (256 - len(colors)))

    palette_image = Image.new("P", (1, 1))
    palette_image.putpalette([channel for color in colors for channel in color])
    return palette_image


class DemoGifWriter(PillowWriter):
    """Pillow writer with a fixed palette suited to the demo figure."""

    def finish(self) -> None:
        palette_image = build_demo_gif_palette()
        frames = [
            frame.convert("RGB").quantize(
                palette=palette_image,
                dither=Image.Dither.NONE,
            )
            for frame in self._frames
        ]
        frames[0].save(
            self.outfile,
            save_all=True,
            append_images=frames[1:],
            duration=int(1000 / self.fps),
            loop=0,
            optimize=False,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create the animated README demo from unified pupil-analysis outputs."
    )
    parser.add_argument("--csv_path", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--overlay_dir", type=Path, default=DEFAULT_OVERLAY_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--start_frame", type=int, default=DEFAULT_START_FRAME)
    parser.add_argument("--end_frame", type=int, default=DEFAULT_END_FRAME)
    parser.add_argument("--sample_every", type=int, default=DEFAULT_SAMPLE_EVERY)
    parser.add_argument("--fps", type=float, default=DEFAULT_FPS)
    parser.add_argument("--pred_thresh", type=float, default=DEFAULT_PRED_THRESHOLD)
    return parser.parse_args()


def frame_number_from_name(image_name: str) -> int:
    match = FRAME_NUMBER_PATTERN.search(Path(str(image_name)).name)
    if match is None:
        raise ValueError(f"Could not read a frame number from {image_name!r}.")
    return int(match.group(1))


def padded_limits(
    *series: np.ndarray, padding_fraction: float = 0.08, minimum_padding: float = 0.5
) -> tuple[float, float]:
    finite_values = np.concatenate([values[np.isfinite(values)] for values in series])
    if finite_values.size == 0:
        return 0.0, 1.0

    lower = float(finite_values.min())
    upper = float(finite_values.max())
    span = upper - lower
    padding = max(span * padding_fraction, minimum_padding)
    return lower - padding, upper + padding


def diagnostic_segment(values: np.ndarray, rejected: np.ndarray) -> np.ndarray:
    """Keep rejected samples and one accepted endpoint on each side."""
    visible = rejected.copy()
    visible[:-1] |= rejected[1:]
    visible[1:] |= rejected[:-1]
    return np.where(visible, values, np.nan)


def load_demo_data(
    csv_path: Path,
    overlay_dir: Path,
    start_frame: int,
    end_frame: int,
    sample_every: int,
) -> tuple[pd.DataFrame, list[np.ndarray]]:
    if sample_every < 1:
        raise ValueError("--sample_every must be at least 1.")
    if start_frame > end_frame:
        raise ValueError("--start_frame must be less than or equal to --end_frame.")

    dataframe = pd.read_csv(csv_path)
    dataframe.rename(
        columns={old: new for old, new in LEGACY_COLUMNS.items() if new not in dataframe},
        inplace=True,
    )
    if "pupil_diameter_input_pixels" in dataframe:
        dataframe["estimated_pupil_diameter"] = dataframe["pupil_diameter_input_pixels"]
    missing_columns = sorted(REQUIRED_COLUMNS.difference(dataframe.columns))
    if missing_columns:
        raise ValueError(f"{csv_path} is missing required columns: {', '.join(missing_columns)}")

    dataframe = dataframe.copy()
    dataframe["frame_number"] = dataframe["image_name"].map(frame_number_from_name)
    dataframe = dataframe.loc[dataframe["frame_number"].between(start_frame, end_frame)].iloc[
        ::sample_every
    ]
    dataframe = dataframe.reset_index(drop=True)
    if len(dataframe) < 2:
        raise ValueError(
            "The requested frame range and sampling interval produced fewer than two frames."
        )

    images: list[np.ndarray] = []
    for image_name in dataframe["image_name"]:
        image_path = overlay_dir / image_name
        if not image_path.is_file():
            raise FileNotFoundError(f"Missing overlay image: {image_path}")
        with Image.open(image_path) as image:
            images.append(np.asarray(image.convert("RGB")))

    return dataframe, images


def create_demo_gif(
    dataframe: pd.DataFrame,
    images: list[np.ndarray],
    output_path: Path,
    fps: float,
    pred_thresh: float,
) -> None:
    if fps <= 0:
        raise ValueError("--fps must be positive.")
    if not 0 < pred_thresh < 1:
        raise ValueError("--pred_thresh must be between 0 and 1.")

    frame_numbers = dataframe["frame_number"].to_numpy(dtype=float)
    diameters = dataframe["estimated_pupil_diameter"].to_numpy(dtype=float)
    center_x = dataframe["pupil_center_x"].to_numpy(dtype=float)
    center_y = dataframe["pupil_center_y"].to_numpy(dtype=float)
    eye_ratio = dataframe["eye_aspect_ratio"].to_numpy(dtype=float)
    diagnostic_columns = {
        "tracking_status",
        "raw_center_x_pixels",
        "raw_center_y_pixels",
    }
    has_diagnostics = diagnostic_columns.issubset(dataframe.columns)
    rejected_center_x = np.full(len(dataframe), np.nan)
    rejected_center_y = np.full(len(dataframe), np.nan)
    if has_diagnostics:
        rejected = dataframe["tracking_status"].astype(str).eq("invalid").to_numpy()
        raw_center_x = dataframe["raw_center_x_pixels"].to_numpy(dtype=float)
        raw_center_y = dataframe["raw_center_y_pixels"].to_numpy(dtype=float)
        rejected_center_x = diagnostic_segment(raw_center_x, rejected)
        rejected_center_y = diagnostic_segment(raw_center_y, rejected)
    has_rejected_diagnostics = bool(
        np.isfinite(rejected_center_x).any() or np.isfinite(rejected_center_y).any()
    )

    figure = plt.figure(figsize=(8.5, 5.2), layout="constrained")
    outer_grid = figure.add_gridspec(1, 2, width_ratios=(1.0, 1.7))
    image_axis = figure.add_subplot(outer_grid[0, 0])
    trace_grid = outer_grid[0, 1].subgridspec(
        5,
        1,
        height_ratios=(0.8, 1.0, 1.0, 1.0, 0.55),
        hspace=0.10,
    )
    diameter_axis = figure.add_subplot(trace_grid[1, 0])
    center_axis = figure.add_subplot(trace_grid[2, 0], sharex=diameter_axis)
    eye_axis = figure.add_subplot(trace_grid[3, 0], sharex=diameter_axis)
    trace_axes = (diameter_axis, center_axis, eye_axis)

    square_frames = [pad_demo_frame(image) for image in images]
    image_display = image_axis.imshow(square_frames[0])
    image_title = image_axis.set_title("", fontsize=11)
    image_axis.axis("off")
    confidence_axis = image_axis.inset_axes([0.08, -0.105, 0.42, 0.035])
    confidence_colorbar = figure.colorbar(
        ScalarMappable(
            norm=Normalize(vmin=pred_thresh, vmax=1.0),
            cmap=CONFIDENCE_CMAP,
        ),
        cax=confidence_axis,
        orientation="horizontal",
    )
    confidence_colorbar.set_ticks([pred_thresh, 1.0])
    confidence_colorbar.set_ticklabels([f"{pred_thresh:g}", "1.0"])
    confidence_colorbar.ax.tick_params(labelsize=7, length=2, pad=1)
    confidence_colorbar.outline.set_linewidth(0.6)
    image_axis.text(
        0.29,
        -0.045,
        "Confidence",
        transform=image_axis.transAxes,
        ha="center",
        va="center",
        fontsize=8,
    )
    image_axis.plot(
        [0.63],
        [-0.055],
        marker="+",
        color="#008b8b",
        markersize=9,
        markeredgewidth=1.5,
        linestyle="None",
        transform=image_axis.transAxes,
        clip_on=False,
    )
    image_axis.text(
        0.68,
        -0.055,
        "Pupil center",
        transform=image_axis.transAxes,
        ha="left",
        va="center",
        fontsize=8,
    )
    image_axis.plot(
        [0.605, 0.655],
        [-0.11, -0.11],
        color="#008b8b",
        linewidth=1.5,
        transform=image_axis.transAxes,
        clip_on=False,
    )
    image_axis.text(
        0.68,
        -0.11,
        "Eye outline",
        transform=image_axis.transAxes,
        ha="left",
        va="center",
        fontsize=8,
    )

    (diameter_line,) = diameter_axis.plot([], [], color="#2b6cb0", linewidth=2.2)
    (diameter_dot,) = diameter_axis.plot([], [], "o", color="#2b6cb0", markersize=5)
    diameter_axis.set_ylabel("Diameter (px)")
    diameter_axis.set_title("Pupil and Eye Measurements", fontsize=12)
    diameter_axis.set_ylim(*padded_limits(diameters))

    (center_x_line,) = center_axis.plot([], [], color="#6b46c1", linewidth=2.0, label="x center")
    (center_y_line,) = center_axis.plot([], [], color="#dd6b20", linewidth=2.0, label="y center")
    (rejected_center_x_line,) = center_axis.plot(
        [],
        [],
        color="#6b46c1",
        linewidth=1.8,
        linestyle="--",
        alpha=0.85,
        label="rejected estimate" if has_rejected_diagnostics else "_nolegend_",
    )
    (rejected_center_y_line,) = center_axis.plot(
        [],
        [],
        color="#dd6b20",
        linewidth=1.8,
        linestyle="--",
        alpha=0.85,
    )
    (center_x_dot,) = center_axis.plot([], [], "o", color="#6b46c1", markersize=5)
    (center_y_dot,) = center_axis.plot([], [], "o", color="#dd6b20", markersize=5)
    center_axis.set_ylabel("Center (px)")
    center_axis.set_ylim(*padded_limits(center_x, center_y, rejected_center_x, rejected_center_y))
    center_axis.legend(
        loc="center right",
        frameon=False,
        ncols=3 if has_rejected_diagnostics else 2,
        fontsize=7 if has_rejected_diagnostics else 8,
        handlelength=1.7,
        columnspacing=0.9,
    )

    (eye_ratio_line,) = eye_axis.plot([], [], color="#0f766e", linewidth=2.0)
    (eye_ratio_dot,) = eye_axis.plot([], [], "o", color="#0f766e", markersize=5)
    eye_axis.set_ylabel("Eye height / width")
    eye_axis.set_xlabel("Frame")
    eye_lower, eye_upper = padded_limits(eye_ratio, minimum_padding=0.02)
    eye_axis.set_ylim(max(0.0, eye_lower), eye_upper)

    cursor_lines = []
    for axis in trace_axes:
        axis.set_xlim(float(frame_numbers.min()), float(frame_numbers.max()))
        axis.grid(color="#9ca3af", alpha=0.25, linewidth=0.7)
        axis.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        cursor_lines.append(
            axis.axvline(frame_numbers[0], color="#4b5563", alpha=0.45, linewidth=1.0)
        )
    diameter_axis.tick_params(labelbottom=False)
    center_axis.tick_params(labelbottom=False)

    def update(frame_index: int):
        current_slice = slice(0, frame_index + 1)
        current_frame = frame_numbers[frame_index]

        image_display.set_array(square_frames[frame_index])
        image_title.set_text(f"Frame {int(current_frame)}")

        diameter_line.set_data(frame_numbers[current_slice], diameters[current_slice])
        diameter_dot.set_data([current_frame], [diameters[frame_index]])

        center_x_line.set_data(frame_numbers[current_slice], center_x[current_slice])
        center_y_line.set_data(frame_numbers[current_slice], center_y[current_slice])
        rejected_center_x_line.set_data(
            frame_numbers[current_slice], rejected_center_x[current_slice]
        )
        rejected_center_y_line.set_data(
            frame_numbers[current_slice], rejected_center_y[current_slice]
        )
        center_x_dot.set_data([current_frame], [center_x[frame_index]])
        center_y_dot.set_data([current_frame], [center_y[frame_index]])

        eye_ratio_line.set_data(frame_numbers[current_slice], eye_ratio[current_slice])
        eye_ratio_dot.set_data([current_frame], [eye_ratio[frame_index]])

        for cursor_line in cursor_lines:
            cursor_line.set_xdata([current_frame, current_frame])

        return [
            image_display,
            image_title,
            diameter_line,
            diameter_dot,
            center_x_line,
            center_y_line,
            rejected_center_x_line,
            rejected_center_y_line,
            center_x_dot,
            center_y_dot,
            eye_ratio_line,
            eye_ratio_dot,
            *cursor_lines,
        ]

    update(0)
    figure.canvas.draw()
    figure.set_layout_engine("none")
    # Match the square panel to the top and bottom spines of the plot stack.
    bottom = eye_axis.get_position().y0
    height = diameter_axis.get_position().y1 - bottom
    width = height * figure.get_figheight() / figure.get_figwidth()
    image_axis.set_position([image_axis.get_position().x0, bottom, width, height])

    animation = FuncAnimation(
        figure,
        update,
        frames=len(images),
        interval=1000.0 / fps,
        blit=True,
        repeat_delay=1000,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    animation.save(
        output_path,
        writer=DemoGifWriter(fps=fps),
        dpi=100,
        savefig_kwargs={"facecolor": "white"},
    )
    plt.close(figure)


def main() -> None:
    args = parse_args()
    dataframe, images = load_demo_data(
        csv_path=args.csv_path,
        overlay_dir=args.overlay_dir,
        start_frame=args.start_frame,
        end_frame=args.end_frame,
        sample_every=args.sample_every,
    )
    create_demo_gif(dataframe, images, args.output, args.fps, args.pred_thresh)
    print(
        f"Saved {len(images)}-frame animated GIF to {args.output} "
        f"(source frames {int(dataframe['frame_number'].iloc[0])}-"
        f"{int(dataframe['frame_number'].iloc[-1])})."
    )


if __name__ == "__main__":
    main()
