"""Local raw-mask MEYE pilot; run with the pupil_tracking environment Python."""

# ruff: noqa: E402

import csv
import hashlib
import html
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "results" / "meye_pilot_2026-10-22"
sys.path.insert(0, str(ROOT / "tf_deps"))
sys.path.insert(1, str(ROOT / "deps"))
sys.path.insert(2, str(REPO))
os.environ["KERAS_BACKEND"] = "tensorflow"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
import torch
from PIL import Image

from mouse_pupil_analysis.preprocessing import resize_with_pad
from mouse_pupil_analysis.pupil_predictions import find_default_checkpoint, load_unet_checkpoint

TARGET = "HQL090_sleep251012_003_eye_31866.png"
MODEL_NAMES = ("current_unet", "meye_mouse_2025", "meye_published_2022")
TITLES = ("Current U-Net", "MEYE mouse-only 2025", "MEYE published 2022")
THRESHOLDS = (0.25, 0.5, 0.75)


def select_inputs():
    paths = set()
    groups = []
    for folder in sorted((REPO / "images_test").iterdir()):
        if not folder.is_dir() or any(
            word in folder.name.lower() for word in ("predicted", "preview", "result")
        ):
            continue
        files = sorted(folder.glob("*.png"))
        if files:
            groups.append((folder.name, len(files)))
            for idx in np.linspace(0, len(files) - 1, min(8, len(files))).round().astype(int):
                paths.add(files[idx])
    target = REPO / "images_test" / "images_test_hyunseok" / TARGET
    files = sorted(target.parent.glob("*.png"))
    index = files.index(target)
    paths.update(files[max(0, index - 2) : index + 3])
    ordered = [target] + sorted(paths - {target})
    return ordered, groups


def centered_box(size, side=None):
    width, height = size
    side = min(width, height) if side is None else min(side, width, height)
    return tuple(
        int(round(value))
        for value in (
            (width - side) / 2,
            (height - side) / 2,
            (width + side) / 2,
            (height + side) / 2,
        )
    )


def model_to_source(array, size, kind, nearest=False):
    width, height = size
    interpolation = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
    if kind == "current_unet":
        scale = 148 / max(width, height)
        new_width, new_height = round(width * scale), round(height * scale)
        left, top = (148 - new_width) // 2, (148 - new_height) // 2
        content = array[top : top + new_height, left : left + new_width]
        return cv2.resize(content, (width, height), interpolation=interpolation)
    left, top, right, bottom = centered_box(size)
    canvas = np.zeros((height, width), dtype=array.dtype)
    canvas[top:bottom, left:right] = cv2.resize(
        array, (right - left, bottom - top), interpolation=interpolation
    )
    return canvas


def shape_metrics(probability, threshold):
    mask = (probability > threshold).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    foreground = int(mask.sum())
    return {
        "threshold": threshold,
        "foreground_pixels_native": foreground,
        "foreground_fraction_native": foreground / mask.size,
        "component_count": count - 1,
        "components_ge_3px": int((areas >= 3).sum()),
        "largest_component_fraction": float(areas.max() / foreground) if foreground else 0.0,
        "mean_probability_inside": float(probability[mask > 0].mean()) if foreground else 0.0,
    }


def display_data(source, probabilities, kind, side=None):
    box = centered_box(source.size, side)
    background = np.asarray(source.crop(box).resize((200, 200), Image.Resampling.BILINEAR))
    mask_full = model_to_source((probabilities > 0.5).astype(np.uint8), source.size, kind, True)
    left, top, right, bottom = box
    mask = cv2.resize(
        mask_full[top:bottom, left:right], (200, 200), interpolation=cv2.INTER_NEAREST
    )
    rgb = np.repeat(background[:, :, None], 3, axis=2)
    overlay = rgb.copy()
    overlay[mask > 0] = (0.58 * rgb[mask > 0] + 0.42 * np.array([0, 220, 255])).astype(np.uint8)
    return rgb, overlay, np.repeat((mask * 255)[:, :, None], 3, axis=2)


def save_detail(source, predictions, name, destination, side=None):
    fig, axes = plt.subplots(2, 4, figsize=(12, 7.5))
    original, _, _ = display_data(source, predictions[0], MODEL_NAMES[0], side)
    axes[0, 0].imshow(original)
    axes[0, 0].set_title("Input image")
    axes[1, 0].text(
        0.03,
        0.9,
        "RAW MASK COMPARISON\n\nThreshold: 0.5\nNo component selection\nNo opening / closing\nNo ellipse fitting\nNo eye/blink gating\n\nWhite = predicted pupil\nCyan = same mask on image",
        va="top",
        fontsize=10,
        transform=axes[1, 0].transAxes,
    )
    for index, (kind, title, p) in enumerate(zip(MODEL_NAMES, TITLES, predictions), start=1):
        _, overlay, binary = display_data(source, p, kind, side)
        axes[0, index].imshow(overlay)
        axes[0, index].set_title(title)
        axes[1, index].imshow(binary)
        metrics = shape_metrics(p, 0.5)
        axes[1, index].set_title(
            f"Raw mask; {metrics['component_count']} components\n"
            f"largest contains {metrics['largest_component_fraction']:.1%} of foreground",
            fontsize=9,
        )
    for ax in axes.flat:
        ax.axis("off")
    fig.suptitle(name, fontsize=11)
    fig.subplots_adjust(left=0.02, right=0.99, top=0.88, bottom=0.04, hspace=0.4, wspace=0.08)
    fig.savefig(destination, dpi=145, facecolor="white")
    plt.close(fig)


def main():
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    paths, groups = select_inputs()
    for directory in ("probabilities", "masks", "comparisons", "contact_sheets"):
        (ROOT / directory).mkdir(exist_ok=True)
    manifest = []
    for i, path in enumerate(paths):
        with Image.open(path) as im:
            manifest.append(
                {
                    "id": f"{i:03d}",
                    "path": str(path.relative_to(REPO)),
                    "width": im.width,
                    "height": im.height,
                }
            )
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    checkpoint = find_default_checkpoint()
    current = load_unet_checkpoint(checkpoint, device)
    meye_models = [
        tf.keras.models.load_model(ROOT / "models" / filename, compile=False)
        for filename in ("meye-2025-03-12-Offline.h5", "meye-2022-01-24.h5")
    ]
    print(f"Selected {len(paths)} frames from {len(groups)} input directories.", flush=True)
    print(
        "Models:",
        [(m.input_shape, m.output_shape, m.count_params()) for m in meye_models],
        flush=True,
    )
    all_predictions = []
    all_tags = []
    elapsed = np.zeros(3)
    for offset in range(0, len(paths), 8):
        batch = paths[offset : offset + 8]
        images = [Image.open(path).convert("L") for path in batch]
        x = np.stack([np.asarray(resize_with_pad(im), dtype=np.float32) / 255 for im in images])
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            ours = (
                torch.sigmoid(current(torch.from_numpy(x[:, None]).to(device))).cpu().numpy()[:, 0]
            )
        elapsed[0] += time.perf_counter() - start
        predicted = []
        tags = []
        for j, model in enumerate(meye_models):
            size = tuple(model.input_shape[1:3])
            xx = (
                np.stack(
                    [
                        np.asarray(im.crop(centered_box(im.size)).resize(size), dtype=np.float32)
                        for im in images
                    ]
                )[:, :, :, None]
                / 255
            )
            start = time.perf_counter()
            maps, classification = model(xx, training=False)
            predicted.append(np.asarray(maps))
            tags.append(np.asarray(classification))
            elapsed[j + 1] += time.perf_counter() - start
        for n, (path, source) in enumerate(zip(batch, images)):
            index = offset + n
            pupil_maps = (ours[n], predicted[0][n, :, :, 0], predicted[1][n, :, :, 0])
            assert all(np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1 for p in pupil_maps)
            np.savez_compressed(
                ROOT / "probabilities" / f"{index:03d}.npz",
                current_unet=pupil_maps[0],
                meye_mouse_2025=predicted[0][n],
                meye_published_2022=predicted[1][n],
            )
            for kind, p in zip(MODEL_NAMES, pupil_maps):
                Image.fromarray((p > 0.5).astype(np.uint8) * 255).save(
                    ROOT / "masks" / f"{index:03d}_{kind}.png"
                )
            all_predictions.append(pupil_maps)
            all_tags.append([tags[0][n].tolist(), tags[1][n].tolist()])
        print(f"Predicted {offset + len(batch)}/{len(paths)}", flush=True)

    rows = []
    for index, (path, pupil_maps) in enumerate(zip(paths, all_predictions)):
        for j, (kind, p) in enumerate(zip(MODEL_NAMES, pupil_maps)):
            for threshold in THRESHOLDS:
                rows.append(
                    {
                        "id": f"{index:03d}",
                        "source": str(path.relative_to(REPO)),
                        "model": kind,
                        **shape_metrics(p, threshold),
                    }
                )
        with Image.open(path) as im:
            source = im.convert("L")
            save_detail(source, pupil_maps, path.name, ROOT / "comparisons" / f"{index:03d}.png")
            if path.name == TARGET:
                save_detail(
                    source,
                    pupil_maps,
                    path.name + " | centered 148-pixel detail",
                    ROOT / "target_comparison.png",
                    side=148,
                )
    with (ROOT / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for page_start in range(0, len(paths), 8):
        page = paths[page_start : page_start + 8]
        fig, axes = plt.subplots(len(page), 4, figsize=(11, len(page) * 2.8), squeeze=False)
        for local, path in enumerate(page):
            index = page_start + local
            with Image.open(path) as im:
                source = im.convert("L")
                original, _, _ = display_data(source, all_predictions[index][0], MODEL_NAMES[0])
                axes[local, 0].imshow(original)
                axes[local, 0].set_title(f"#{index:03d}: " + path.stem[:40], fontsize=7)
                for j, (kind, title, p) in enumerate(
                    zip(MODEL_NAMES, TITLES, all_predictions[index]), start=1
                ):
                    _, overlay, binary = display_data(source, p, kind)
                    axes[local, j].imshow(np.vstack((overlay, binary)))
                    axes[local, j].set_title(
                        title if local == 0 else "overlay / raw mask", fontsize=8
                    )
        for ax in axes.flat:
            ax.axis("off")
        fig.suptitle("All raw masks at threshold 0.5; no cleanup", fontsize=12)
        fig.tight_layout()
        fig.savefig(ROOT / "contact_sheets" / f"page_{page_start // 8 + 1:02d}.png", dpi=120)
        plt.close(fig)
    summary = {
        "frames": len(paths),
        "input_groups": groups,
        "threshold_primary": 0.5,
        "threshold_diagnostics": THRESHOLDS,
        "postprocessing": "none",
        "source_roi": "MEYE: largest centered square; resize using Pillow default bicubic; grayscale /255",
        "current_preprocessing": "unchanged full-frame resize-and-pad 148 x 148, bilinear /255",
        "channels": "MEYE pupil channel 0 per upstream notebook; 2025 channel 1 saved but unused",
        "current_device": str(device),
        "meye_device": "TensorFlow CPU",
        "inference_seconds_including_first_batch": dict(zip(MODEL_NAMES, elapsed.tolist())),
        "versions": {
            "tensorflow": tf.__version__,
            "keras": tf.keras.__version__,
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
        "models": [
            {
                "file": path.name,
                "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            for path in [checkpoint, *(ROOT / "models").glob("*.h5")]
        ],
        "tags": all_tags,
        "limitation": "Unlabeled convenience sample; no accuracy estimate or threshold calibration.",
    }
    (ROOT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    cards = []
    for index, path in enumerate(paths):
        cards.append(
            f"<article><h2>#{index:03d} {html.escape(path.name)}</h2>"
            f'<a href="comparisons/{index:03d}.png"><img loading="lazy" '
            f'src="comparisons/{index:03d}.png"></a></article>'
        )
    (ROOT / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>MEYE raw-mask pilot</title>'
        "<style>body{font-family:Arial;margin:24px;background:#eee}article{background:white;padding:12px;margin:20px 0}"
        "img{max-width:100%;height:auto}h2{font-size:15px}</style>"
        "<h1>MEYE raw-mask comparison</h1><p>Threshold 0.5. No morphology, component filtering, ellipse fitting, or blink gating. "
        "These frames have no reference labels; this is visual assessment, not an accuracy benchmark.</p>"
        + "".join(cards),
        encoding="utf-8",
    )
    print("Finished:", ROOT / "index.html", flush=True)
    print(
        "Summary:",
        json.dumps(
            {
                key: summary[key]
                for key in ("frames", "current_device", "inference_seconds_including_first_batch")
            }
        ),
        flush=True,
    )


def render_saved():
    """Refresh figures from recorded predictions, without rerunning inference."""
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    for item in manifest:
        arrays = np.load(ROOT / "probabilities" / f"{item['id']}.npz")
        predictions = tuple(
            arrays[kind][:, :, 0] if arrays[kind].ndim == 3 else arrays[kind]
            for kind in MODEL_NAMES
        )
        path = REPO / item["path"]
        with Image.open(path) as im:
            source = im.convert("L")
            save_detail(source, predictions, path.name, ROOT / "comparisons" / f"{item['id']}.png")
            if path.name == TARGET:
                save_detail(
                    source,
                    predictions,
                    path.name + " | centered 148-pixel detail",
                    ROOT / "target_comparison.png",
                    side=148,
                )
    print("Rendered recorded comparisons:", len(manifest), flush=True)


if __name__ == "__main__":
    if "--render-only" in sys.argv:
        render_saved()
    else:
        main()
