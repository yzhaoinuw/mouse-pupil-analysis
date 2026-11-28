"""Render fixed pilot examples beside existing U-Net, MEYE, and adapted masks."""

import argparse
import html
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
PILOT = REPO / "results" / "meye_pilot_2026-10-22"
SELECTED_IDS = ("000", "001", "009", "017", "025", "033", "041", "049", "057", "065", "073", "081")


def full_mask(mask, size, current=False):
    width, height = size
    if current:
        scale = 148 / max(size)
        w, h = round(width * scale), round(height * scale)
        left, top = (148 - w) // 2, (148 - h) // 2
        return cv2.resize(
            mask[top : top + h, left : left + w].astype(np.uint8),
            size,
            interpolation=cv2.INTER_NEAREST,
        )
    side = min(size)
    left, top, right, bottom = [
        round(v)
        for v in ((width - side) / 2, (height - side) / 2, (width + side) / 2, (height + side) / 2)
    ]
    result = np.zeros((height, width), dtype=np.uint8)
    result[top:bottom, left:right] = cv2.resize(
        mask.astype(np.uint8), (right - left, bottom - top), interpolation=cv2.INTER_NEAREST
    )
    return result


def render_arrays(source, masks):
    left, top = (source.width - 148) // 2, (source.height - 148) // 2
    box = (left, top, left + 148, top + 148)
    gray = np.asarray(source.crop(box))
    rgb = np.repeat(gray[..., None], 3, axis=2)
    overlays, binaries = [], []
    for index, mask in enumerate(masks):
        mapped = Image.fromarray(full_mask(mask, source.size, current=index == 0)).crop(box)
        binary = np.asarray(mapped) > 0
        overlay = rgb.copy()
        overlay[binary] = (0.58 * rgb[binary] + 0.42 * np.array([0, 220, 255])).astype(np.uint8)
        overlays.append(overlay)
        binaries.append(binary)
    return rgb, overlays, binaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=REPO / "images_test_prediction" / "meye_mouse_2025_finetuned_2026-10-31",
    )
    args = parser.parse_args()
    info = json.loads((args.model_dir / "run.json").read_text())
    if info["status"] != "complete":
        raise ValueError("Predictions must finish before rendering the review.")
    output = args.model_dir / "review"
    output.mkdir(exist_ok=True)
    entries = {item["id"]: item for item in json.loads((PILOT / "manifest.json").read_text())}
    titles = ("Input", "Existing U-Net (saved pilot)", "MEYE before adaptation", "MEYE fine-tuned")
    contact, contact_axes = plt.subplots(len(SELECTED_IDS), 4, figsize=(10, 2 * len(SELECTED_IDS)))
    cards = []
    for row, item_id in enumerate(SELECTED_IDS):
        item = entries[item_id]
        source_path = REPO / item["path"]
        relative = source_path.relative_to(REPO / "images_test")
        with np.load(PILOT / "probabilities" / f"{item_id}.npz") as saved:
            current = saved["current_unet"] > 0.5
            before = saved["meye_mouse_2025"][..., 0] > 0.5
        with Image.open(args.model_dir / "raw_masks" / relative) as mask_image:
            after = np.asarray(mask_image) > 0
        with Image.open(source_path) as image:
            original, overlays, binaries = render_arrays(
                image.convert("L"), (current, before, after)
            )
        figure, axes = plt.subplots(2, 4, figsize=(12, 7.5))
        axes[0, 0].imshow(original)
        axes[1, 0].text(
            0.03,
            0.9,
            "RAW PUPIL MASKS\n\nThreshold 0.5\nNo mask cleanup\nNo blink gating\n\nCentered 148-source-pixel view\nVisual review; no matched retrain",
            va="top",
            transform=axes[1, 0].transAxes,
            fontsize=10,
        )
        contact_axes[row, 0].imshow(original)
        for column in range(4):
            axes[0, column].set_title(titles[column], fontsize=10)
            if column:
                axes[0, column].imshow(overlays[column - 1])
                axes[1, column].imshow(binaries[column - 1], cmap="gray", vmin=0, vmax=1)
                contact_axes[row, column].imshow(overlays[column - 1])
            contact_axes[row, column].set_title(
                titles[column] if row == 0 else f"#{item_id}" if column == 0 else "", fontsize=8
            )
        for ax in axes.flat:
            ax.axis("off")
        figure.suptitle(f"#{item_id} {source_path.name}", fontsize=10)
        figure.subplots_adjust(
            left=0.02, right=0.99, top=0.88, bottom=0.04, hspace=0.35, wspace=0.08
        )
        figure.savefig(output / f"{item_id}.png", dpi=140, facecolor="white")
        plt.close(figure)
        cards.append(
            f'<article><h2>#{item_id} {html.escape(source_path.name)}</h2><a href="{item_id}.png"><img src="{item_id}.png" loading="lazy"></a></article>'
        )
    for ax in contact_axes.flat:
        ax.axis("off")
    contact.tight_layout()
    contact.savefig(output / "contact_sheet.png", dpi=120, facecolor="white")
    plt.close(contact)
    (output / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>MEYE adaptation review</title><style>body{font-family:Arial;background:#eee;margin:24px}article{background:white;padding:12px;margin:20px 0}h2{font-size:15px}img{max-width:100%;height:auto}</style><h1>MEYE pupil-only adaptation</h1><p>Fixed pilot IDs sampled every eight entries, including the reported failure and dilated-pupil failure. Threshold 0.5; no cleanup. U-Net predictions are reused from the saved pilot; our model was not retrained. This is visual review, not a matched accuracy comparison.</p>'
        + "".join(cards),
        encoding="utf-8",
    )
    (output / "selection.json").write_text(
        json.dumps(
            {
                "pilot_ids": SELECTED_IDS,
                "method": "Fixed every-eight pilot IDs plus original reported frame; not selected by post-adaptation performance",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("Rendered review:", output / "index.html", flush=True)


if __name__ == "__main__":
    main()
