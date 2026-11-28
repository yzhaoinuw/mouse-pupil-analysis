"""Run pretrained or adapted MEYE on original test PNGs, retaining raw masks and overlays."""

# ruff: noqa: E402

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PILOT = REPO / "results" / "meye_pilot_2026-10-22"
sys.path.insert(0, str(PILOT / "tf_deps"))
sys.path.insert(1, str(PILOT / "deps"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
from checkpoint_io import load_checkpoint
from PIL import Image

MODELS = {
    "meye_mouse_2025": "meye-2025-03-12-Offline.h5",
    "meye_published_2022": "meye-2022-01-24.h5",
}
GENERATED_PREFIXES = ("predicted_masks", "central_component_preview", "results", "preview")


def input_groups(input_root):
    """Exclude historical derived folders; retain original PNG subdirectories."""
    groups = []
    for directory in sorted(input_root.iterdir()):
        if not directory.is_dir() or directory.name.lower().startswith(GENERATED_PREFIXES):
            continue
        paths = sorted(p for p in directory.rglob("*") if p.suffix.lower() == ".png")
        if paths:
            groups.append((directory, paths))
    return groups


def centered_box(size):
    width, height = size
    side = min(size)
    return tuple(
        round(v)
        for v in ((width - side) / 2, (height - side) / 2, (width + side) / 2, (height + side) / 2)
    )


def overlay_image(source, probability, box, threshold):
    """Display central 148 source pixels; never alter the underlying native mask."""
    width, height = source.size
    crop_left, crop_top = (width - 148) // 2, (height - 148) // 2
    background = np.asarray(source.crop((crop_left, crop_top, crop_left + 148, crop_top + 148)))
    left, top, right, bottom = box
    xs = np.rint(
        (crop_left + np.arange(148) + 0.5 - left) * probability.shape[1] / (right - left) - 0.5
    ).astype(int)
    ys = np.rint(
        (crop_top + np.arange(148) + 0.5 - top) * probability.shape[0] / (bottom - top) - 0.5
    ).astype(int)
    valid_x = (xs >= 0) & (xs < probability.shape[1])
    valid_y = (ys >= 0) & (ys < probability.shape[0])
    display = np.zeros((148, 148), dtype=np.float32)
    display[np.ix_(valid_y, valid_x)] = probability[np.ix_(ys[valid_y], xs[valid_x])]
    rgb = np.repeat(background[:, :, None], 3, axis=2)
    mask = display > threshold
    normalized = (display[mask] - threshold) / (1 - threshold)
    green = np.where(normalized <= 0.5, 255 - 180 * normalized, 330 * (1 - normalized))
    colors = np.column_stack(
        (np.full(normalized.shape, 255), np.clip(green, 0, 255), np.zeros(normalized.shape))
    )
    rgb[mask] = (0.65 * rgb[mask] + 0.35 * colors).astype(np.uint8)
    return Image.fromarray(rgb)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=REPO / "images_test")
    parser.add_argument("--output-dir", type=Path, default=REPO / "images_test_prediction")
    parser.add_argument("--models", choices=MODELS, nargs="+", default=list(MODELS))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--backend", choices=("tensorflow", "torch"), default="tensorflow")
    parser.add_argument("--checkpoint", type=Path, help="Optional experimental MEYE checkpoint.")
    parser.add_argument("--model-name", help="New output-folder name for --checkpoint.")
    args = parser.parse_args()
    if args.batch_size < 1 or not 0 < args.threshold < 1:
        parser.error("Batch size must be positive and threshold must be between zero and one.")
    if bool(args.checkpoint) != bool(args.model_name):
        parser.error("Use --checkpoint and --model-name together.")
    if args.model_name and (
        Path(args.model_name).name != args.model_name or args.model_name in (".", "..")
    ):
        parser.error("Model name must be a single folder name.")
    model_paths = (
        {args.model_name: args.checkpoint.resolve()}
        if args.checkpoint
        else {name: PILOT / "models" / MODELS[name] for name in args.models}
    )
    groups = input_groups(args.input_dir)
    if not groups:
        parser.error("No original input PNGs found.")
    os.environ["KERAS_BACKEND"] = args.backend
    if args.backend == "tensorflow":
        import tensorflow as tf

        tf.config.threading.set_intra_op_parallelism_threads(4)
        tf.config.threading.set_inter_op_parallelism_threads(1)
        runtime = {"tensorflow": tf.__version__, "device": "CPU"}
    else:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("The torch backend requires CUDA for this helper.")
        torch.set_num_threads(4)
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        runtime = {
            "torch": torch.__version__,
            "device": torch.cuda.get_device_name(),
            "tf32": False,
        }
    import keras

    total = sum(len(paths) for _, paths in groups)
    for name in model_paths:
        output = args.output_dir / name
        if output.exists():
            raise FileExistsError(
                f"Refusing to overwrite an existing model output directory: {output}"
            )
    for name, model_path in model_paths.items():
        model = load_checkpoint(model_path)
        if args.backend == "torch":
            model = model.to("cuda")
        model_height, model_width = model.input_shape[1:3]
        output = args.output_dir / name
        output.mkdir(parents=True)
        metadata = {
            "status": "running",
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "checkpoint": str(model_path.relative_to(REPO)),
            "checkpoint_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
            "input_root": str(args.input_dir.resolve()),
            "frames": total,
            "input_size": [model_width, model_height],
            "pupil_channel": 0,
            "threshold": args.threshold,
            "postprocessing": "none",
            "preprocessing": "grayscale; largest centered square; Pillow bicubic resize; divide by 255",
            "overlay": "central 148-source-pixel crop; nearest sampling; yellow-orange-red confidence; opacity 0.35",
            "raw_masks": "native model coordinates; uint8 0 or 255; threshold strictly greater than threshold",
            "backend": args.backend,
            "runtime": runtime,
            "keras": keras.__version__,
            "output_io_workers": 4,
            "session_counts": {directory.name: len(paths) for directory, paths in groups},
        }
        (output / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        completed = 0
        start = time.perf_counter()
        with (output / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "source",
                    "source_sha256",
                    "width",
                    "height",
                    "roi",
                    "overlay",
                    "raw_mask",
                    "foreground_pixels",
                ],
            )
            writer.writeheader()
            for directory, paths in groups:
                overlay_dir = output / f"predicted_masks_{directory.name}"
                mask_dir = output / "raw_masks" / directory.name
                for d in (overlay_dir, mask_dir):
                    d.mkdir(parents=True)
                for offset in range(0, len(paths), args.batch_size):
                    batch = paths[offset : offset + args.batch_size]
                    sources = []
                    for path in batch:
                        with Image.open(path) as image:
                            sources.append(image.convert("L"))
                    boxes = [centered_box(source.size) for source in sources]
                    tensor = np.stack(
                        [
                            np.asarray(
                                source.crop(box).resize((model_width, model_height)),
                                dtype=np.float32,
                            )
                            / 255
                            for source, box in zip(sources, boxes)
                        ]
                    )[..., None]
                    if args.backend == "torch":
                        with torch.inference_mode():
                            predictions, _ = model(
                                [torch.from_numpy(tensor).to("cuda")], training=False
                            )
                        maps = predictions.detach().cpu().numpy()[..., 0]
                    else:
                        predictions, _ = model([tensor], training=False)
                        maps = np.asarray(predictions)[..., 0]
                    if not np.isfinite(maps).all() or maps.min() < 0 or maps.max() > 1:
                        raise ValueError("Model produced invalid pupil probabilities.")

                    def write_prediction(job):
                        path, source, box, probability = job
                        relative = path.relative_to(directory)
                        overlay_path = overlay_dir / relative
                        mask_path = mask_dir / relative
                        for p in (overlay_path, mask_path):
                            p.parent.mkdir(parents=True, exist_ok=True)
                        binary = probability > args.threshold
                        Image.fromarray(binary.astype(np.uint8) * 255).save(mask_path)
                        overlay_image(source, probability, box, args.threshold).save(overlay_path)
                        return {
                            "source": str(path.relative_to(args.input_dir)),
                            "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                            "width": source.width,
                            "height": source.height,
                            "roi": json.dumps(box),
                            "overlay": str(overlay_path.relative_to(output)),
                            "raw_mask": str(mask_path.relative_to(output)),
                            "foreground_pixels": int(binary.sum()),
                        }

                    with ThreadPoolExecutor(max_workers=4) as writer_pool:
                        writer.writerows(
                            writer_pool.map(write_prediction, zip(batch, sources, boxes, maps))
                        )
                    completed += len(batch)
                    handle.flush()
                    if (
                        offset == 0
                        or (offset // args.batch_size) % 16 == 0
                        or offset + len(batch) == len(paths)
                    ):
                        print(
                            f"{name}: {completed}/{total}; {directory.name}; elapsed {time.perf_counter() - start:.1f}s",
                            flush=True,
                        )
        metadata.update(
            status="complete",
            completed_frames=completed,
            elapsed_seconds=time.perf_counter() - start,
            completed_utc=datetime.now(timezone.utc).isoformat(),
        )
        (output / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(f"Completed {name}: {completed} frames", flush=True)
        del model
        keras.backend.clear_session()


if __name__ == "__main__":
    main()
