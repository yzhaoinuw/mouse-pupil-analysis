"""Fine-tune the mouse-only MEYE pupil output using the local labeled pool."""

# ruff: noqa: E402

import argparse
import csv
import hashlib
import json
import os
import random
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PILOT = REPO / "results" / "meye_pilot_2026-10-22"
sys.path.insert(0, str(PILOT / "tf_deps"))
sys.path.insert(1, str(PILOT / "deps"))
os.environ["KERAS_BACKEND"] = "torch"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import torch
import torch.nn.functional as F
from checkpoint_io import load_checkpoint, save_checkpoint
from PIL import Image, ImageEnhance
from predict_images import centered_box
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import affine


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_pairs(entries, size):
    prepared = []
    for entry in entries:
        image_path, mask_path = REPO / entry["image"], REPO / entry["mask"]
        with Image.open(image_path) as source, Image.open(mask_path) as target:
            image, mask = source.convert("L"), target.convert("L")
            if image.size != mask.size:
                raise ValueError(f"Image/mask dimensions differ: {entry['key']}")
            original_foreground = int(np.count_nonzero(np.asarray(mask)))
            box = centered_box(image.size)
            cropped_mask = mask.crop(box)
            cropped_foreground = int(np.count_nonzero(np.asarray(cropped_mask)))
            x = np.asarray(image.crop(box).resize(size), dtype=np.uint8).copy()
            y = (np.asarray(cropped_mask.resize(size, Image.Resampling.NEAREST)) > 0).astype(
                np.uint8
            ) * 255
        prepared.append(
            {
                "entry": {
                    **entry,
                    "image_sha256": sha256(image_path),
                    "mask_sha256": sha256(mask_path),
                    "roi": box,
                    "retained_foreground_fraction": (
                        cropped_foreground / original_foreground if original_foreground else 1.0
                    ),
                },
                "image": x,
                "mask": y,
            }
        )
    return prepared


class PupilPairs(Dataset):
    def __init__(self, prepared, augment):
        self.prepared, self.augment = prepared, augment

    def __len__(self):
        return len(self.prepared)

    def __getitem__(self, index):
        item = self.prepared[index]
        image, mask = Image.fromarray(item["image"]), Image.fromarray(item["mask"])
        if self.augment:
            if random.random() < 0.5:
                image, mask = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT), mask.transpose(
                    Image.Transpose.FLIP_LEFT_RIGHT
                )
            if random.random() < 0.7:
                angle, scale = random.uniform(-8, 8), random.uniform(0.95, 1.05)
                translation = [round(random.uniform(-0.03, 0.03) * v) for v in image.size]
                image = affine(
                    image,
                    angle,
                    translation,
                    scale,
                    [0, 0],
                    interpolation=InterpolationMode.BILINEAR,
                    fill=0,
                )
                mask = affine(
                    mask,
                    angle,
                    translation,
                    scale,
                    [0, 0],
                    interpolation=InterpolationMode.NEAREST,
                    fill=0,
                )
            if random.random() < 0.5:
                image = ImageEnhance.Brightness(image).enhance(random.uniform(0.85, 1.15))
                image = ImageEnhance.Contrast(image).enhance(random.uniform(0.85, 1.15))
        x = torch.from_numpy(np.asarray(image, dtype=np.float32)[:, :, None].copy()) / 255
        y = torch.from_numpy((np.asarray(mask) > 0).astype(np.float32)[:, :, None])
        return x, y, index


def pupil_forward(model, x, training):
    maps, _ = model([x], training=training)
    return maps[..., :1]


def evaluate(model, loader, prepared):
    model.eval()
    rows = []
    with torch.inference_mode():
        for x, y, indices in loader:
            x, y = x.to("cuda"), y.to("cuda")
            probability = pupil_forward(model, x, False)
            if not torch.isfinite(probability).all():
                raise ValueError("Nonfinite validation prediction")
            losses = F.binary_cross_entropy(
                probability.clamp(1e-7, 1 - 1e-7), y, reduction="none"
            ).mean(dim=(1, 2, 3))
            prediction, target = probability > 0.5, y > 0.5
            intersection = (prediction & target).sum(dim=(1, 2, 3)).float()
            union = (prediction | target).sum(dim=(1, 2, 3)).float()
            areas = prediction.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
            iou = torch.where(union > 0, intersection / union.clamp_min(1), 1)
            dice = torch.where(areas > 0, 2 * intersection / areas.clamp_min(1), 1)
            for index, loss, overlap, d in zip(
                indices.tolist(), losses.tolist(), iou.tolist(), dice.tolist()
            ):
                entry = prepared[index]["entry"]
                rows.append(
                    {
                        "key": entry["key"],
                        "session": entry["session"],
                        "bce": loss,
                        "iou": overlap,
                        "dice": d,
                    }
                )
    by_session = defaultdict(list)
    for row in rows:
        by_session[row["session"]].append(row)
    return {
        "bce": float(np.mean([r["bce"] for r in rows])),
        "macro_iou": float(np.mean([r["iou"] for r in rows])),
        "macro_dice": float(np.mean([r["dice"] for r in rows])),
        "sessions": {
            s: {"frames": len(rs), "macro_iou": float(np.mean([r["iou"] for r in rs]))}
            for s, rs in by_session.items()
        },
    }, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, default=PILOT / "models" / "meye-2025-03-12-Offline.h5"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO / "checkpoints_exp" / "meye_mouse_2025_finetune_2026-10-31",
    )
    parser.add_argument("--manifest", type=Path, default=REPO / "training_data_split.json")
    parser.add_argument("--validation-fold", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite a training run: {args.output_dir}")
    if not torch.cuda.is_available():
        raise RuntimeError("This local MEYE trainer requires CUDA.")
    if min(args.epochs, args.patience, args.batch_size) < 1 or args.learning_rate <= 0:
        parser.error("Epochs, patience, batch size, and learning rate must be positive.")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if not 0 <= args.validation_fold < manifest["n_folds"]:
        parser.error("Validation fold is outside the existing manifest.")
    roles = {"training": [], "validation": [], "excluded": []}
    for entry in manifest["images"]:
        role = (
            "excluded"
            if entry.get("holdout") or entry.get("validation_holdout")
            else "validation" if entry["fold"] == args.validation_fold else "training"
        )
        roles[role].append(entry)
    train_sessions = {e["session"] for e in roles["training"]}
    validation_sessions = {e["session"] for e in roles["validation"]}
    if not roles["training"] or not roles["validation"] or train_sessions & validation_sessions:
        raise ValueError("Need nonempty, session-disjoint training and validation sets.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    import keras

    model = keras.models.load_model(args.checkpoint, compile=False).to("cuda")
    model.get_layer("tags").trainable = False
    tag_weights = [v.detach().clone() for v in model.get_layer("tags").parameters()]
    initial_mask_kernel = model.get_layer("mask").kernel.value.detach().clone()
    height, width = model.input_shape[1:3]
    print("Preparing labeled images:", {k: len(v) for k, v in roles.items()}, flush=True)
    train_data = prepare_pairs(roles["training"], (width, height))
    val_data = prepare_pairs(roles["validation"], (width, height))
    args.output_dir.mkdir(parents=True)
    split = {
        "training": [p["entry"] for p in train_data],
        "validation": [p["entry"] for p in val_data],
        "excluded": roles["excluded"],
    }
    (args.output_dir / "split.json").write_text(json.dumps(split, indent=2), encoding="utf-8")
    config = {
        "status": "running",
        "started_utc": utc_now(),
        "source_checkpoint": str(args.checkpoint.resolve()),
        "source_checkpoint_sha256": sha256(args.checkpoint),
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": sha256(args.manifest),
        "training_pairs": len(train_data),
        "validation_pairs": len(val_data),
        "excluded_pairs": len(roles["excluded"]),
        "validation_fold": args.validation_fold,
        "epochs_max": args.epochs,
        "patience": args.patience,
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "keras": keras.__version__,
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(),
        "tf32": False,
        "objective": "binary cross entropy on pupil channel 0 only; no classification or second-channel labels",
        "preprocessing": "largest centered square; grayscale; bicubic image resize; nearest binary mask resize; image /255",
        "augmentation": "horizontal flip p=.5; paired affine p=.7, +/-8deg, scale .95-1.05, translation +/-3%; brightness/contrast .85-1.15 p=.5",
        "selection": "best validation mean per-image IoU at threshold 0.5; initial pretrained checkpoint included",
        "comparison": "Only MEYE trained. Existing shipped U-Net remains the practical reference; no matched baseline retraining.",
    }
    (args.output_dir / "run.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    train_loader = DataLoader(
        PupilPairs(train_data, True), batch_size=args.batch_size, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        PupilPairs(val_data, False), batch_size=args.batch_size, shuffle=False, num_workers=0
    )
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=args.learning_rate
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-6
    )
    baseline, baseline_rows = evaluate(model, val_loader, val_data)
    print("Pretrained validation:", json.dumps(baseline), flush=True)
    (args.output_dir / "baseline_validation.json").write_text(
        json.dumps({"summary": baseline, "images": baseline_rows}, indent=2), encoding="utf-8"
    )
    save_checkpoint(model, args.output_dir / "best.pt", args.checkpoint)
    best_score, best_epoch, stale = baseline["macro_iou"], 0, 0
    start = time.perf_counter()
    first_step_checked = False
    with (args.output_dir / "history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "epoch",
                "train_bce",
                "val_bce",
                "val_macro_iou",
                "val_macro_dice",
                "learning_rate",
                "seconds",
            ],
        )
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            epoch_start = time.perf_counter()
            model.train()
            total_loss, seen = 0.0, 0
            for batch_index, (x, y, _) in enumerate(train_loader):
                x, y = x.to("cuda"), y.to("cuda")
                optimizer.zero_grad(set_to_none=True)
                prediction = pupil_forward(model, x, True)
                loss = F.binary_cross_entropy(prediction.clamp(1e-7, 1 - 1e-7), y)
                if not torch.isfinite(loss):
                    raise ValueError("Training loss is nonfinite")
                loss.backward()
                gradient_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                if not first_step_checked:
                    if gradient_norm.item() <= 0:
                        raise ValueError("Pupil objective produced no gradient")
                    first_step_checked = True
                optimizer.step()
                total_loss += loss.item() * len(x)
                seen += len(x)
                if batch_index % 20 == 0:
                    print(
                        f"Epoch {epoch}: trained {seen}/{len(train_data)}; BCE {total_loss / seen:.5f}",
                        flush=True,
                    )
            validation, _ = evaluate(model, val_loader, val_data)
            train_loss = total_loss / seen
            scheduler.step(validation["bce"])
            row = {
                "epoch": epoch,
                "train_bce": train_loss,
                "val_bce": validation["bce"],
                "val_macro_iou": validation["macro_iou"],
                "val_macro_dice": validation["macro_dice"],
                "learning_rate": optimizer.param_groups[0]["lr"],
                "seconds": time.perf_counter() - epoch_start,
            }
            writer.writerow(row)
            handle.flush()
            if validation["macro_iou"] > best_score + 1e-4:
                best_score, best_epoch, stale = validation["macro_iou"], epoch, 0
                save_checkpoint(model, args.output_dir / "best.pt", args.checkpoint)
            else:
                stale += 1
            print(
                f"Epoch {epoch}: train BCE {train_loss:.5f}; val IoU {validation['macro_iou']:.4f}; best {best_score:.4f} at {best_epoch}; {row['seconds']:.1f}s",
                flush=True,
            )
            if stale >= args.patience:
                print("Early stopping", flush=True)
                break
    for old, new in zip(tag_weights, model.get_layer("tags").parameters()):
        if not torch.equal(old, new):
            raise AssertionError("Unused classification weights unexpectedly changed")
    if torch.equal(initial_mask_kernel, model.get_layer("mask").kernel.value.detach()):
        raise AssertionError("Pupil head weights did not change")
    model = load_checkpoint(args.output_dir / "best.pt").to("cuda")
    final, final_rows = evaluate(model, val_loader, val_data)
    if abs(final["macro_iou"] - best_score) > 1e-6:
        raise AssertionError("Reloaded checkpoint does not reproduce validation selection")
    config.update(
        status="complete",
        completed_utc=utc_now(),
        epochs_run=epoch,
        best_epoch=best_epoch,
        baseline_validation=baseline,
        best_validation=final,
        elapsed_seconds=time.perf_counter() - start,
        checkpoint_sha256=sha256(args.output_dir / "best.pt"),
        gradient_check=True,
        unused_tags_weights_unchanged=True,
        reloaded_checkpoint_verified=True,
    )
    (args.output_dir / "run.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (args.output_dir / "validation.json").write_text(
        json.dumps({"summary": final, "images": final_rows}, indent=2), encoding="utf-8"
    )
    print(
        "Finished fine-tuning:",
        json.dumps(
            {
                "best_epoch": best_epoch,
                "before_iou": baseline["macro_iou"],
                "after_iou": final["macro_iou"],
                "checkpoint": str(args.output_dir / "best.pt"),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
