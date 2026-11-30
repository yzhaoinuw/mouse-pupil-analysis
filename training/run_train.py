"""Run one fresh or fine-tuned pupil-segmentation training job.

Pass terminal arguments for an ordinary command-line run. Running this file without
arguments uses the editable configuration block at the bottom.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__:
    from . import _trainer as trainer
    from . import prepare_splits
else:  # Direct ``python training/run_train.py`` execution from a source checkout.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from training import _trainer as trainer
    from training import prepare_splits


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LABELED_FRAMES_DIR = PROJECT_ROOT / "labeled_frames"


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a fresh pupil UNet or fine-tune a compatible checkpoint.",
    )
    parser.add_argument(
        "--labeled_frames_dir",
        type=Path,
        default=Path.cwd() / "labeled_frames",
        help="Folder containing one <session>/images and <session>/masks pair per recording "
        "(default: ./labeled_frames).",
    )
    parser.add_argument(
        "--training_config_path",
        type=Path,
        help="Fixed all-labeled JSON recipe. It trains every labeled session and ignores "
        "training_data_split.json.",
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=Path,
        help="Empty directory for this run's checkpoint and metadata (default: a new directory "
        "under checkpoints_exp/).",
    )
    parser.add_argument(
        "--finetune_checkpoint",
        type=Path,
        help="Compatible .pth weights to fine-tune; omit for fresh training.",
    )
    parser.add_argument(
        "--eye-segmentation",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Train independent pupil and eye masks (default: off, or the recipe setting).",
    )
    parser.add_argument(
        "--eye-loss-weight",
        type=float,
        default=None,
        help="Weight for reviewed eye targets (default: 1, or the recipe setting).",
    )
    parser.add_argument(
        "--split-eye-decoder",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Give pupil and eye separate full-resolution refinement blocks.",
    )
    parser.add_argument(
        "--geometry-loss",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Train the circle head alongside segmentation (default: on for normal runs; "
        "saved recipes retain their recorded setting). Use --no-geometry-loss for mask-only output.",
    )
    return parser


def _training_config(
    config_path: Path,
    labeled_frames_dir: Path,
    checkpoint_dir: Path | None,
    geometry_loss_override: bool | None = None,
    eye_segmentation_override: bool | None = None,
    eye_loss_weight_override: float | None = None,
    split_eye_decoder_override: bool | None = None,
) -> tuple[trainer.TrainingConfig, bool]:
    """Load the cross-validation hand-off recipe for all-labeled training."""
    config_path = Path(config_path).resolve()
    try:
        payload = json.loads(config_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise FileNotFoundError(f"Training configuration not found: {config_path}") from None
    except json.JSONDecodeError as error:
        raise ValueError(f"Training configuration is not valid JSON: {config_path}") from error
    if payload.get("schema_version") != 1:
        raise ValueError("Training configuration must use schema_version 1.")
    geometry_head = payload.get("geometry_head", False)
    if not isinstance(geometry_head, bool):
        raise ValueError("The recipe's geometry_head setting must be true or false.")
    geometry_loss = payload.get("geometry_loss", geometry_head)
    if not isinstance(geometry_loss, bool):
        raise ValueError("The recipe's geometry_loss setting must be true or false.")
    if geometry_loss_override is not None:
        geometry_loss = geometry_loss_override

    finetune_checkpoint = payload.get("finetune_checkpoint")
    learning_rate = float(payload["learning_rate"])
    learning_rate_key = (
        "finetune_learning_rate" if finetune_checkpoint is not None else "scratch_learning_rate"
    )
    split_eye_decoder = payload.get("split_eye_decoder", False)
    if split_eye_decoder_override is not None:
        split_eye_decoder = split_eye_decoder_override
    elif eye_segmentation_override is False:
        split_eye_decoder = False
    config = trainer.TrainingConfig(
        labeled_frames_dir=labeled_frames_dir,
        checkpoint_dir=checkpoint_dir,
        finetune_checkpoint=None if finetune_checkpoint is None else Path(finetune_checkpoint),
        train_all_labeled_frames=True,
        training_config_path=config_path,
        lr_milestones=tuple(payload["lr_milestones"]),
        prediction_threshold=float(payload["prediction_threshold"]),
        use_attention=bool(payload["use_attention"]),
        loss=payload.get("loss", "bce"),
        batch_size=int(payload["batch_size"]),
        max_epochs=int(payload["max_epochs"]),
        seed=int(payload["seed"]),
        geometry_loss=geometry_loss,
        eye_segmentation=(
            payload.get("eye_segmentation", False)
            if eye_segmentation_override is None
            else eye_segmentation_override
        ),
        eye_loss_weight=(
            payload.get("eye_loss_weight", 1.0)
            if eye_loss_weight_override is None
            else eye_loss_weight_override
        ),
        split_eye_decoder=split_eye_decoder,
        **{learning_rate_key: learning_rate},
    )
    return config, geometry_loss


def main(argv: list[str] | None = None) -> int:
    """Parse terminal arguments and run training."""
    parser = _build_cli_parser()
    args = parser.parse_args(argv)
    labeled_frames_dir = args.labeled_frames_dir.resolve()
    if labeled_frames_dir.name != "labeled_frames":
        parser.error(
            f"--labeled_frames_dir must name a labeled_frames folder; got {labeled_frames_dir}."
        )
    checkpoint_dir = args.checkpoint_dir.resolve() if args.checkpoint_dir is not None else None
    if args.training_config_path is not None:
        conflicting = [
            name
            for name, value in {
                "--finetune_checkpoint": args.finetune_checkpoint,
            }.items()
            if value is not None
        ]
        if conflicting:
            parser.error(
                "--training_config_path owns model and training settings; remove "
                + ", ".join(conflicting)
                + "."
            )
        config, _ = _training_config(
            args.training_config_path,
            labeled_frames_dir,
            checkpoint_dir,
            args.geometry_loss,
            args.eye_segmentation,
            args.eye_loss_weight,
            args.split_eye_decoder,
        )
    else:
        manifest = labeled_frames_dir.parent / prepare_splits.TRAINING_DATA_SPLIT_FILENAME
        if not manifest.is_file():
            parser.error(
                f"No {prepare_splits.TRAINING_DATA_SPLIT_FILENAME} beside {labeled_frames_dir}; "
                "create it with training/prepare_splits.py or pass --training_config_path "
                "for all-labeled training."
            )
        config = trainer.TrainingConfig(
            labeled_frames_dir=labeled_frames_dir,
            checkpoint_dir=checkpoint_dir,
            finetune_checkpoint=args.finetune_checkpoint,
            split_manifest=manifest,
            geometry_loss=True if args.geometry_loss is None else args.geometry_loss,
            eye_segmentation=bool(args.eye_segmentation),
            eye_loss_weight=1.0 if args.eye_loss_weight is None else args.eye_loss_weight,
            split_eye_decoder=bool(args.split_eye_decoder),
        )
    trainer.run_training(config)
    return 0


def _run_direct_configuration() -> None:
    """Run the editable no-argument configuration below."""
    # Set this to a compatible .pth file to fine-tune its weights. Leave it as None
    # for fresh training. Fine-tuning automatically uses the lower learning rate.
    finetune_checkpoint = None
    geometry_loss = True  # Set False for a segmentation-only checkpoint.
    eye_segmentation = False  # Enable after importing reviewed eye masks.
    # Example:
    # finetune_checkpoint = (
    #     PROJECT_ROOT
    #     / "mouse_pupil_analysis"
    #     / "checkpoints"
    #     / "166pupils_thresh=0.4_iou=0.8749.pth"
    # )
    trainer.run_training(
        trainer.TrainingConfig(
            labeled_frames_dir=LABELED_FRAMES_DIR,
            finetune_checkpoint=finetune_checkpoint,
            geometry_loss=geometry_loss,
            eye_segmentation=eye_segmentation,
            split_manifest=(
                LABELED_FRAMES_DIR.parent / prepare_splits.TRAINING_DATA_SPLIT_FILENAME
            ),
        )
    )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        raise SystemExit(main())
    _run_direct_configuration()
