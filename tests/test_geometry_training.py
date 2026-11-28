"""Joint training, legacy checkpoint adaptation, and saved-recipe compatibility."""

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import TensorDataset

from mouse_pupil_analysis.geometry import GeometryUNet
from mouse_pupil_analysis.pupil_predictions import load_unet_checkpoint
from mouse_pupil_analysis.unet import UNet
from training import _trainer as trainer
from training import run_cross_validation, run_train
from training.package_checkpoint import _load_packagable_run
from training.run_cross_validation import all_labeled_training_config


@pytest.fixture(autouse=True)
def bounded_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def recipe(**settings):
    return (
        dict(
            schema_version=1,
            max_epochs=1,
            learning_rate=0.001,
            lr_milestones=[],
            batch_size=2,
            seed=0,
            use_attention=False,
            prediction_threshold=0.5,
            finetune_checkpoint=None,
        )
        | settings
    )


def toy_dataset():
    images = torch.rand(2, 1, 148, 148)
    masks = torch.zeros_like(images)
    masks[0, 0, 60:90, 50:80] = 1
    return TensorDataset(images, masks)


@pytest.mark.parametrize(
    "flag, enabled", [([], True), (["--geometry-loss"], True), (["--no-geometry-loss"], False)]
)
def test_normal_cli_selects_joint_or_mask_only_training(tmp_path, monkeypatch, flag, enabled):
    pool = tmp_path / "labeled_frames"
    pool.mkdir()
    (tmp_path / "training_data_split.json").write_text("{}")
    captured = []
    monkeypatch.setattr(run_train.trainer, "run_training", captured.append)
    assert run_train.main(["--labeled_frames_dir", str(pool), *flag]) == 0
    assert captured[0].geometry_loss is enabled


@pytest.mark.parametrize(
    "settings, flag, enabled",
    [
        ({}, [], False),
        ({"geometry_head": True}, [], True),
        ({"geometry_loss": True}, [], True),
        ({"geometry_loss": False}, ["--geometry-loss"], True),
        ({"geometry_head": True}, ["--no-geometry-loss"], False),
    ],
)
def test_old_and_new_recipes_keep_their_mode_unless_overridden(
    tmp_path, monkeypatch, settings, flag, enabled
):
    path = tmp_path / "recipe.json"
    path.write_text(json.dumps(recipe(**settings)))
    captured = []
    monkeypatch.setattr(run_train.trainer, "run_training", captured.append)
    assert (
        run_train.main(
            [
                "--labeled_frames_dir",
                str(tmp_path / "labeled_frames"),
                "--training_config_path",
                str(path),
                *flag,
            ]
        )
        == 0
    )
    assert captured[0].train_all_labeled_frames
    assert captured[0].geometry_loss is enabled


def test_legacy_python_default_and_keyword_remain_supported():
    config = trainer.TrainingConfig()
    assert not config.geometry_loss
    assert trainer._geometry_config(config, True).geometry_loss
    assert not trainer._geometry_config(replace(config, geometry_loss=True), False).geometry_loss
    with pytest.raises(ValueError, match="geometry_loss"):
        trainer.TrainingConfig(geometry_loss="false")


@pytest.mark.parametrize("key", ["geometry_head", "geometry_loss"])
def test_recipe_rejects_non_boolean_geometry_settings(tmp_path, key):
    path = tmp_path / "recipe.json"
    path.write_text(json.dumps(recipe(**{key: "false"})))
    with pytest.raises(ValueError, match=key):
        run_train._training_config(path, tmp_path / "labeled_frames", None)


@pytest.mark.parametrize("source_geometry, enabled", [(False, True), (True, True), (True, False)])
def test_adapting_checkpoint_preserves_mask_predictions(tmp_path, source_geometry, enabled):
    source = (GeometryUNet if source_geometry else UNet)(use_attention=False).eval()
    checkpoint = tmp_path / "source.pth"
    torch.save(source.state_dict(), checkpoint)
    config = trainer.TrainingConfig(finetune_checkpoint=checkpoint, geometry_loss=enabled)
    adapted = trainer._build_training_model(config, torch.device("cpu")).eval()
    assert isinstance(adapted, GeometryUNet) is enabled
    assert not adapted.use_attention
    image = torch.rand(1, 1, 148, 148)
    with torch.inference_mode():
        torch.testing.assert_close(adapted(image), source(image), rtol=0, atol=0)
    if source_geometry and enabled:
        for key, value in source.state_dict().items():
            torch.testing.assert_close(adapted.state_dict()[key], value, rtol=0, atol=0)


@pytest.mark.parametrize("source_geometry, enabled", [(False, True), (True, True), (True, False)])
def test_fine_tuning_updates_supervised_heads_and_saves_loadable_checkpoint(
    tmp_path, monkeypatch, source_geometry, enabled
):
    source = (GeometryUNet if source_geometry else UNet)(use_attention=False)
    checkpoint = tmp_path / "source.pth"
    initial = {key: value.clone() for key, value in source.state_dict().items()}
    torch.save(initial, checkpoint)
    dataset = toy_dataset()
    monkeypatch.setattr(trainer, "make_split_datasets", lambda _: (dataset, dataset))
    monkeypatch.setattr(trainer, "split_description", lambda _: "two-example smoke test")
    config = trainer.TrainingConfig(
        checkpoint_dir=tmp_path / "run",
        finetune_checkpoint=checkpoint,
        max_epochs=1,
        batch_size=2,
        device="cpu",
        geometry_loss=enabled,
        threshold_candidates=(0.5, 0.7),
    )
    torch.manual_seed(config.seed)
    before_training = {
        key: value.clone()
        for key, value in trainer._build_training_model(config, torch.device("cpu"))
        .state_dict()
        .items()
    }
    trained_path = trainer.run_training(config)
    trained = load_unet_checkpoint(trained_path, torch.device("cpu"))
    assert isinstance(trained, GeometryUNet) is enabled
    assert not torch.equal(trained.state_dict()["outc.weight"], initial["outc.weight"])
    if enabled:
        assert any(
            not torch.equal(value, before_training[key])
            for key, value in trained.state_dict().items()
            if key.startswith("geometry_head.")
        )
    metadata = json.loads((trained_path.parent / "best.json").read_text())
    assert metadata["geometry_head"] is enabled
    assert metadata["config"]["geometry_loss"] is enabled
    assert metadata["config"]["use_attention"] is False
    assert metadata["geometry_loss_weight"] == (1.0 if enabled else 0.0)
    if enabled:
        with torch.inference_mode():
            logits, circles = trained.forward_with_geometry(torch.zeros(1, 1, 148, 148))
        assert logits.shape == (1, 1, 148, 148) and circles.shape == (1, 3)


def test_all_labeled_joint_finetune_exports_both_formats_for_existing_packager(
    tmp_path, monkeypatch
):
    checkpoint = tmp_path / "source.pth"
    torch.save(GeometryUNet(use_attention=False).state_dict(), checkpoint)
    monkeypatch.setattr(trainer, "make_all_labeled_dataset", lambda _: toy_dataset())
    monkeypatch.setattr(trainer, "split_description", lambda _: "two-example smoke test")
    config = trainer.TrainingConfig(
        checkpoint_dir=tmp_path / "all",
        finetune_checkpoint=checkpoint,
        train_all_labeled_frames=True,
        geometry_loss=True,
        loss="bce_dice",
        max_epochs=1,
        batch_size=2,
        device="cpu",
    )
    mask_export = trainer.run_training(config)
    assert mask_export.name == "all_data.pth"
    assert not isinstance(load_unet_checkpoint(mask_export, torch.device("cpu")), GeometryUNet)
    full, metadata, _ = _load_packagable_run(mask_export.parent)
    assert full.name == "all_data_geometry.pth"
    assert isinstance(load_unet_checkpoint(full, torch.device("cpu")), GeometryUNet)
    assert metadata["config"]["geometry_loss"] is True
    assert metadata["config"]["use_attention"] is False


def test_cv_recipe_records_actual_architecture_and_geometry_mode(tmp_path):
    config = SimpleNamespace(
        batch_size=8,
        seed=0,
        use_attention=True,
        geometry_loss=True,
        loss="bce",
        finetune_checkpoint=None,
    )
    result = dict(
        metadata=dict(
            best_epoch=55,
            prediction_threshold=0.525,
            config=dict(use_attention=False, geometry_loss=True),
        )
    )
    fake = SimpleNamespace(initial_learning_rate=lambda _: 0.001, file_sha256=lambda _: "hash")
    payload = all_labeled_training_config(tmp_path / "summary.json", [result], config, fake)
    assert payload["geometry_loss"] is True
    assert payload["use_attention"] is False


@pytest.mark.parametrize("flag, enabled", [([], True), (["--no-geometry-loss"], False)])
def test_cv_cli_propagates_geometry_mode(tmp_path, monkeypatch, flag, enabled):
    pool = tmp_path / "labeled_frames"
    pool.mkdir()
    (tmp_path / "training_data_split.json").write_text("{}")
    monkeypatch.setattr(
        run_cross_validation.prepare_splits, "load_manifest", lambda _: dict(n_folds=1, sessions=[])
    )
    captured = []

    class CapturedRun(Exception):
        pass

    def capture(config):
        captured.append(config)
        raise CapturedRun

    monkeypatch.setattr(run_cross_validation.training_core, "run_training", capture)
    with pytest.raises(CapturedRun):
        run_cross_validation.main(["--labeled_frames_dir", str(pool), *flag])
    assert captured[0].geometry_loss is enabled


def test_actual_cli_can_train_joint_model_from_legacy_recipe_with_explicit_flag(tmp_path):
    pool = tmp_path / "labeled_frames" / "session"
    (pool / "images").mkdir(parents=True)
    (pool / "masks").mkdir()
    for index in range(2):
        image = np.full((148, 148), 100, dtype=np.uint8)
        mask = np.zeros_like(image)
        mask[60:90, 50:80] = 255
        Image.fromarray(image).save(pool / "images" / f"frame_{index}.png")
        Image.fromarray(mask).save(pool / "masks" / f"frame_{index}.png")
    config = tmp_path / "recipe.json"
    config.write_text(json.dumps(recipe()))
    process = subprocess.run(
        [
            sys.executable,
            str(Path(run_train.__file__)),
            "--labeled_frames_dir",
            str(pool.parent),
            "--checkpoint_dir",
            str(tmp_path / "run"),
            "--training_config_path",
            str(config),
            "--geometry-loss",
        ],
        capture_output=True,
        text=True,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    model = load_unet_checkpoint(tmp_path / "run/all_data_geometry.pth", torch.device("cpu"))
    assert isinstance(model, GeometryUNet)
