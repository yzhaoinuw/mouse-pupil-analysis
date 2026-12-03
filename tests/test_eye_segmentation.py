"""Eye supervision preserves pupil labels, split ownership, and legacy inference."""

import csv
import hashlib
import json
import random
from dataclasses import replace

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from mouse_pupil_analysis.api import analyze_frames
from mouse_pupil_analysis.augmentation import SegmentationDataset
from mouse_pupil_analysis.geometry import GeometryUNet
from mouse_pupil_analysis.pupil_predictions import (
    frames_from_image_directory,
    iter_pupil_predictions,
    load_unet_checkpoint,
)
from mouse_pupil_analysis.unet import UNet
from training import _trainer as trainer
from training import labelme_json2png, run_cross_validation, run_train
from training._eye_labels import eye_target
from training.import_eye_labels import import_eye_labels


@pytest.fixture(autouse=True)
def bounded_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def polygon(label, points=None):
    return {
        "label": label,
        "shape_type": "polygon",
        "points": points or [[8, 8], [23, 8], [23, 23], [8, 23]],
    }


def make_pool(tmp_path, *, eye=True):
    session = tmp_path / "labeled_frames/session"
    for folder in ("images", "masks", "eye_masks"):
        (session / folder).mkdir(parents=True)
    image_path = session / "images/frame_00001.png"
    mask_path = session / "masks/frame_00001.png"
    Image.new("L", (32, 32), 100).save(image_path)
    mask = Image.new("L", (32, 32), 0)
    ImageDraw.Draw(mask).polygon(polygon("pupil")["points"], fill=255)
    mask.save(mask_path)
    if eye:
        mask.save(session / "eye_masks" / mask_path.name)
    return image_path, mask_path


def make_workspace(tmp_path):
    image, mask = make_pool(tmp_path, eye=False)
    workspace = tmp_path / "working"
    workspace.mkdir()
    (workspace / image.name).write_bytes(image.read_bytes())
    annotation = {
        "imagePath": image.name,
        "imageWidth": 32,
        "imageHeight": 32,
        "flags": {},
        "shapes": [polygon("pupil"), polygon("eye")],
    }
    annotation_path = workspace / image.with_suffix(".json").name
    annotation_path.write_text(json.dumps(annotation))
    record = {
        "key": "session/frame_00001",
        "session": "session",
        "image": image.relative_to(tmp_path).as_posix(),
        "mask": mask.relative_to(tmp_path).as_posix(),
        "fold": 0,
    }
    split_path = tmp_path / "training_data_split.json"
    split_path.write_text(json.dumps({"images": [record]}))
    entry = {
        "session": "session",
        "image": image.name,
        "annotation": annotation_path.name,
        "original_image": record["image"],
        "original_pupil_mask": record["mask"],
        "image_sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
        "pupil_mask_sha256": hashlib.sha256(mask.read_bytes()).hexdigest(),
    }
    (workspace / "manifest.json").write_text(json.dumps({"schema": 1, "images": [entry]}))
    return workspace, annotation_path, image, mask, split_path


def test_import_updates_only_eyes_and_respects_review_states(tmp_path):
    workspace, annotation_path, image, pupil, split = make_workspace(tmp_path)
    before = {p: p.read_bytes() for p in (image, pupil, split)}
    target = pupil.parent.parent / "eye_masks" / pupil.name
    assert import_eye_labels(workspace, tmp_path, dry_run=True)["positive"] == 1
    assert not target.exists()
    assert import_eye_labels(workspace, tmp_path)["positive"] == 1
    assert target.read_bytes() == pupil.read_bytes()
    annotation = json.loads(annotation_path.read_text())
    annotation["shapes"] = [polygon("pupil")]
    annotation["flags"] = {"no_visible_eye": True}
    annotation_path.write_text(json.dumps(annotation))
    assert import_eye_labels(workspace, tmp_path)["empty"] == 1
    assert not np.asarray(Image.open(target)).any()
    annotation["flags"] = {"eye_uncertain": True}
    annotation_path.write_text(json.dumps(annotation))
    assert import_eye_labels(workspace, tmp_path)["uncertain"] == 1
    assert not target.exists()
    for path, contents in before.items():
        assert path.read_bytes() == contents


def test_import_validates_whole_batch_before_writes_and_rejects_pupil_changes(tmp_path):
    workspace, path, _, pupil, _ = make_workspace(tmp_path)
    data = json.loads(path.read_text())
    data["shapes"][0]["points"][0] = [1, 1]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Pupil annotation changed"):
        import_eye_labels(workspace, tmp_path)
    assert not (pupil.parent.parent / "eye_masks" / pupil.name).exists()
    data["shapes"][0] = polygon("pupil")
    path.write_text(json.dumps(data))
    manifest_path = workspace / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["images"].append(manifest["images"][0] | {"annotation": "../escape.json"})
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        import_eye_labels(workspace, tmp_path)
    assert not (pupil.parent.parent / "eye_masks" / pupil.name).exists()


def test_new_session_import_keeps_nested_targets_separate(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    image = source / "eye_00001.png"
    Image.new("L", (32, 32), 100).save(image)
    data = {
        "imagePath": image.name,
        "imageWidth": 32,
        "imageHeight": 32,
        "shapes": [polygon("pupil"), polygon("eye", [[2, 2], [29, 2], [29, 29], [2, 29]])],
    }
    (source / "eye_00001.json").write_text(json.dumps(data))
    plan = labelme_json2png.build_import_plan(source, tmp_path, "session")
    target = labelme_json2png.apply_import(plan, tmp_path, "session")
    pupil = np.asarray(Image.open(target / "masks/frame_00001.png")) > 0
    eye = np.asarray(Image.open(target / "eye_masks/frame_00001.png")) > 0
    assert pupil.sum() == 256 and eye.sum() == 784
    assert not (pupil & ~eye).any()


@pytest.mark.parametrize("flags", [{"no_visible_eye": True}, {"eye_uncertain": True}])
def test_contradictory_eye_states_are_rejected(flags):
    with pytest.raises(ValueError, match="contradictory"):
        eye_target({"shapes": [polygon("eye")], "flags": flags}, (32, 32))


@pytest.mark.parametrize(
    "marker,state", [("no_visible_eye", "empty"), ("eye_uncertain", "uncertain")]
)
def test_eye_markers_match_checkbox_semantics(marker, state):
    marked = {"shapes": [polygon(marker)], "flags": {marker: False}}
    flagged = {"shapes": [], "flags": {marker: True}}
    marker_state, marker_mask = eye_target(marked, (32, 32))
    flag_state, flag_mask = eye_target(flagged, (32, 32))
    assert marker_state == flag_state == state
    if marker_mask is None:
        assert flag_mask is None
    else:
        assert marker_mask.tobytes() == flag_mask.tobytes()
        assert not np.asarray(marker_mask).any()
    with pytest.raises(ValueError, match="contradictory"):
        eye_target({"shapes": [polygon(marker), polygon("eye")]}, (32, 32))


def test_roundoff_at_image_border_is_accepted_without_accepting_real_overflow():
    edge = {"shapes": [polygon("eye", [[-1e-15, 8], [20, 8], [20, 20], [0, 20]])]}
    exact = {"shapes": [polygon("eye", [[0, 8], [20, 8], [20, 20], [0, 20]])]}
    assert eye_target(edge, (32, 32))[1].tobytes() == eye_target(exact, (32, 32))[1].tobytes()
    edge["shapes"][0]["points"][0][0] = -0.01
    with pytest.raises(ValueError, match="within the image"):
        eye_target(edge, (32, 32))


def test_existing_and_new_session_import_accept_closed_eye_markers(tmp_path):
    workspace, path, _, pupil, _ = make_workspace(tmp_path)
    annotation = json.loads(path.read_text())
    annotation["shapes"] = [polygon("pupil"), polygon("no_visible_eye")]
    path.write_text(json.dumps(annotation))
    assert import_eye_labels(workspace, tmp_path)["empty"] == 1
    eye = pupil.parent.parent / "eye_masks" / pupil.name
    assert not np.asarray(Image.open(eye)).any()
    annotation["shapes"] = [polygon("no_visible_pupil"), polygon("no_visible_eye")]
    path.write_text(json.dumps(annotation))
    kind, data = labelme_json2png.annotation_kind(path)
    assert kind == "no_visible_pupil"
    target = tmp_path / "empty.png"
    labelme_json2png.write_training_mask(path, data, kind, target)
    assert not np.asarray(Image.open(target)).any()


def test_joint_masks_share_all_augmentations_and_unknowns_stay_unknown(tmp_path):
    image, mask = make_pool(tmp_path)
    dataset = SegmentationDataset([image], [mask], augment=True, segment_eye=True)
    for seed in range(20):
        random.seed(seed)
        torch.manual_seed(seed)
        _, targets = dataset[0]
        assert targets.shape == (2, 148, 148)
        assert torch.equal(targets[0], targets[1])
    dataset.eye_mask_paths[0].unlink()
    _, targets = dataset[0]
    assert (targets[1] == -1).all()
    assert targets[0].min() >= 0


def test_unknown_eye_targets_have_zero_gradient_but_known_empty_eyes_train():
    criterion = trainer.make_criterion(trainer.TrainingConfig(eye_segmentation=True))
    logits = torch.zeros(2, 2, 8, 8, requires_grad=True)
    targets = torch.zeros_like(logits)
    targets[0, 1] = -1
    criterion(logits, targets).backward()
    assert not logits.grad[0, 1].any()
    assert (logits.grad[1, 1] > 0).all()
    assert (logits.grad[:, 0] > 0).all()
    logits.grad = None
    targets[:, 1] = -1
    criterion(logits, targets).backward()
    assert not logits.grad[:, 1].any()


@pytest.mark.parametrize("geometry", [False, True])
@pytest.mark.parametrize("split_eye_decoder", [False, True])
def test_checkpoint_upgrade_and_downgrade_preserve_the_pupil_and_geometry(
    tmp_path, geometry, split_eye_decoder
):
    old = (GeometryUNet if geometry else UNet)(use_attention=False).eval()
    source = tmp_path / "old.pth"
    torch.save(old.state_dict(), source)
    config = trainer.TrainingConfig(
        finetune_checkpoint=source,
        geometry_loss=geometry,
        eye_segmentation=True,
        split_eye_decoder=split_eye_decoder,
    )
    joint = trainer._build_training_model(config, torch.device("cpu")).eval()
    x = torch.rand(2, 1, 148, 148)
    with torch.no_grad():
        torch.testing.assert_close(joint(x)[:, :1], old(x))
        if geometry:
            torch.testing.assert_close(
                joint.forward_with_geometry(x)[1], old.forward_with_geometry(x)[1]
            )
    path = tmp_path / "joint.pth"
    torch.save(joint.state_dict(), path)
    loaded = load_unet_checkpoint(path, torch.device("cpu"))
    assert loaded.outc.out_channels == 2
    assert (loaded.eye_conv2 is not None) == split_eye_decoder
    with torch.no_grad():
        torch.testing.assert_close(loaded(x), joint(x))
    restored = trainer._build_training_model(
        replace(
            config,
            finetune_checkpoint=path,
            eye_segmentation=False,
            split_eye_decoder=False,
        ),
        torch.device("cpu"),
    ).eval()
    with torch.no_grad():
        torch.testing.assert_close(restored(x), joint(x)[:, :1])


def test_eye_metrics_exclude_unreviewed_frames_and_do_not_change_pupil_calibration():
    probability = torch.zeros(2, 2, 8, 8)
    target = probability.clone()
    probability[:, 0, 2:5, 2:5] = 0.8
    target[:, 0, 2:5, 2:5] = 1
    target[0, 1] = -1
    probability[0, 1] = 1
    report = trainer.evaluate_thresholds(probability, target, (0.5,), 15, 80, 0.45)
    assert report.macro_iou == pytest.approx(1)
    assert report.eye_iou == 1 and report.eye_labeled_images == 1


@pytest.mark.parametrize("split_eye_decoder", [False, True])
def test_joint_training_updates_both_segmentation_channels_and_inference_saves_overlay(
    tmp_path, split_eye_decoder
):
    image, _ = make_pool(tmp_path)
    config = trainer.TrainingConfig(
        labeled_frames_dir=tmp_path / "labeled_frames",
        checkpoint_dir=tmp_path / "run",
        train_all_labeled_frames=True,
        eye_segmentation=True,
        geometry_loss=True,
        split_eye_decoder=split_eye_decoder,
        max_epochs=1,
        batch_size=1,
        device="cpu",
    )
    torch.manual_seed(config.seed)
    initial = trainer._build_training_model(config, torch.device("cpu")).state_dict()
    trainer.run_training(config)
    checkpoint = tmp_path / "run/all_data_geometry.pth"
    loaded = load_unet_checkpoint(checkpoint, torch.device("cpu"))
    for channel in (0, 1):
        assert not torch.equal(
            initial["outc.weight"][channel], loaded.state_dict()["outc.weight"][channel]
        )
    result = analyze_frames(
        image.parent,
        checkpoint=checkpoint,
        result_dir=tmp_path / "results",
        output_mask_dir=tmp_path / "overlays",
        num_workers=0,
    )
    assert list((tmp_path / "overlays").iterdir()) == [tmp_path / "overlays" / image.name]
    assert result.analysis_table["estimated_eye_area"].iloc[0] >= 0
    eye_columns = [
        "estimated_eye_area",
        "eye_width",
        "eye_height",
        "eye_aspect_ratio",
        "eye_flag",
    ]
    assert result.analysis_table.columns.tolist()[-len(eye_columns) :] == eye_columns
    with result.csv_path.open(newline="", encoding="utf-8") as csv_file:
        assert next(csv.reader(csv_file)) == result.analysis_table.columns.tolist()
    assert result.plot_path.is_file()


def test_cli_keeps_eye_mode_opt_in_and_recipe_can_record_it(tmp_path, monkeypatch):
    pool = tmp_path / "labeled_frames"
    pool.mkdir()
    (tmp_path / "training_data_split.json").write_text("{}")
    captured = []
    monkeypatch.setattr(run_train.trainer, "run_training", captured.append)
    run_train.main(
        ["--labeled_frames_dir", str(pool), "--eye-segmentation", "--eye-loss-weight", "0.5"]
    )
    assert captured[0].eye_segmentation and captured[0].eye_loss_weight == 0.5
    run_train.main(["--labeled_frames_dir", str(pool)])
    assert not captured[1].eye_segmentation


def test_eye_area_excludes_padding_and_eye_threshold_does_not_affect_pupils(tmp_path):
    image = tmp_path / "eye_00001.png"
    Image.new("L", (40, 20), 100).save(image)
    model = UNet(out_channels=2)
    with torch.no_grad():
        model.outc.weight.zero_()
        model.outc.bias.copy_(torch.tensor([-20.0, 2.0]))
    path = tmp_path / "joint.pth"
    torch.save(model.state_dict(), path)
    frames = frames_from_image_directory(tmp_path)
    low = next(iter_pupil_predictions(path, frames, num_workers=0, eye_thresh=0.5))
    high = next(iter_pupil_predictions(path, frames, num_workers=0, eye_thresh=0.99))
    assert low.eye_area_input_pixels == pytest.approx(800)
    assert high.eye_area_input_pixels == 0
    assert not low.binary_mask.any() and not high.binary_mask.any()


def test_validation_aggregates_sparse_eye_loss_over_only_reviewed_images():
    from torch.utils.data import DataLoader, TensorDataset

    images = torch.zeros(3, 1, 8, 8)
    targets = torch.zeros(3, 2, 8, 8)
    targets[:2, 1] = -1
    targets[2, 1] = 1
    logits = torch.zeros(3, 2, 8, 8)
    logits[2, 1] = 2

    class FixedModel(torch.nn.Module):
        def forward(self, batch):
            # Encode the sample index in the input for different batch sizes.
            return logits[batch[:, 0, 0, 0].long()]

    images[:, 0, 0, 0] = torch.arange(3)
    criterion = trainer.make_criterion(trainer.TrainingConfig(eye_segmentation=True))
    values = []
    for batch_size in (1, 2, 3):
        loader = DataLoader(TensorDataset(images, targets), batch_size=batch_size)
        values.append(
            trainer._collect_validation(FixedModel(), loader, criterion, torch.device("cpu"))[0]
        )
    assert values == pytest.approx([values[0]] * 3)


def test_joint_training_refuses_a_split_without_any_reviewed_eye_targets(tmp_path):
    make_pool(tmp_path, eye=False)
    config = trainer.TrainingConfig(
        labeled_frames_dir=tmp_path / "labeled_frames",
        checkpoint_dir=tmp_path / "run",
        train_all_labeled_frames=True,
        eye_segmentation=True,
        max_epochs=1,
        device="cpu",
    )
    with pytest.raises(ValueError, match="no reviewed eye masks"):
        trainer.run_training(config)
    assert not (tmp_path / "run").exists()


def test_validation_checkpoint_and_packaging_retain_eye_provenance(tmp_path, monkeypatch):
    from training.package_checkpoint import build_packaged_metadata

    image, mask = make_pool(tmp_path)
    dataset = SegmentationDataset([image], [mask], segment_eye=True)
    monkeypatch.setattr(trainer, "make_split_datasets", lambda _: (dataset, dataset))
    monkeypatch.setattr(trainer, "split_description", lambda _: "synthetic validation integration")
    config = trainer.TrainingConfig(
        checkpoint_dir=tmp_path / "selected",
        eye_segmentation=True,
        use_attention=False,
        max_epochs=1,
        batch_size=1,
        device="cpu",
    )
    path = trainer.run_training(config)
    metadata = json.loads(path.with_suffix(".json").read_text())
    assert metadata["eye_labeled_images"] == 1 and metadata["eye_iou"] is not None
    assert metadata["segmentation_channels"] == ["pupil", "eye"]
    packaged = build_packaged_metadata(metadata, validation_note="Synthetic integration only.")
    assert packaged["training"]["segmentation_channels"] == ["pupil", "eye"]
    assert packaged["training"]["eye_prediction_threshold"] == 0.5
    assert load_unet_checkpoint(path, torch.device("cpu")).outc.out_channels == 2


@pytest.mark.parametrize("split_eye_decoder", [False, True])
def test_cv_eye_settings_round_trip_through_refit_recipe(tmp_path, split_eye_decoder):
    summary = tmp_path / "summary.json"
    summary.write_text("{}")
    config = trainer.TrainingConfig(
        eye_segmentation=True, eye_loss_weight=0.3, split_eye_decoder=split_eye_decoder
    )
    metadata = {
        "best_epoch": 5,
        "prediction_threshold": 0.6,
        "config": {"eye_segmentation": True, "eye_loss_weight": 0.3},
    }
    recipe = run_cross_validation.all_labeled_training_config(
        summary, [{"metadata": metadata}], config, trainer
    )
    path = tmp_path / "recipe.json"
    path.write_text(json.dumps(recipe))
    restored, _ = run_train._training_config(path, tmp_path / "labeled_frames", None)
    assert restored.eye_segmentation and restored.eye_loss_weight == 0.3
    assert restored.split_eye_decoder == split_eye_decoder
    disabled, _ = run_train._training_config(
        path, tmp_path / "labeled_frames", None, eye_segmentation_override=False
    )
    assert not disabled.eye_segmentation
    assert not disabled.split_eye_decoder
