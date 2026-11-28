import json

import numpy as np
import pytest
from PIL import Image

from training.regenerate_masks import regenerate_masks


def make_annotation(pool, name, *, eye=True):
    directory = pool / "session/images"
    directory.mkdir(parents=True, exist_ok=True)
    image = directory / f"{name}.png"
    Image.new("L", (16, 16), 100).save(image)
    shapes = [
        {"label": "pupil", "shape_type": "polygon", "points": [[5, 5], [10, 5], [10, 10], [5, 10]]}
    ]
    if eye:
        shapes.append(
            {
                "label": "eye",
                "shape_type": "polygon",
                "points": [[2, 2], [13, 2], [13, 13], [2, 13]],
            }
        )
    path = image.with_suffix(".json")
    path.write_text(
        json.dumps(
            {
                "imagePath": image.name,
                "imageWidth": 16,
                "imageHeight": 16,
                "shapes": shapes,
                "flags": {},
            }
        )
    )
    return image, path


def test_regeneration_updates_masks_without_touching_sources_or_split(tmp_path):
    pool = tmp_path / "labeled_frames"
    image, path = make_annotation(pool, "frame_00001")
    split = tmp_path / "training_data_split.json"
    split.write_text('{"frozen":true}')
    before = {p: p.read_bytes() for p in (image, path, split)}
    assert regenerate_masks(pool, dry_run=True)["masks_updated"] == 1
    assert not (pool / "session/masks").exists()
    regenerate_masks(pool)
    assert int((np.asarray(Image.open(pool / "session/masks/frame_00001.png")) > 0).sum()) == 36
    assert (
        int((np.asarray(Image.open(pool / "session/eye_masks/frame_00001.png")) > 0).sum()) == 144
    )
    masks = {p: p.read_bytes() for p in pool.glob("session/*/*.png")}
    assert regenerate_masks(pool)["masks_unchanged"] == 1
    assert all(p.read_bytes() == contents for p, contents in masks.items())
    assert all(p.read_bytes() == contents for p, contents in before.items())


def test_entire_batch_is_validated_before_any_mask_is_changed(tmp_path):
    pool = tmp_path / "labeled_frames"
    make_annotation(pool, "frame_00001")
    _, path = make_annotation(pool, "frame_00002")
    data = json.loads(path.read_text())
    data["shapes"][0]["points"] = []
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Invalid pupil"):
        regenerate_masks(pool)
    assert not (pool / "session/masks").exists()


def test_closed_and_unreviewed_eye_targets_stay_distinct(tmp_path):
    pool = tmp_path / "labeled_frames"
    _, path = make_annotation(pool, "frame_00001", eye=False)
    data = json.loads(path.read_text())
    data["flags"] = {"no_visible_eye": True}
    path.write_text(json.dumps(data))
    regenerate_masks(pool)
    mask = pool / "session/eye_masks/frame_00001.png"
    assert mask.is_file() and not np.asarray(Image.open(mask)).any()
    data["flags"] = {}
    path.write_text(json.dumps(data))
    regenerate_masks(pool)
    assert not mask.exists()
