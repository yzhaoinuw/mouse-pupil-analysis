"""Regenerate existing pupil/eye masks from the active per-image Labelme JSONs."""

from __future__ import annotations

import argparse
import io
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training._eye_labels import EYE_LABELS, eye_target


def _same_mask(path: Path, mask: Image.Image | None) -> bool:
    if mask is None:
        return not path.exists()
    if not path.exists():
        return False
    with Image.open(path) as image:
        return image.size == mask.size and np.array_equal(
            np.asarray(image.convert("L")) > 0, np.asarray(mask) > 0
        )


def regenerate_masks(pool: Path, *, dry_run: bool = False) -> dict:
    """Validate every active annotation before replacing any derived masks.

    Unknown eyes have no mask. Uncertain pupil frames belong in uncertain/, not
    images/. JSONs and source images are never modified by this command.
    """
    pool = Path(pool).resolve()
    if pool.name != "labeled_frames" or not pool.is_dir():
        raise ValueError("Expected an existing labeled_frames directory.")
    plans = []
    counts = Counter()
    for image_path in sorted(pool.glob("*/images/*.png")):
        annotation_path = image_path.with_suffix(".json")
        data = json.loads(annotation_path.read_text(encoding="utf-8"))
        if Path(data.get("imagePath", "")).name != image_path.name:
            raise ValueError(f"JSON names a different image: {annotation_path}")
        with Image.open(image_path) as image:
            size = image.size
        if (data.get("imageWidth"), data.get("imageHeight")) != size:
            raise ValueError(f"JSON dimensions differ from image: {annotation_path}")
        shapes = data.get("shapes", [])
        labels = {str(shape.get("label", "")).strip().casefold() for shape in shapes}
        if labels - (EYE_LABELS | {"pupil", "no_visible_pupil"}):
            raise ValueError(
                f"Unsupported/uncertain pupil label in {annotation_path}; "
                "keep uncertain pupil frames outside images/."
            )
        if labels & {"pupil", "no_visible_pupil"} not in ({"pupil"}, {"no_visible_pupil"}):
            raise ValueError(f"Need exactly one pupil label kind in {annotation_path}")
        pupil = Image.new("L", size, 0)
        draw = ImageDraw.Draw(pupil)
        for shape in shapes:
            if str(shape.get("label", "")).strip().casefold() != "pupil":
                continue
            points = shape.get("points", [])
            if (
                shape.get("shape_type", "polygon") != "polygon"
                or len(points) < 3
                or any(len(p) != 2 or not all(math.isfinite(float(v)) for v in p) for p in points)
            ):
                raise ValueError(f"Invalid pupil polygon in {annotation_path}")
            draw.polygon([tuple(point) for point in points], fill=255)
        status, eye = eye_target(data, size)
        counts["frames"] += 1
        counts[f"eye_{status}"] += 1
        session = image_path.parent.parent
        for folder, mask in (("masks", pupil), ("eye_masks", eye)):
            target = session / folder / image_path.name
            if not target.resolve().is_relative_to(session.resolve()):
                raise ValueError("Mask destination escapes its recording session.")
            if _same_mask(target, mask):
                counts[f"{folder}_unchanged"] += 1
                continue
            buffer = io.BytesIO()
            if mask is not None:
                mask.save(buffer, format="PNG")
            plans.append((target, buffer.getvalue() if mask is not None else None))
            counts[f"{folder}_updated"] += 1
    if not counts["frames"]:
        raise ValueError("No active images found.")
    if not dry_run:
        for target, contents in plans:
            if contents is None:
                target.unlink(missing_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_suffix(".png.tmp")
                temporary.write_bytes(contents)
                temporary.replace(target)
    return {"dry_run": dry_run, **dict(counts)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labeled_frames_dir", type=Path, default=Path.cwd() / "labeled_frames")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = regenerate_masks(args.labeled_frames_dir, dry_run=args.dry_run)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
