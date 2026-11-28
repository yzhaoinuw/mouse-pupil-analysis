"""Historical manifest-backed eye-only migration with strict source hash checks.

For the consolidated active pool, edit the JSONs beside the images and use
training/regenerate_masks.py. This tool remains for older matching workspaces.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training._eye_labels import EYE_LABELS, eye_target


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _inside(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Path escapes its data root: {relative}")
    return path


def import_eye_labels(workspace: Path, data_root: Path, *, dry_run: bool = False) -> dict:
    """Validate the complete working batch before updating only reviewed eye targets."""
    workspace, data_root = Path(workspace).resolve(), Path(data_root).resolve()
    manifest = json.loads((workspace / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != 1:
        raise ValueError("Eye workspace manifest must use schema 1.")
    split_path = data_root / "training_data_split.json"
    split = json.loads(split_path.read_text(encoding="utf-8"))
    canonical = {entry["image"]: entry for entry in split["images"]}
    plans = []
    statuses = Counter()
    seen = set()
    for entry in manifest["images"]:
        source = canonical.get(entry["original_image"])
        if (
            source is None
            or source["mask"] != entry["original_pupil_mask"]
            or source["session"] != entry["session"]
        ):
            raise ValueError("Workspace frame does not match the current session split.")
        if source["key"] in seen:
            raise ValueError(f"Duplicate workspace frame: {source['key']}")
        seen.add(source["key"])
        original = _inside(
            data_root / "labeled_frames", str(Path(source["image"]).relative_to("labeled_frames"))
        )
        pupil_path = _inside(data_root, source["mask"])
        if not pupil_path.is_relative_to(data_root / "labeled_frames"):
            raise ValueError("Pupil mask is outside labeled_frames.")
        working = _inside(workspace, entry["image"])
        if _hash(original) != entry["image_sha256"] or _hash(working) != entry["image_sha256"]:
            raise ValueError(f"Image changed since workspace preparation: {working}")
        if _hash(pupil_path) != entry["pupil_mask_sha256"]:
            raise ValueError(f"Pupil mask changed since workspace preparation: {pupil_path}")
        annotation_path = _inside(workspace, entry["annotation"])
        annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
        if Path(annotation.get("imagePath", "")).name != working.name:
            raise ValueError(f"Annotation names a different image: {annotation_path}")
        with Image.open(original) as image:
            size = image.size
        if (annotation.get("imageWidth"), annotation.get("imageHeight")) != size:
            raise ValueError(f"Annotation image size differs: {annotation_path}")
        labels = {str(s.get("label", "")).strip().casefold() for s in annotation.get("shapes", [])}
        if labels - ({"pupil", "no_visible_pupil", "uncertain"} | EYE_LABELS):
            raise ValueError(f"Unsupported labels in {annotation_path}")
        pupil_shapes = [
            s for s in annotation.get("shapes", []) if str(s.get("label", "")).casefold() == "pupil"
        ]
        if pupil_shapes or "no_visible_pupil" in labels:
            raster = Image.new("L", size, 0)
            draw = ImageDraw.Draw(raster)
            for shape in pupil_shapes:
                if (
                    shape.get("shape_type", "polygon") != "polygon"
                    or len(shape.get("points", [])) < 3
                ):
                    raise ValueError(f"Invalid pupil polygon: {annotation_path}")
                draw.polygon([tuple(point) for point in shape["points"]], fill=255)
            with Image.open(pupil_path) as pupil:
                if pupil.size != size:
                    raise ValueError(f"Pupil mask size differs from its image: {pupil_path}")
                if (
                    raster.tobytes()
                    != pupil.convert("L").point(lambda value: 255 if value else 0).tobytes()
                ):
                    raise ValueError(
                        f"Pupil annotation changed; this command updates eyes only: {annotation_path}"
                    )
        status, mask = eye_target(annotation, size)
        statuses[status] += 1
        if status == "unreviewed":
            continue
        target = pupil_path.parent.parent / "eye_masks" / pupil_path.name
        if not target.resolve().is_relative_to(pupil_path.parent.parent.resolve()):
            raise ValueError("Eye mask destination escapes its recording session.")
        buffer = io.BytesIO()
        if mask is not None:
            mask.save(buffer, format="PNG")
        plans.append((target, buffer.getvalue() if mask is not None else None))
    # No writes occur until all source identities and annotations have passed.
    if not dry_run:
        for target, contents in plans:
            if contents is None:
                target.unlink(missing_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_suffix(".png.tmp")
                temporary.write_bytes(contents)
                temporary.replace(target)
    return {"dry_run": dry_run, "frames": len(seen), **dict(statuses)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = import_eye_labels(args.workspace, args.data_root, dry_run=args.dry_run)
    except (ValueError, KeyError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
