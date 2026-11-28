"""Independent Labelme eye targets; missing annotations are never negatives."""

import math

from PIL import Image, ImageDraw

EYE_LABELS = {"eye", "no_visible_eye", "eye_uncertain"}
_COORDINATE_TOLERANCE = 1e-6


def eye_target(annotation: dict, size: tuple[int, int]) -> tuple[str, Image.Image | None]:
    """Return positive, empty, uncertain, or unreviewed and an optional binary mask."""
    flags = annotation.get("flags") or {}
    for name in ("no_visible_eye", "eye_uncertain"):
        if not isinstance(flags.get(name, False), bool):
            raise ValueError(f"{name} must be a boolean image flag.")
    shapes = [
        s
        for s in annotation.get("shapes", [])
        if str(s.get("label", "")).strip().casefold() == "eye"
    ]
    labels = {str(s.get("label", "")).strip().casefold() for s in annotation.get("shapes", [])}
    # Marker geometry is ignored, matching the existing no_visible_pupil workflow.
    empty = flags.get("no_visible_eye", False) or "no_visible_eye" in labels
    uncertain = flags.get("eye_uncertain", False) or "eye_uncertain" in labels
    if sum((bool(shapes), empty, uncertain)) > 1:
        raise ValueError("Eye polygon, no_visible_eye, and eye_uncertain are contradictory.")
    if not shapes and not empty:
        return ("uncertain" if uncertain else "unreviewed"), None
    mask = Image.new("L", size, 0)
    draw = ImageDraw.Draw(mask)
    for shape in shapes:
        points = shape.get("points", [])
        if shape.get("shape_type", "polygon") != "polygon" or len(points) < 3:
            raise ValueError("Eye targets must be polygons with at least three points.")
        if any(
            len(point) != 2
            or any(not math.isfinite(float(value)) for value in point)
            or not (
                -_COORDINATE_TOLERANCE <= point[0] <= size[0] + _COORDINATE_TOLERANCE
                and -_COORDINATE_TOLERANCE <= point[1] <= size[1] + _COORDINATE_TOLERANCE
            )
            for point in points
        ):
            raise ValueError("Eye polygon coordinates must be finite and within the image.")
        # Labelme can serialize an edge coordinate as -1e-15 rather than zero.
        # Normalize only numerical round-off; genuinely outside points still fail.
        clipped = [
            (min(max(float(x), 0), size[0]), min(max(float(y), 0), size[1])) for x, y in points
        ]
        draw.polygon(clipped, fill=255)
    if shapes and mask.getbbox() is None:
        raise ValueError("Eye polygon has no rasterized foreground.")
    return ("positive" if shapes else "empty"), mask
