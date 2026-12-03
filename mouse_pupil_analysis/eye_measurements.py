"""Measure visible eye openings."""

from typing import NamedTuple

import cv2
import numpy as np

from mouse_pupil_analysis.preprocessing import resize_scale


class EyeOpening(NamedTuple):
    eye_width_input_pixels: float
    eye_height_input_pixels: float
    eye_component_count: int


def measure_eye_opening(
    mask: np.ndarray | None, original_size: tuple[int, int]
) -> EyeOpening | None:
    """Return the largest component's bounding box size and the total blob count."""
    if mask is None:
        return None

    label_count, _, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    component_count = label_count - 1
    if component_count == 0:
        return EyeOpening(0.0, 0.0, 0)

    largest = stats[1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])]
    scale_x, scale_y, _, _ = resize_scale(*original_size)
    return EyeOpening(
        float(largest[cv2.CC_STAT_WIDTH] / scale_x),
        float(largest[cv2.CC_STAT_HEIGHT] / scale_y),
        component_count,
    )
