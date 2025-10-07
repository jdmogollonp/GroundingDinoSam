"""Drawing helpers for Grounded SAM outputs."""

from typing import Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

from ..models.grounded_sam import DetectionResult

# Predefined vibrant BGR colours for overlays.
_COLOR_PALETTE: Sequence[Tuple[int, int, int]] = (
    (255, 191, 0),    # Deep sky yellow
    (0, 204, 255),    # Neon cyan
    (255, 71, 178),   # Hot pink
    (0, 255, 154),    # Mint green
    (255, 115, 0),    # Orange
    (153, 51, 255),   # Violet
)
_FONT = cv2.FONT_HERSHEY_SIMPLEX


def mask_to_polygon(mask: np.ndarray) -> List[List[int]]:
    """Extract a polygon from a binary mask."""
    if mask.max() == 0:
        return []

    contours, _ = cv2.findContours(
        mask.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    if not contours:
        return []
    largest_contour = max(contours, key=cv2.contourArea)
    return largest_contour.reshape(-1, 2).tolist()


def polygon_to_mask(
    polygon: List[List[int]],
    image_shape: Tuple[int, int],
) -> np.ndarray:
    """Convert a polygon back into a filled binary mask."""
    mask = np.zeros(image_shape, dtype=np.uint8)
    if polygon:
        coordinates = np.array(polygon, dtype=np.int32)
        cv2.fillPoly(mask, [coordinates], color=255)
    return mask


def _ensure_bgr(image: Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(image, Image.Image):
        image = np.array(image.convert("RGB"))
        return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)


def _apply_mask(
    canvas: np.ndarray,
    mask: np.ndarray,
    color: Tuple[int, int, int],
    alpha: float = 0.45,
) -> np.ndarray:
    coloured = np.zeros_like(canvas)
    coloured[mask.astype(bool)] = color
    return cv2.addWeighted(canvas, 1.0, coloured, alpha, 0)


def _draw_label(
    canvas: np.ndarray,
    text: str,
    top_left: Tuple[int, int],
    color: Tuple[int, int, int],
) -> None:
    text_scale = 0.6
    text_thickness = 2
    padding = 6
    text_size, baseline = cv2.getTextSize(
        text,
        _FONT,
        text_scale,
        text_thickness,
    )
    x1, y1 = top_left
    x2 = x1 + text_size[0] + 2 * padding
    y2 = y1 + text_size[1] + 2 * padding
    cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 0, 0), thickness=-1)
    text_origin = (x1 + padding, y2 - padding - baseline // 2)
    cv2.putText(
        canvas,
        text,
        text_origin,
        _FONT,
        text_scale,
        color,
        text_thickness,
        lineType=cv2.LINE_AA,
    )


def _draw_frame_index(canvas: np.ndarray, frame_number: int) -> None:
    text = f"Frame: # {frame_number}"
    text_scale = 0.7
    thickness = 2
    padding = 10
    margin = 18

    text_size, baseline = cv2.getTextSize(
        text,
        _FONT,
        text_scale,
        thickness,
    )
    box_width, box_height = text_size
    x2 = canvas.shape[1] - margin
    y2 = canvas.shape[0] - margin
    x1 = x2 - box_width - 2 * padding
    y1 = y2 - box_height - 2 * padding

    cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 0, 0), thickness=-1)
    text_origin = (x1 + padding, y2 - padding - baseline // 2)
    cv2.putText(
        canvas,
        text,
        text_origin,
        _FONT,
        text_scale,
        (0, 255, 255),
        thickness,
        lineType=cv2.LINE_AA,
    )


def annotate_frame(
    image: Image.Image | np.ndarray,
    detections: Iterable[DetectionResult],
    draw_masks: bool,
    draw_boxes: bool,
    frame_number: Optional[int] = None,
    draw_contours: bool = False,
    box_thickness: int = 5,
) -> Image.Image:
    """Draw masks, boxes, and optional frame index onto a copy of the image."""
    canvas = _ensure_bgr(image)
    detections = list(detections)

    if draw_masks:
        for colour, detection in zip(_COLOR_PALETTE, detections):
            if detection.mask is None:
                continue
            canvas = _apply_mask(canvas, detection.mask, colour)

    if draw_contours:
        for colour, detection in zip(_COLOR_PALETTE, detections):
            if detection.mask is None:
                continue
            contours, _ = cv2.findContours(
                detection.mask.astype(np.uint8),
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE,
            )
            cv2.drawContours(
                canvas,
                contours,
                contourIdx=-1,
                color=colour,
                thickness=3,
            )

    if draw_boxes:
        for colour, detection in zip(_COLOR_PALETTE, detections):
            box = detection.box
            cv2.rectangle(
                canvas,
                (box.xmin, box.ymin),
                (box.xmax, box.ymax),
                colour,
                thickness=box_thickness,
            )
            label_text = f"{detection.label} {detection.score:.2f}"
            _draw_label(
                canvas,
                label_text,
                (box.xmin, max(box.ymin - 40, 0)),
                colour,
            )

    if frame_number is not None:
        _draw_frame_index(canvas, frame_number)

    canvas_rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    return Image.fromarray(canvas_rgb)
