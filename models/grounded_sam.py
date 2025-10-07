"""Core data structures and model helpers for the Grounded SAM pipeline."""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import numpy as np
import requests
import torch
from PIL import Image
from transformers import AutoModelForMaskGeneration, AutoProcessor, pipeline


@dataclass
class BoundingBox:
    """Axis-aligned bounding box expressed in pixel coordinates."""

    xmin: int
    ymin: int
    xmax: int
    ymax: int

    def as_xyxy(self) -> List[int]:
        """Return bounding box coordinates as ``xmin, ymin, xmax, ymax``."""
        return [self.xmin, self.ymin, self.xmax, self.ymax]


@dataclass
class DetectionResult:
    """Prediction produced by GroundingDINO and optionally refined by SAM."""

    label: str
    score: float
    box: BoundingBox
    mask: Optional[np.ndarray] = None


@dataclass
class SegmenterBundle:
    """Convenience wrapper for a SAM model and its processor."""

    model: AutoModelForMaskGeneration
    processor: AutoProcessor
    device: torch.device


def load_image(image_source: Path | str) -> Image.Image:
    """Load an RGB image from disk or HTTP."""
    if isinstance(image_source, Path):
        image_source = str(image_source)

    if image_source.startswith("http"):
        response = requests.get(image_source, stream=True, timeout=30)
        response.raise_for_status()
        return Image.open(response.raw).convert("RGB")

    return Image.open(image_source).convert("RGB")


def prepare_detector(model_id: str, device: Optional[str] = None):
    """Initialise a GroundingDINO pipeline for reuse across frames."""
    if device is None:
        device_index = 0 if torch.cuda.is_available() else -1
    elif device.isdigit():
        device_index = int(device)
    elif device.lower() == "cpu":
        device_index = -1
    else:
        # Allow strings such as "cuda:1"
        device_index = 0 if torch.cuda.is_available() else -1

    return pipeline(
        model=model_id,
        task="zero-shot-object-detection",
        device=device_index,
    )


def _to_detection(result: dict) -> DetectionResult:
    box = result["box"]
    return DetectionResult(
        label=result["label"],
        score=float(result["score"]),
        box=BoundingBox(
            xmin=int(round(box["xmin"])),
            ymin=int(round(box["ymin"])),
            xmax=int(round(box["xmax"])),
            ymax=int(round(box["ymax"])),
        ),
    )


def detect_objects(
    detector,
    image: Image.Image,
    labels: Sequence[str],
    threshold: float,
) -> List[DetectionResult]:
    """Run GroundingDINO and return structured detections."""
    if not labels:
        return []

    processed_labels = [
        label if label.endswith(".") else f"{label}."
        for label in labels
    ]
    raw_results = detector(
        image,
        candidate_labels=processed_labels,
        threshold=threshold,
    )

    return [
        _to_detection(raw)
        for raw in raw_results
    ]


def prepare_segmenter(
    model_id: str,
    device: Optional[str] = None,
) -> SegmenterBundle:
    """Instantiate SAM model and processor ready for mask generation."""
    if device is None:
        resolved_device = torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu"
        )
    else:
        resolved_device = torch.device(device)

    model = AutoModelForMaskGeneration.from_pretrained(model_id)
    model.to(resolved_device)
    processor = AutoProcessor.from_pretrained(
        model_id,
        use_fast=True,
    )

    return SegmenterBundle(
        model=model,
        processor=processor,
        device=resolved_device,
    )


def _refine_masks(
    masks: torch.BoolTensor,
    polygon_refinement: bool,
) -> List[np.ndarray]:
    """Convert SAM masks to uint8 and optionally fit polygons."""
    masks = masks.to(torch.float32).permute(0, 2, 3, 1).mean(dim=-1)
    binary_masks = (masks > 0).to(torch.uint8).cpu().numpy()
    mask_list = list(binary_masks)

    if polygon_refinement:
        # Lazy import avoids circular dependency between utils and models.
        from ..utils.annotations import (
            mask_to_polygon,
            polygon_to_mask,
        )

        for index, mask in enumerate(mask_list):
            polygon = mask_to_polygon(mask)
            mask_list[index] = polygon_to_mask(
                polygon,
                mask.shape,
            )

    return mask_list


def segment_objects(
    bundle: SegmenterBundle,
    image: Image.Image,
    detections: Iterable[DetectionResult],
    polygon_refinement: bool,
) -> List[DetectionResult]:
    """Attach SAM masks to each detection."""
    detections = list(detections)
    if not detections:
        return detections

    boxes = [[det.box.as_xyxy() for det in detections]]
    inputs = bundle.processor(
        images=image,
        input_boxes=boxes,
        return_tensors="pt",
    ).to(bundle.device)
    outputs = bundle.model(**inputs)
    processed_masks = bundle.processor.post_process_masks(
        masks=outputs.pred_masks,
        original_sizes=inputs.original_sizes,
        reshaped_input_sizes=inputs.reshaped_input_sizes,
    )[0]

    refined_masks = _refine_masks(processed_masks, polygon_refinement)

    for detection, mask in zip(detections, refined_masks):
        detection.mask = mask

    return detections
