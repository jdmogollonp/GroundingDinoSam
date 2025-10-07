"""Pipeline orchestration for Grounded SAM frame processing."""

import logging
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from PIL import Image

from .models.grounded_sam import (
    DetectionResult,
    SegmenterBundle,
    detect_objects,
    load_image,
    prepare_detector,
    prepare_segmenter,
    segment_objects,
)
from .utils.annotations import annotate_frame
from .utils.filesystem import (
    ensure_directory,
    frame_filename,
    list_image_files,
)


class PipelineError(RuntimeError):
    """Raised when processing a frame fails irrecoverably."""


LOGGER = logging.getLogger(__name__)


def _normalise_prompts(prompts: Sequence[str] | str) -> List[str]:
    if isinstance(prompts, str):
        return [prompts]
    return [prompt.strip() for prompt in prompts if prompt.strip()]


def run_sequence(
    input_dir: Path,
    output_dir: Path,
    prompts: Sequence[str] | str,
    threshold: float,
    detector_model: str,
    segmenter_model: str,
    draw_masks: bool,
    draw_boxes: bool,
    draw_contours: bool = False,
    show_frame_index: bool = False,
    polygon_refinement: bool = True,
    starting_frame_index: int = 0,
    detector=None,
    segmenter_bundle: Optional[SegmenterBundle] = None,
    detector_device: Optional[str] = None,
    segmenter_device: Optional[str] = None,
    verbose: bool = True,
    max_frames: Optional[int] = None,
    frame_indices: Optional[Sequence[int]] = None,
) -> List[Path]:
    """Process an image sequence and return paths to annotated frames."""
    prompt_list = _normalise_prompts(prompts)
    if not prompt_list:
        raise ValueError("At least one prompt is required.")

    frames = list_image_files(Path(input_dir))
    if not frames:
        raise ValueError(f"No images found in {input_dir}")

    ensure_directory(Path(output_dir))

    detector = detector or prepare_detector(detector_model, detector_device)
    bundle = segmenter_bundle
    if draw_masks:
        bundle = bundle or prepare_segmenter(segmenter_model, segmenter_device)

    if frame_indices is not None:
        unique_indices = sorted({int(idx) for idx in frame_indices})
        for idx in unique_indices:
            if idx < 0 or idx >= len(frames):
                message = (
                    f"Frame index {idx} out of range (0..{len(frames) - 1})"
                )
                raise ValueError(message)
        selected = [(idx, frames[idx]) for idx in unique_indices]
    else:
        selected = list(enumerate(frames))

    output_paths: List[Path] = []

    for offset, (original_index, frame_path) in enumerate(selected):
        frame_number = starting_frame_index + original_index
        if verbose:
            LOGGER.info(
                "Processing %s -> frame %s",
                frame_path.name,
                frame_number,
            )

        try:
            image = load_image(frame_path)
            detections = detect_objects(
                detector,
                image,
                prompt_list,
                threshold,
            )
            if draw_masks and detections:
                detections = segment_objects(
                    bundle,
                    image,
                    detections,
                    polygon_refinement,
                )

            annotated = annotate_frame(
                image=image,
                detections=detections,
                draw_masks=draw_masks,
                draw_boxes=draw_boxes,
                draw_contours=draw_contours,
                frame_number=(
                    frame_number if show_frame_index else None
                ),
            )
            output_path = Path(output_dir) / frame_filename(frame_number)
            annotated.save(output_path)
            output_paths.append(output_path)
            if max_frames is not None and len(output_paths) >= max_frames:
                break
        except (
            FileNotFoundError,
            ValueError,
        ) as exc:  # pragma: no cover - defensive logging
            LOGGER.error(
                "Validation failed for frame %s: %s",
                frame_path,
                exc,
            )
            raise PipelineError(str(exc)) from exc
        except RuntimeError as exc:  # pragma: no cover - defensive logging
            LOGGER.error(
                "Runtime failure in detector/segmenter for frame %s",
                frame_path,
                exc_info=exc,
            )
            raise PipelineError(str(exc)) from exc
        except Exception as exc:  # pragma: no cover - defensive logging
            LOGGER.exception("Unexpected failure processing %s", frame_path)
            raise PipelineError(str(exc)) from exc

    return output_paths


def run_single_frame(
    input_dir: Path,
    output_dir: Path,
    frame_index: int,
    prompts: Sequence[str] | str,
    threshold: float,
    detector_model: str,
    segmenter_model: str,
    draw_masks: bool,
    draw_boxes: bool,
    draw_contours: bool = False,
    show_frame_index: bool = False,
    polygon_refinement: bool = True,
    detector=None,
    segmenter_bundle: Optional[SegmenterBundle] = None,
    detector_device: Optional[str] = None,
    segmenter_device: Optional[str] = None,
) -> Tuple[Path, Image.Image, List[DetectionResult]]:
    """Process one frame and return the saved path plus working artefacts."""
    frames = list_image_files(Path(input_dir))
    if not frames:
        raise ValueError(f"No images found in {input_dir}")
    if frame_index < 0 or frame_index >= len(frames):
        message = (
            f"Frame index {frame_index} out of range (0..{len(frames) - 1})"
        )
        raise ValueError(message)

    ensure_directory(Path(output_dir))

    detector = detector or prepare_detector(detector_model, detector_device)
    bundle = None
    if draw_masks:
        bundle = segmenter_bundle or prepare_segmenter(
            segmenter_model,
            segmenter_device,
        )

    image_path = frames[frame_index]
    image = load_image(image_path)
    detections = detect_objects(
        detector,
        image,
        _normalise_prompts(prompts),
        threshold,
    )
    if draw_masks and detections:
        detections = segment_objects(
            bundle,
            image,
            detections,
            polygon_refinement,
        )

    annotated = annotate_frame(
        image=image,
        detections=detections,
        draw_masks=draw_masks,
        draw_boxes=draw_boxes,
        draw_contours=draw_contours,
        frame_number=frame_index if show_frame_index else None,
    )
    output_path = Path(output_dir) / frame_filename(frame_index)
    annotated.save(output_path)

    return output_path, image, detections
