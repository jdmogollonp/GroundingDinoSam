"""CLI entry-point for the GroundingDINO + SAM pipeline."""

import argparse
from pathlib import Path

from .pipeline import PipelineError, run_sequence


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Annotate image sequences with GroundingDINO and Segment Anything."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Directory containing input frames.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory to store annotated frames.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        nargs="+",
        required=True,
        help="One or more natural language prompts to search for.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.4,
        help="Confidence threshold for detections.",
    )
    parser.add_argument(
        "--detector-model",
        type=str,
        default="IDEA-Research/grounding-dino-base",
        help="Hugging Face identifier for the GroundingDINO model.",
    )
    parser.add_argument(
        "--segmenter-model",
        type=str,
        default="facebook/sam-vit-large",
        help="Hugging Face identifier for the SAM variant.",
    )
    parser.add_argument(
        "--detector-device",
        type=str,
        default=None,
        help="Torch device for the detector (e.g. 'cpu', 'cuda:0').",
    )
    parser.add_argument(
        "--segmenter-device",
        type=str,
        default=None,
        help="Torch device for the segmenter (e.g. 'cpu', 'cuda:0').",
    )
    parser.add_argument(
        "--polygon-refinement",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Convert SAM outputs to polygon-filled masks for smoother edges.",
    )
    parser.add_argument(
        "--draw-masks",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Overlay instance masks on the output frames.",
    )
    parser.add_argument(
        "--draw-contours",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Outline mask contours on the output frames.",
    )
    parser.add_argument(
        "--draw-boxes",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Draw bounding boxes with labels on the output frames.",
    )
    parser.add_argument(
        "--show-frame-index",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Render the frame index in the lower-right corner.",
    )
    parser.add_argument(
        "--starting-frame",
        type=int,
        default=0,
        help="Starting index used for naming outputs and annotations.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Limit how many frames are processed (useful for smoke tests).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Reduce console output to errors only.",
    )
    return parser


def main(args: list[str] | None = None) -> int:
    parser = build_parser()
    parsed = parser.parse_args(args=args)

    try:
        run_sequence(
            input_dir=parsed.input_dir,
            output_dir=parsed.output_dir,
            prompts=parsed.prompt,
            threshold=parsed.threshold,
            detector_model=parsed.detector_model,
            segmenter_model=parsed.segmenter_model,
            draw_masks=parsed.draw_masks,
            draw_boxes=parsed.draw_boxes,
            draw_contours=parsed.draw_contours,
            show_frame_index=parsed.show_frame_index,
            polygon_refinement=parsed.polygon_refinement,
            starting_frame_index=parsed.starting_frame,
            detector_device=parsed.detector_device,
            segmenter_device=parsed.segmenter_device,
            verbose=not parsed.quiet,
            max_frames=parsed.max_frames,
        )
    except PipelineError as exc:
        if not parsed.quiet:
            print(f"Pipeline failed: {exc}")
        return 1

    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
