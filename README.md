# GroundingDino

High-level orchestration and utilities for running GroundingDINO together with
Segment Anything (SAM) on image sequences.

## Repository Layout

- `pipeline.py` – sequence and single-frame processing entry points, including
  logging, prompt normalisation, and mask refinement.
- `models/grounded_sam.py` – dataclasses plus helpers for loading detectors,
  segmenters, and post-processing masks.
- `utils/annotations.py` – OpenCV drawing helpers for boxes, masks, contours,
  and optional frame indices.
- `utils/filesystem.py` – utilities for listing frame files and managing output
  directories.
- `main.py` – CLI wrapper around `pipeline.run_sequence`.
- `tests/test_integration.py` – stubbed integration test exercising the pipeline
  on bundled sample imagery.
- `requirements.txt` – minimal runtime dependencies for the CLI and helpers.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r GroundingDino/requirements.txt
```

The code relies on `torch`, `transformers`, `opencv-python`, and `Pillow`. Make
sure the selected versions of the detector/segmenter models fit your available
compute (e.g. GPU vs CPU).

## Command-Line Usage

The CLI ships as `GroundingDino.main`. You can invoke it with `python -m` or
expose it via your own wrapper script.

```bash
python -m GroundingDino.main \
  --input-dir images/input/car/color \
  --output-dir images/output/car \
  --prompt "a blue racing car" \
  --threshold 0.4 \
  --detector-model IDEA-Research/grounding-dino-base \
  --segmenter-model facebook/sam-vit-large \
  --show-frame-index \
  --max-frames 5
```

Key options:

- `--input-dir` / `--output-dir` – source frames and destination for annotated
  outputs.
- `--prompt` – one or more natural-language prompts (append `--prompt` for each
  token or quote the full phrase).
- `--threshold` – detection confidence cut-off (default 0.4).
- `--detector-model` / `--segmenter-model` – Hugging Face identifiers for the
  GroundingDINO and SAM checkpoints.
- `--detector-device` / `--segmenter-device` – override device placement
  (`cpu`, `cuda:0`, etc.).
- `--draw-masks`, `--draw-boxes`, `--draw-contours` – toggle rendered overlays
  (use the `--no-` variants to disable each).
- `--polygon-refinement` – enable/disable mask-to-polygon smoothing.
- `--show-frame-index` – render the numeric frame index on each output.
- `--max-frames` – stop after a given number of frames for smoke testing.
- `--quiet` – suppress info logs (errors are always reported).

The CLI uses the standard library`s `logging` module. Configure log formatting
and levels from your driver script before invoking `main()` if you prefer
structured output.

## Programmatic Usage

```python
from pathlib import Path
from GroundingDino.pipeline import run_sequence

run_sequence(
    input_dir=Path("images/input/car/color"),
    output_dir=Path("images/output/car"),
    prompts=["a blue racing car"],
    threshold=0.4,
    detector_model="IDEA-Research/grounding-dino-base",
    segmenter_model="facebook/sam-vit-large",
    draw_masks=True,
    draw_boxes=True,
)
```

For single-frame workflows, call `run_single_frame` to obtain the saved path,
original image, and detection metadata.

## Testing

The integration test uses a stub detector and sample imagery bundled under
`images/` to ensure the pipeline wiring remains intact.

```bash
PYTHONPATH=.. python -m unittest discover -s tests
```

Add more unit tests as you extend the library, and consider adding `pytest` to
`requirements-dev.txt` if you establish a fuller test suite.
