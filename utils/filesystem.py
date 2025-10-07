"""Filesystem helpers for enumerating frames and managing output structure."""

from pathlib import Path
from typing import List, Sequence

SUPPORTED_SUFFIXES: Sequence[str] = (".jpg", ".jpeg", ".png", ".bmp")


def list_image_files(input_dir: Path) -> List[Path]:
    """Return a sorted list of image files within ``input_dir``."""
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    files = [
        path
        for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
    ]
    return sorted(files)


def ensure_directory(path: Path) -> None:
    """Create ``path`` (and ancestors) if missing."""
    path.mkdir(parents=True, exist_ok=True)


def frame_filename(frame_index: int) -> str:
    """Provide a consistent file naming scheme for annotated frames."""
    return f"frame_{frame_index:04d}.png"
