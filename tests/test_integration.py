import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from GroundingDino.pipeline import run_sequence


class _StubDetector:
    def __call__(self, image, candidate_labels=None, threshold=None, **_):
        width, height = image.size
        label = candidate_labels[0] if candidate_labels else "object"
        return [
            {
                "label": label,
                "score": 0.99,
                "box": {
                    "xmin": 10,
                    "ymin": 10,
                    "xmax": width - 110,
                    "ymax": height - 110,
                },
            }
        ]


class GroundedSamIntegrationTest(unittest.TestCase):
    def test_run_sequence_with_stub_detector(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        input_dir = repo_root / "images" / "input" / "car" / "color"
        self.assertTrue(
            input_dir.exists(),
            "Expected input directory from the original notebook",
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            output_dir = Path(tmp_dir) / "a_blue_racing_car"

            outputs = run_sequence(
                input_dir=input_dir,
                output_dir=output_dir,
                prompts=["a blue racing car"],
                threshold=0.4,
                detector_model="stub",
                segmenter_model="stub",
                draw_masks=False,
                draw_boxes=True,
                show_frame_index=True,
                polygon_refinement=False,
                detector=_StubDetector(),
                segmenter_bundle=None,
                verbose=False,
                max_frames=1,
            )

            self.assertEqual(len(outputs), 1)
            annotated = Image.open(outputs[0])
            annotated_array = np.array(annotated)

            expected_box_colour = np.array([0, 191, 255])
            self.assertTrue(
                np.array_equal(annotated_array[50, 10], expected_box_colour),
                "Bounding box colour mismatch",
            )

            bottom_right_patch = annotated_array[-80:, -80:]
            yellow_mask = (
                (bottom_right_patch[:, :, 0] > 150)
                & (bottom_right_patch[:, :, 1] > 150)
                & (bottom_right_patch[:, :, 2] < 100)
            )
            self.assertTrue(
                yellow_mask.any(),
                "Expected yellow text box in the lower-right corner",
            )


if __name__ == "__main__":
    unittest.main()
