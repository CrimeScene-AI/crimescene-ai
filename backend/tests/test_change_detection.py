"""Unit tests for the Phase 1 SSIM change-detection service."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.change_detection import (  # noqa: E402
    DetectionConfig,
    ImageValidationError,
    detect_changes,
)


class ChangeDetectionTests(unittest.TestCase):
    """Use simple, deterministic synthetic scenes with known changes."""

    config = DetectionConfig(difference_threshold=20, minimum_region_area=80)

    def setUp(self) -> None:
        self.temp_directory = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp_directory.name)
        self.base = np.full((300, 400, 3), 235, dtype=np.uint8)
        cv2.rectangle(self.base, (10, 10), (390, 290), (180, 180, 180), 2)

    def tearDown(self) -> None:
        self.temp_directory.cleanup()

    def write_pair(self, before: np.ndarray, after: np.ndarray) -> tuple[Path, Path]:
        before_path = self.directory / "before.png"
        after_path = self.directory / "after.png"
        self.assertTrue(cv2.imwrite(str(before_path), before))
        self.assertTrue(cv2.imwrite(str(after_path), after))
        return before_path, after_path

    def analyse(self, before: np.ndarray, after: np.ndarray):
        before_path, after_path = self.write_pair(before, after)
        return detect_changes(before_path, after_path, config=self.config)

    def test_identical_images_have_no_regions(self) -> None:
        result = self.analyse(self.base, self.base.copy())
        self.assertAlmostEqual(result.ssim_score, 1.0, places=6)
        self.assertEqual(result.changed_region_count, 0)

    def test_added_visual_element_is_detected(self) -> None:
        after = self.base.copy()
        cv2.rectangle(after, (70, 80), (150, 150), (20, 30, 220), -1)
        result = self.analyse(self.base, after)
        self.assertGreaterEqual(result.changed_region_count, 1)
        self.assertTrue(any(region.x <= 70 <= region.x + region.width for region in result.regions))

    def test_removed_visual_element_is_detected(self) -> None:
        before = self.base.copy()
        cv2.circle(before, (120, 130), 38, (20, 190, 20), -1)
        result = self.analyse(before, self.base.copy())
        self.assertGreaterEqual(result.changed_region_count, 1)

    def test_relocated_visual_element_has_source_and_destination_changes(self) -> None:
        before = self.base.copy()
        after = self.base.copy()
        cv2.rectangle(before, (60, 90), (110, 140), (220, 30, 30), -1)
        cv2.rectangle(after, (260, 90), (310, 140), (220, 30, 30), -1)
        result = self.analyse(before, after)
        self.assertGreaterEqual(result.changed_region_count, 2)

    def test_multiple_changed_regions_are_detected(self) -> None:
        after = self.base.copy()
        cv2.rectangle(after, (45, 50), (90, 95), (0, 0, 0), -1)
        cv2.rectangle(after, (290, 200), (350, 260), (0, 0, 0), -1)
        result = self.analyse(self.base, after)
        self.assertGreaterEqual(result.changed_region_count, 2)

    def test_invalid_image_path_raises_clear_error(self) -> None:
        with self.assertRaises(ImageValidationError):
            detect_changes(self.directory / "missing.png", self.directory / "also_missing.png")

    def test_invalid_image_file_raises_clear_error(self) -> None:
        invalid = self.directory / "invalid.png"
        invalid.write_text("this is not image data", encoding="utf-8")
        valid = self.directory / "valid.png"
        cv2.imwrite(str(valid), self.base)
        with self.assertRaises(ImageValidationError):
            detect_changes(invalid, valid)

    def test_different_dimensions_are_rejected_without_resizing(self) -> None:
        after = np.full((280, 400, 3), 235, dtype=np.uint8)
        before_path, after_path = self.write_pair(self.base, after)
        with self.assertRaises(ImageValidationError) as context:
            detect_changes(before_path, after_path)
        self.assertIn("different dimensions", str(context.exception))

    def test_outputs_are_generated_without_modifying_inputs(self) -> None:
        after = self.base.copy()
        cv2.rectangle(after, (70, 80), (150, 150), (20, 30, 220), -1)
        before_path, after_path = self.write_pair(self.base, after)
        before_bytes = before_path.read_bytes()
        after_bytes = after_path.read_bytes()
        result = detect_changes(before_path, after_path, self.directory / "outputs", self.config)
        self.assertEqual(before_path.read_bytes(), before_bytes)
        self.assertEqual(after_path.read_bytes(), after_bytes)
        self.assertEqual(len(result.output_paths), 5)
        self.assertTrue(all(Path(path).is_file() for path in result.output_paths.values()))

    def test_output_directory_cannot_be_an_original_image_directory(self) -> None:
        before_path, after_path = self.write_pair(self.base, self.base.copy())
        with self.assertRaises(ImageValidationError) as context:
            detect_changes(before_path, after_path, self.directory)
        self.assertIn("separate", str(context.exception))


if __name__ == "__main__":
    unittest.main(verbosity=2)
