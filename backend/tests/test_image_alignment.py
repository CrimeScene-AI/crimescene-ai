"""Reproducible tests for Phase 2 feature-based image alignment."""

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

from app.services.change_detection import DetectionConfig, detect_changes  # noqa: E402
from app.services.image_alignment import AlignmentConfig, AlignmentError, align_images  # noqa: E402


def make_scene() -> np.ndarray:
    """Build a deterministic, feature-rich synthetic scene (not a real scene)."""

    rng = np.random.default_rng(72)
    image = np.full((420, 620, 3), 220, dtype=np.uint8)
    for _ in range(90):
        x, y = int(rng.integers(15, 605)), int(rng.integers(15, 405))
        radius = int(rng.integers(3, 10))
        colour = tuple(int(value) for value in rng.integers(20, 190, size=3))
        cv2.circle(image, (x, y), radius, colour, -1)
    for index in range(7):
        x, y = 40 + index * 78, 80 + (index % 3) * 90
        cv2.rectangle(image, (x, y), (x + 38, y + 28), (30 + index * 20, 70, 180 - index * 15), 2)
    cv2.putText(image, "FORENSIC TEST 42", (185, 385), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (30, 30, 30), 2)
    return image


class ImageAlignmentTests(unittest.TestCase):
    config = AlignmentConfig(minimum_matches=12, minimum_inliers=8, minimum_spatial_coverage=0.008)
    detection_config = DetectionConfig(difference_threshold=22, minimum_region_area=90)

    def setUp(self) -> None:
        self.temp_directory = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp_directory.name)
        self.before = make_scene()

    def tearDown(self) -> None:
        self.temp_directory.cleanup()

    def warp_affine(self, matrix: np.ndarray) -> np.ndarray:
        return cv2.warpAffine(self.before, matrix, (self.before.shape[1], self.before.shape[0]))

    def write_pair(self, after: np.ndarray) -> tuple[Path, Path]:
        before_path, after_path = self.directory / "before.png", self.directory / "after.png"
        self.assertTrue(cv2.imwrite(str(before_path), self.before))
        self.assertTrue(cv2.imwrite(str(after_path), after))
        return before_path, after_path

    def test_identical_images_align(self) -> None:
        result = align_images(self.before, self.before.copy(), self.config)
        self.assertGreaterEqual(result.metrics.inlier_count, self.config.minimum_inliers)
        self.assertGreater(result.metrics.valid_overlap_ratio, 0.99)
        self.assertLess(result.metrics.mean_reprojection_error, 0.1)

    def test_translation_is_aligned(self) -> None:
        after = self.warp_affine(np.float32([[1, 0, 18], [0, 1, -13]]))
        result = align_images(self.before, after, self.config)
        valid = result.valid_overlap_mask > 0
        difference = cv2.absdiff(self.before, result.aligned_after)
        self.assertLess(float(difference[valid].mean()), 3.0)
        self.assertGreater(result.metrics.valid_overlap_ratio, 0.85)

    def test_rotation_is_aligned(self) -> None:
        matrix = cv2.getRotationMatrix2D((310, 210), 5, 1.0)
        result = align_images(self.before, self.warp_affine(matrix), self.config)
        self.assertGreaterEqual(result.metrics.inlier_count, self.config.minimum_inliers)
        self.assertLess(result.metrics.mean_reprojection_error, 2.0)

    def test_perspective_distortion_is_aligned(self) -> None:
        source = np.float32([[0, 0], [619, 0], [619, 419], [0, 419]])
        destination = np.float32([[15, 12], [600, 4], [610, 407], [8, 417]])
        after = cv2.warpPerspective(self.before, cv2.getPerspectiveTransform(source, destination), (620, 420))
        result = align_images(self.before, after, self.config)
        self.assertGreaterEqual(result.metrics.inlier_count, self.config.minimum_inliers)
        self.assertGreater(result.metrics.valid_overlap_ratio, 0.8)

    def test_insufficient_feature_matches_raise_clear_error(self) -> None:
        flat = np.full((420, 620, 3), 128, dtype=np.uint8)
        with self.assertRaisesRegex(AlignmentError, "Insufficient feature matches"):
            align_images(flat, flat, self.config)

    def test_unrelated_images_are_rejected(self) -> None:
        unrelated = np.random.default_rng(911).integers(0, 255, self.before.shape, dtype=np.uint8)
        with self.assertRaises(AlignmentError):
            align_images(self.before, unrelated, self.config)

    def test_low_valid_overlap_is_rejected(self) -> None:
        after = self.warp_affine(np.float32([[1, 0, 150], [0, 1, 0]]))
        strict_config = AlignmentConfig(
            minimum_matches=12,
            minimum_inliers=8,
            minimum_spatial_coverage=0.008,
            minimum_overlap_ratio=0.90,
        )
        with self.assertRaisesRegex(AlignmentError, "overlap"):
            align_images(self.before, after, strict_config)

    def test_invalid_warped_borders_are_excluded_from_mask(self) -> None:
        after = self.warp_affine(np.float32([[1, 0, 24], [0, 1, 0]]))
        before_path, after_path = self.write_pair(after)
        output_directory = self.directory / "alignment_outputs"
        result = detect_changes(before_path, after_path, output_directory, self.detection_config, self.config)
        mask = cv2.imread(str(output_directory / "difference_mask.png"), cv2.IMREAD_GRAYSCALE)
        overlap = cv2.imread(str(output_directory / "valid_overlap_mask.png"), cv2.IMREAD_GRAYSCALE)
        self.assertIsNotNone(mask)
        self.assertIsNotNone(overlap)
        self.assertEqual(int(mask[overlap == 0].max(initial=0)), 0)
        self.assertEqual(len(result.output_paths), 11)
        self.assertTrue(Path(result.output_paths["feature_distribution"]).is_file())
        self.assertTrue(Path(result.output_paths["heatmap_overlay"]).is_file())

    def test_unchanged_scene_with_camera_movement_has_fewer_aligned_changes(self) -> None:
        after = self.warp_affine(np.float32([[1, 0, 16], [0, 1, -11]]))
        before_path, after_path = self.write_pair(after)
        unaligned = detect_changes(before_path, after_path, config=self.detection_config)
        aligned = detect_changes(before_path, after_path, config=self.detection_config, alignment_config=self.config)
        self.assertGreater(unaligned.changed_region_count, aligned.changed_region_count)
        self.assertLess(aligned.changed_region_count, 2)

    def test_real_change_remains_visible_after_camera_movement(self) -> None:
        after = self.warp_affine(np.float32([[1, 0, 16], [0, 1, -11]]))
        cv2.rectangle(after, (365, 170), (415, 220), (0, 0, 0), -1)
        before_path, after_path = self.write_pair(after)
        result = detect_changes(before_path, after_path, config=self.detection_config, alignment_config=self.config)
        self.assertGreaterEqual(result.changed_region_count, 1)
        self.assertTrue(any(region.width >= 35 and region.height >= 35 for region in result.regions))

    def test_original_inputs_are_preserved_by_aligned_analysis(self) -> None:
        after = self.warp_affine(np.float32([[1, 0, 12], [0, 1, -8]]))
        before_path, after_path = self.write_pair(after)
        before_bytes, after_bytes = before_path.read_bytes(), after_path.read_bytes()
        detect_changes(before_path, after_path, self.directory / "outputs", self.detection_config, self.config)
        self.assertEqual(before_path.read_bytes(), before_bytes)
        self.assertEqual(after_path.read_bytes(), after_bytes)

    def test_backward_compatibility_without_alignment(self) -> None:
        before_path, after_path = self.write_pair(self.before.copy())
        result = detect_changes(before_path, after_path, self.directory / "phase_one_outputs", self.detection_config)
        self.assertEqual(result.changed_region_count, 0)
        self.assertIsNone(result.alignment_metrics)
        self.assertEqual(len(result.output_paths), 5)

    def test_spatially_concentrated_features_are_rejected(self) -> None:
        concentrated = np.full(self.before.shape, 220, dtype=np.uint8)
        concentrated[:130, :160] = self.before[:130, :160]
        after = cv2.warpAffine(concentrated, np.float32([[1, 0, 5], [0, 1, 3]]), (620, 420))
        with self.assertRaisesRegex(AlignmentError, "cover enough|grid cells"):
            align_images(concentrated, after, self.config)

    def test_unreliable_homography_is_rejected(self) -> None:
        source = np.float32([[0, 0], [619, 0], [619, 419], [0, 419]])
        # A severe, non-plausible projective compression must not be accepted.
        destination = np.float32([[280, 0], [340, 8], [615, 419], [5, 415]])
        after = cv2.warpPerspective(self.before, cv2.getPerspectiveTransform(source, destination), (620, 420))
        with self.assertRaises(AlignmentError):
            align_images(self.before, after, AlignmentConfig(model="homography", minimum_matches=12, minimum_inliers=8, minimum_spatial_coverage=0.008))

    def test_repetitive_surface_is_not_silently_trusted(self) -> None:
        tile = np.indices((420, 620)).sum(axis=0) % 24 < 12
        repeated = np.where(tile[..., None], 80, 180).astype(np.uint8)
        repeated = np.repeat(repeated, 3, axis=2)
        after = cv2.warpAffine(repeated, np.float32([[1, 0, 9], [0, 1, 0]]), (620, 420))
        with self.assertRaises(AlignmentError):
            align_images(repeated, after, self.config)

    def test_conservative_illumination_normalisation_improves_ssim(self) -> None:
        after = np.clip(self.before.astype(np.float32) * 1.10 + 8, 0, 255).astype(np.uint8)
        before_path, after_path = self.write_pair(after)
        plain = detect_changes(before_path, after_path, config=DetectionConfig(difference_threshold=22, minimum_region_area=90))
        normalised = detect_changes(
            before_path,
            after_path,
            config=DetectionConfig(difference_threshold=22, minimum_region_area=90, normalize_illumination=True),
        )
        self.assertGreater(normalised.ssim_score, plain.ssim_score)

    def test_genuine_object_removal_survives_optimisation(self) -> None:
        before = self.before.copy()
        cv2.circle(before, (300, 200), 25, (10, 10, 10), -1)
        before_path, after_path = self.directory / "removed_before.png", self.directory / "removed_after.png"
        cv2.imwrite(str(before_path), before)
        cv2.imwrite(str(after_path), self.before)
        result = detect_changes(
            before_path,
            after_path,
            config=DetectionConfig(gaussian_blur_kernel=3, multiscale_ssim=True, difference_threshold=20, minimum_region_area=100),
        )
        self.assertTrue(any(region.width >= 35 and region.height >= 35 for region in result.regions))

    def test_small_genuine_change_survives_noise_reduction(self) -> None:
        after = self.before.copy()
        cv2.circle(after, (315, 205), 10, (0, 0, 0), -1)
        before_path, after_path = self.write_pair(after)
        result = detect_changes(
            before_path,
            after_path,
            config=DetectionConfig(gaussian_blur_kernel=3, difference_threshold=18, minimum_region_area=35),
        )
        self.assertTrue(any(region.width >= 12 and region.height >= 12 for region in result.regions))


if __name__ == "__main__":
    unittest.main(verbosity=2)
