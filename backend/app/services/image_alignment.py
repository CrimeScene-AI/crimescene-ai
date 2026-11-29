"""Feature-based alignment of an after image into before-image coordinates.

The alignment is intended to reduce apparent changes caused by modest camera
motion. It is deliberately conservative: a transformation that fails quality
checks raises an error instead of being silently used for forensic review.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import cv2
import numpy as np


class AlignmentError(ValueError):
    """Raised when no reliable geometric alignment can be established."""


TransformModel = Literal["auto", "similarity", "affine", "homography"]
FeatureDetector = Literal["orb", "sift"]


@dataclass(frozen=True)
class AlignmentConfig:
    """Quality and feature-matching thresholds for image registration."""

    model: TransformModel = "auto"
    feature_detector: FeatureDetector = "orb"
    maximum_features: int = 2500
    grid_rows: int = 4
    grid_columns: int = 4
    maximum_features_per_cell: int = 180
    ratio_test: float = 0.72
    require_mutual_matches: bool = True
    ransac_reprojection_threshold: float = 3.0
    minimum_matches: int = 16
    minimum_inliers: int = 10
    minimum_inlier_ratio: float = 0.40
    maximum_reprojection_error: float = 3.0
    minimum_spatial_coverage: float = 0.04
    minimum_occupied_grid_cells: int = 5
    minimum_overlap_ratio: float = 0.55
    maximum_area_scale: float = 3.0
    maximum_regional_residual: float = 42.0
    minimum_consistent_residual_cells: float = 0.55

    def __post_init__(self) -> None:
        if self.model not in {"auto", "similarity", "affine", "homography"}:
            raise ValueError("model must be 'auto', 'similarity', 'affine', or 'homography'.")
        if self.feature_detector not in {"orb", "sift"}:
            raise ValueError("feature_detector must be 'orb' or 'sift'.")
        if self.maximum_features < 50:
            raise ValueError("maximum_features must be at least 50.")
        if self.grid_rows < 1 or self.grid_columns < 1 or self.maximum_features_per_cell < 1:
            raise ValueError("grid rows, columns, and per-cell feature limits must be positive.")
        if not 0 < self.ratio_test < 1:
            raise ValueError("ratio_test must be between 0 and 1.")
        if self.minimum_matches < 4 or self.minimum_inliers < 4:
            raise ValueError("minimum_matches and minimum_inliers must both be at least 4.")
        if not 0 < self.minimum_inlier_ratio <= 1:
            raise ValueError("minimum_inlier_ratio must be in (0, 1].")
        if self.ransac_reprojection_threshold <= 0 or self.maximum_reprojection_error <= 0:
            raise ValueError("reprojection thresholds must be positive.")
        if not 0 < self.minimum_spatial_coverage <= 1 or not 0 < self.minimum_overlap_ratio <= 1:
            raise ValueError("coverage and overlap ratios must be in (0, 1].")
        if not 1 <= self.minimum_occupied_grid_cells <= self.grid_rows * self.grid_columns:
            raise ValueError("minimum_occupied_grid_cells must fit inside the configured grid.")
        if self.maximum_area_scale <= 1:
            raise ValueError("maximum_area_scale must be greater than 1.")
        if self.maximum_regional_residual <= 0 or not 0 < self.minimum_consistent_residual_cells <= 1:
            raise ValueError("regional residual thresholds must be positive ratios/values.")


@dataclass(frozen=True)
class AlignmentMetrics:
    """Diagnostics used to decide whether an alignment is trustworthy."""

    model: str
    feature_detector: str
    keypoints_before: int
    keypoints_after: int
    good_match_count: int
    inlier_count: int
    inlier_ratio: float
    mean_reprojection_error: float
    before_spatial_coverage: float
    after_spatial_coverage: float
    before_occupied_grid_cells: int
    after_occupied_grid_cells: int
    valid_overlap_ratio: float
    consistent_residual_cell_ratio: float
    median_regional_residual: float

    def to_dict(self) -> dict[str, int | float | str]:
        return asdict(self)


@dataclass(frozen=True)
class AlignmentResult:
    """Derived alignment products. Coordinates are always those of ``before``."""

    aligned_after: np.ndarray
    valid_overlap_mask: np.ndarray
    transformation: np.ndarray
    metrics: AlignmentMetrics
    feature_matches: np.ndarray
    feature_distribution: np.ndarray
    overlay: np.ndarray


@dataclass(frozen=True)
class _Candidate:
    model: str
    matrix: np.ndarray
    inlier_mask: np.ndarray
    mean_error: float


def _coverage(points: np.ndarray, image_shape: tuple[int, int]) -> float:
    """Return convex-hull coverage; collinear matches correctly score as zero."""

    if len(points) < 3:
        return 0.0
    image_area = float(image_shape[0] * image_shape[1])
    hull_area = float(cv2.contourArea(cv2.convexHull(points.reshape(-1, 1, 2).astype(np.float32))))
    return hull_area / image_area if image_area else 0.0


def _occupied_cells(points: np.ndarray, image_shape: tuple[int, int], config: AlignmentConfig) -> int:
    """Count grid cells containing inliers, rather than just their hull area."""

    if len(points) == 0:
        return 0
    height, width = image_shape
    columns = np.minimum((points[:, 0] * config.grid_columns / width).astype(int), config.grid_columns - 1)
    rows = np.minimum((points[:, 1] * config.grid_rows / height).astype(int), config.grid_rows - 1)
    return len(set(zip(rows.tolist(), columns.tolist())))


def _create_detector(config: AlignmentConfig) -> tuple[cv2.Feature2D, int]:
    if config.feature_detector == "sift":
        if not hasattr(cv2, "SIFT_create"):
            raise AlignmentError("SIFT is not available in this OpenCV installation.")
        return cv2.SIFT_create(nfeatures=config.maximum_features), cv2.NORM_L2
    return cv2.ORB_create(nfeatures=config.maximum_features), cv2.NORM_HAMMING


def _grid_features(image: np.ndarray, detector: cv2.Feature2D, config: AlignmentConfig) -> tuple[list[cv2.KeyPoint], np.ndarray | None]:
    """Detect features independently per grid cell to prevent local domination."""

    height, width = image.shape
    keypoints: list[cv2.KeyPoint] = []
    descriptors: list[np.ndarray] = []
    for row in range(config.grid_rows):
        for column in range(config.grid_columns):
            mask = np.zeros(image.shape, dtype=np.uint8)
            y0, y1 = row * height // config.grid_rows, (row + 1) * height // config.grid_rows
            x0, x1 = column * width // config.grid_columns, (column + 1) * width // config.grid_columns
            mask[y0:y1, x0:x1] = 255
            cell_keypoints, cell_descriptors = detector.detectAndCompute(image, mask)
            if not cell_keypoints or cell_descriptors is None:
                continue
            selected = sorted(
                range(len(cell_keypoints)), key=lambda index: cell_keypoints[index].response, reverse=True
            )[: config.maximum_features_per_cell]
            keypoints.extend(cell_keypoints[index] for index in selected)
            descriptors.append(cell_descriptors[np.asarray(selected)])
    return keypoints, np.vstack(descriptors) if descriptors else None


def _feature_distribution_image(
    before: np.ndarray,
    after: np.ndarray,
    before_points: np.ndarray,
    after_points: np.ndarray,
    before_inliers: np.ndarray,
    after_inliers: np.ndarray,
    config: AlignmentConfig,
) -> np.ndarray:
    """Draw ratio-filtered matches in yellow and RANSAC inliers in red on a grid."""

    def draw(image: np.ndarray, all_points: np.ndarray, inliers: np.ndarray, title: str) -> np.ndarray:
        panel = image.copy()
        height, width = panel.shape[:2]
        for row in range(1, config.grid_rows):
            cv2.line(panel, (0, row * height // config.grid_rows), (width, row * height // config.grid_rows), (0, 180, 255), 1)
        for column in range(1, config.grid_columns):
            cv2.line(panel, (column * width // config.grid_columns, 0), (column * width // config.grid_columns, height), (0, 180, 255), 1)
        for x, y in all_points.astype(int):
            cv2.circle(panel, (int(x), int(y)), 2, (0, 255, 255), -1)
        for x, y in inliers.astype(int):
            cv2.circle(panel, (int(x), int(y)), 4, (0, 0, 255), 1)
        cv2.putText(panel, title, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
        return panel

    return np.hstack((draw(after, after_points, after_inliers, "After: matches / inliers"), draw(before, before_points, before_inliers, "Before: matches / inliers")))


def _regional_residual(
    before: np.ndarray,
    aligned_after: np.ndarray,
    valid_mask: np.ndarray,
    config: AlignmentConfig,
) -> tuple[float, float]:
    """Assess residuals across grid regions, excluding invalid warp borders."""

    before_gray = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY)
    after_gray = cv2.cvtColor(aligned_after, cv2.COLOR_BGR2GRAY)
    difference = cv2.absdiff(cv2.GaussianBlur(before_gray, (5, 5), 0), cv2.GaussianBlur(after_gray, (5, 5), 0))
    values: list[float] = []
    height, width = valid_mask.shape
    for row in range(config.grid_rows):
        for column in range(config.grid_columns):
            y0, y1 = row * height // config.grid_rows, (row + 1) * height // config.grid_rows
            x0, x1 = column * width // config.grid_columns, (column + 1) * width // config.grid_columns
            valid = valid_mask[y0:y1, x0:x1] > 0
            if np.count_nonzero(valid) >= valid.size * 0.50:
                values.append(float(np.median(difference[y0:y1, x0:x1][valid])))
    if not values:
        return 0.0, float("inf")
    return float(np.mean(np.asarray(values) <= config.maximum_regional_residual)), float(np.median(values))


def _project(points: np.ndarray, matrix: np.ndarray, model: str) -> np.ndarray:
    if model == "homography":
        return cv2.perspectiveTransform(points.reshape(-1, 1, 2), matrix).reshape(-1, 2)
    return cv2.transform(points.reshape(-1, 1, 2), matrix).reshape(-1, 2)


def _estimate_candidate(
    model: Literal["similarity", "affine", "homography"], source: np.ndarray, destination: np.ndarray, config: AlignmentConfig
) -> _Candidate | None:
    if model == "homography":
        matrix, mask = cv2.findHomography(source, destination, cv2.RANSAC, config.ransac_reprojection_threshold)
    elif model == "affine":
        matrix, mask = cv2.estimateAffine2D(
            source,
            destination,
            method=cv2.RANSAC,
            ransacReprojThreshold=config.ransac_reprojection_threshold,
        )
    else:
        matrix, mask = cv2.estimateAffinePartial2D(
            source,
            destination,
            method=cv2.RANSAC,
            ransacReprojThreshold=config.ransac_reprojection_threshold,
        )
    if matrix is None or mask is None or not np.isfinite(matrix).all():
        return None
    inliers = mask.ravel().astype(bool)
    if not np.any(inliers):
        return None
    projected = _project(source[inliers], matrix, model)
    error = float(np.mean(np.linalg.norm(projected - destination[inliers], axis=1)))
    return _Candidate(model, matrix, inliers, error)


def _is_realistic_transform(matrix: np.ndarray, model: str, width: int, height: int, config: AlignmentConfig) -> bool:
    """Reject flips, extreme expansion, and transformations with invalid corners."""

    corners = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
    mapped = _project(corners, matrix, model)
    if not np.isfinite(mapped).all() or not cv2.isContourConvex(mapped.reshape(-1, 1, 2).astype(np.float32)):
        return False
    original_area = float(width * height)
    mapped_area = abs(float(cv2.contourArea(mapped.reshape(-1, 1, 2).astype(np.float32))))
    scale = mapped_area / original_area if original_area else 0.0
    if not 1 / config.maximum_area_scale <= scale <= config.maximum_area_scale:
        return False
    if model == "affine" and float(np.linalg.det(matrix[:, :2])) <= 0:
        return False
    return True


def _choose_candidate(candidates: list[_Candidate], config: AlignmentConfig) -> _Candidate:
    if not candidates:
        raise AlignmentError("RANSAC could not estimate a valid similarity, affine, or homography transformation.")
    if config.model != "auto":
        candidate = next((item for item in candidates if item.model == config.model), None)
        if candidate is None:
            raise AlignmentError(f"RANSAC could not estimate the requested {config.model} transformation.")
        return candidate

    # A simpler transform is preferred when it retains most inliers without a
    # material residual penalty. This avoids fitting local feature clusters.
    best_inliers = max(int(item.inlier_mask.sum()) for item in candidates)
    best_error = min(item.mean_error for item in candidates)
    for model in ("similarity", "affine", "homography"):
        candidate = next((item for item in candidates if item.model == model), None)
        if candidate is not None and int(candidate.inlier_mask.sum()) >= best_inliers * 0.88 and candidate.mean_error <= best_error * 1.25:
            return candidate
    return max(candidates, key=lambda item: (int(item.inlier_mask.sum()), -item.mean_error))


def align_images(before: np.ndarray, after: np.ndarray, config: AlignmentConfig | None = None) -> AlignmentResult:
    """Align ``after`` to ``before`` and validate the resulting transformation.

    The returned valid mask marks only pixels sampled from the source after
    image. Everything outside it is intentionally excluded from later SSIM and
    contour analysis.
    """

    settings = config or AlignmentConfig()
    if before.ndim != 3 or after.ndim != 3 or before.size == 0 or after.size == 0:
        raise AlignmentError("Alignment requires two non-empty colour images.")
    before_gray = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY)
    after_gray = cv2.cvtColor(after, cv2.COLOR_BGR2GRAY)
    detector, norm = _create_detector(settings)
    before_keypoints, before_descriptors = _grid_features(before_gray, detector, settings)
    after_keypoints, after_descriptors = _grid_features(after_gray, detector, settings)
    if before_descriptors is None or after_descriptors is None:
        raise AlignmentError("Insufficient feature matches: one or both images contain no usable descriptors.")

    matcher = cv2.BFMatcher(norm)
    pairs = matcher.knnMatch(after_descriptors, before_descriptors, k=2)
    good_matches = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < settings.ratio_test * pair[1].distance]
    if settings.require_mutual_matches:
        reverse_pairs = matcher.knnMatch(before_descriptors, after_descriptors, k=2)
        reverse = {
            pair[0].queryIdx: pair[0].trainIdx
            for pair in reverse_pairs
            if len(pair) == 2 and pair[0].distance < settings.ratio_test * pair[1].distance
        }
        good_matches = [match for match in good_matches if reverse.get(match.trainIdx) == match.queryIdx]
    if len(good_matches) < settings.minimum_matches:
        raise AlignmentError(
            f"Insufficient feature matches after ratio filtering: {len(good_matches)} found, "
            f"{settings.minimum_matches} required."
        )

    source_points = np.float32([after_keypoints[match.queryIdx].pt for match in good_matches])
    destination_points = np.float32([before_keypoints[match.trainIdx].pt for match in good_matches])
    models: list[Literal["similarity", "affine", "homography"]] = ["similarity", "affine", "homography"] if settings.model == "auto" else [settings.model]
    candidates = [
        candidate
        for model in models
        if (candidate := _estimate_candidate(model, source_points, destination_points, settings)) is not None
    ]
    candidate = _choose_candidate(candidates, settings)
    inlier_count = int(candidate.inlier_mask.sum())
    inlier_ratio = inlier_count / len(good_matches)
    source_inliers = source_points[candidate.inlier_mask]
    destination_inliers = destination_points[candidate.inlier_mask]
    after_coverage = _coverage(source_inliers, after_gray.shape)
    before_coverage = _coverage(destination_inliers, before_gray.shape)
    after_cells = _occupied_cells(source_inliers, after_gray.shape, settings)
    before_cells = _occupied_cells(destination_inliers, before_gray.shape, settings)
    if inlier_count < settings.minimum_inliers or inlier_ratio < settings.minimum_inlier_ratio:
        raise AlignmentError("Alignment rejected: insufficient RANSAC inliers for a reliable transformation.")
    if candidate.mean_error > settings.maximum_reprojection_error:
        raise AlignmentError("Alignment rejected: mean reprojection error exceeds the configured limit.")
    if min(before_coverage, after_coverage) < settings.minimum_spatial_coverage:
        raise AlignmentError("Alignment rejected: inlier features do not cover enough of the scene.")
    if min(before_cells, after_cells) < settings.minimum_occupied_grid_cells:
        raise AlignmentError("Alignment rejected: inlier matches occupy too few grid cells across the scene.")
    if not _is_realistic_transform(candidate.matrix, candidate.model, after.shape[1], after.shape[0], settings):
        raise AlignmentError("Alignment rejected: transformation is degenerate or geometrically unrealistic.")

    target_size = (before.shape[1], before.shape[0])
    if candidate.model == "homography":
        aligned_after = cv2.warpPerspective(after, candidate.matrix, target_size, flags=cv2.INTER_LINEAR)
        valid_mask = cv2.warpPerspective(np.full(after_gray.shape, 255, np.uint8), candidate.matrix, target_size, flags=cv2.INTER_NEAREST)
    else:
        aligned_after = cv2.warpAffine(after, candidate.matrix, target_size, flags=cv2.INTER_LINEAR)
        valid_mask = cv2.warpAffine(np.full(after_gray.shape, 255, np.uint8), candidate.matrix, target_size, flags=cv2.INTER_NEAREST)
    valid_overlap_ratio = float(np.count_nonzero(valid_mask)) / valid_mask.size
    if valid_overlap_ratio < settings.minimum_overlap_ratio:
        raise AlignmentError("Alignment rejected: valid image overlap is below the configured minimum.")

    residual_ratio, median_residual = _regional_residual(before, aligned_after, valid_mask, settings)
    if residual_ratio < settings.minimum_consistent_residual_cells:
        raise AlignmentError("Alignment rejected: regional image residuals are inconsistent with a reliable global alignment.")

    inlier_matches = [match for match, is_inlier in zip(good_matches, candidate.inlier_mask) if is_inlier]
    feature_matches = cv2.drawMatches(
        after, after_keypoints, before, before_keypoints, inlier_matches, None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    overlay = cv2.addWeighted(before, 0.5, aligned_after, 0.5, 0)
    overlay[valid_mask == 0] = before[valid_mask == 0]
    feature_distribution = _feature_distribution_image(
        before,
        after,
        destination_points,
        source_points,
        destination_inliers,
        source_inliers,
        settings,
    )
    metrics = AlignmentMetrics(
        model=candidate.model,
        feature_detector=settings.feature_detector,
        keypoints_before=len(before_keypoints),
        keypoints_after=len(after_keypoints),
        good_match_count=len(good_matches),
        inlier_count=inlier_count,
        inlier_ratio=float(inlier_ratio),
        mean_reprojection_error=candidate.mean_error,
        before_spatial_coverage=float(before_coverage),
        after_spatial_coverage=float(after_coverage),
        before_occupied_grid_cells=before_cells,
        after_occupied_grid_cells=after_cells,
        valid_overlap_ratio=valid_overlap_ratio,
        consistent_residual_cell_ratio=residual_ratio,
        median_regional_residual=median_residual,
    )
    return AlignmentResult(aligned_after, valid_mask, candidate.matrix, metrics, feature_matches, feature_distribution, overlay)
