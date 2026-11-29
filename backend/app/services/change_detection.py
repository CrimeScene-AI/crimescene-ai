"""SSIM-based, evidence-safe visual change detection.

This module compares two photographs from an already aligned camera position.
It identifies *potential visual changes*; it does not recognise objects or
establish that evidence was altered.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from .image_alignment import AlignmentConfig, AlignmentError, AlignmentResult, align_images


SUPPORTED_IMAGE_EXTENSIONS = frozenset({".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"})


class ImageValidationError(ValueError):
    """Raised when an input image cannot safely be used for comparison."""


@dataclass(frozen=True)
class DetectionConfig:
    """Tunable parameters for the non-semantic change detector.

    ``difference_threshold`` uses the 0--255 SSIM difference image.  Raise it
    to ignore smaller visual differences; lower it to make detection stricter.
    ``minimum_region_area`` is measured in pixels after morphology.
    """

    difference_threshold: int = 25
    minimum_region_area: float = 100.0
    morphology_kernel_size: int = 5
    morphology_iterations: int = 1
    gaussian_blur_kernel: int = 0
    normalize_illumination: bool = False
    multiscale_ssim: bool = False
    threshold_method: Literal["fixed", "otsu"] = "fixed"
    inconclusive_region_ratio: float = 0.50

    def __post_init__(self) -> None:
        if not 0 <= self.difference_threshold <= 255:
            raise ValueError("difference_threshold must be between 0 and 255.")
        if self.minimum_region_area < 0:
            raise ValueError("minimum_region_area must be non-negative.")
        if self.morphology_kernel_size < 1 or self.morphology_kernel_size % 2 == 0:
            raise ValueError("morphology_kernel_size must be a positive odd number.")
        if self.morphology_iterations < 1:
            raise ValueError("morphology_iterations must be at least 1.")
        if self.gaussian_blur_kernel < 0 or self.gaussian_blur_kernel % 2 == 0 and self.gaussian_blur_kernel != 0:
            raise ValueError("gaussian_blur_kernel must be zero or a positive odd number.")
        if self.threshold_method not in {"fixed", "otsu"}:
            raise ValueError("threshold_method must be 'fixed' or 'otsu'.")
        if not 0 < self.inconclusive_region_ratio <= 1:
            raise ValueError("inconclusive_region_ratio must be in (0, 1].")


@dataclass(frozen=True)
class ChangeRegion:
    """A bounding box enclosing one potential visual change."""

    x: int
    y: int
    width: int
    height: int
    area: float

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)


@dataclass(frozen=True)
class ChangeDetectionResult:
    """Structured, serialisable result of an image comparison."""

    ssim_score: float
    changed_region_count: int
    regions: tuple[ChangeRegion, ...]
    output_paths: dict[str, str]
    alignment_metrics: dict[str, int | float | str] | None = None
    analysis_status: Literal["complete", "inconclusive"] = "complete"
    finding_note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "ssim_score": self.ssim_score,
            "changed_region_count": self.changed_region_count,
            "bounding_boxes": [region.to_dict() for region in self.regions],
            "output_paths": self.output_paths,
        }
        if self.alignment_metrics is not None:
            result["alignment_metrics"] = self.alignment_metrics
        if self.analysis_status == "inconclusive":
            result["analysis_status"] = self.analysis_status
            result["finding_note"] = self.finding_note
        return result


def _load_image(image_path: str | Path) -> np.ndarray:
    """Load a supported image without changing the source file."""

    path = Path(image_path)
    if not path.is_file():
        raise ImageValidationError(f"Image path does not exist or is not a file: {path}")
    if path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_IMAGE_EXTENSIONS))
        raise ImageValidationError(f"Unsupported image format '{path.suffix}'. Supported formats: {allowed}")

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise ImageValidationError(f"Could not decode image file: {path}")
    return image


def _validate_matching_dimensions(before: np.ndarray, after: np.ndarray) -> None:
    if before.shape[:2] != after.shape[:2]:
        raise ImageValidationError(
            "Images have different dimensions: "
            f"before={before.shape[1]}x{before.shape[0]}, after={after.shape[1]}x{after.shape[0]}. "
            "Images are not resized automatically because that could compromise analysis."
        )


def _write_image(path: Path, image: np.ndarray) -> str:
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write generated output: {path}")
    return str(path.resolve())


def _validate_output_destination(
    output_dir: str | Path,
    before_path: str | Path,
    after_path: str | Path,
) -> Path:
    """Keep derived analysis files separate from the two input directories."""

    destination = Path(output_dir).resolve()
    source_directories = {Path(before_path).resolve().parent, Path(after_path).resolve().parent}
    if destination in source_directories:
        raise ImageValidationError(
            "Output directory must be separate from the original input image directories. "
            "Choose a dedicated generated-output folder."
        )
    return destination


def _annotate(image: np.ndarray, regions: list[ChangeRegion]) -> np.ndarray:
    annotated = image.copy()
    for number, region in enumerate(regions, start=1):
        top_left = (region.x, region.y)
        bottom_right = (region.x + region.width, region.y + region.height)
        cv2.rectangle(annotated, top_left, bottom_right, (0, 0, 255), 2)
        label_y = max(region.y - 8, 18)
        cv2.putText(
            annotated,
            f"Potential change {number}",
            (region.x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
    return annotated


def _side_by_side(before: np.ndarray, after: np.ndarray, after_label: str = "After") -> np.ndarray:
    comparison = np.hstack((before, after))
    cv2.putText(comparison, "Before", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(
        comparison,
        after_label,
        (before.shape[1] + 15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return comparison


def _largest_valid_rectangle(mask: np.ndarray) -> tuple[int, int, int, int]:
    """Find the largest all-valid rectangle for SSIM without warped borders."""

    binary = (mask > 0).astype(np.uint8)
    heights = np.zeros(binary.shape[1], dtype=np.int32)
    best_area = 0
    best = (0, 0, 0, 0)
    for row, values in enumerate(binary):
        heights = np.where(values, heights + 1, 0)
        stack: list[int] = []
        for index in range(len(heights) + 1):
            current = int(heights[index]) if index < len(heights) else 0
            while stack and current < int(heights[stack[-1]]):
                height = int(heights[stack.pop()])
                left = stack[-1] + 1 if stack else 0
                width = index - left
                area = height * width
                if area > best_area:
                    best_area = area
                    best = (left, row - height + 1, width, height)
            stack.append(index)
    return best


def _derived_alignment_label(image: np.ndarray) -> np.ndarray:
    labelled = image.copy()
    cv2.putText(
        labelled,
        "DERIVED: aligned to before coordinates",
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 0, 255),
        2,
        cv2.LINE_AA,
    )
    return labelled


def _normalise_illumination(reference: np.ndarray, candidate: np.ndarray) -> np.ndarray:
    """Apply a capped global mean/std correction without local reconstruction."""

    reference_mean, reference_std = cv2.meanStdDev(reference)
    candidate_mean, candidate_std = cv2.meanStdDev(candidate)
    gain = float(reference_std[0, 0] / max(candidate_std[0, 0], 1.0))
    gain = float(np.clip(gain, 0.85, 1.15))
    adjusted = (candidate.astype(np.float32) - float(candidate_mean[0, 0])) * gain + float(reference_mean[0, 0])
    return np.clip(adjusted, 0, 255).astype(np.uint8)


def _ssim_difference(
    before_roi: np.ndarray,
    after_roi: np.ndarray,
    settings: DetectionConfig,
) -> tuple[float, np.ndarray]:
    """Return a single- or two-scale SSIM score and 0--255 difference map."""

    scales = (1.0, 0.5) if settings.multiscale_ssim else (1.0,)
    scores: list[float] = []
    maps: list[np.ndarray] = []
    for scale in scales:
        if scale == 1.0:
            before_scale, after_scale = before_roi, after_roi
        else:
            size = (max(7, int(before_roi.shape[1] * scale)), max(7, int(before_roi.shape[0] * scale)))
            before_scale = cv2.resize(before_roi, size, interpolation=cv2.INTER_AREA)
            after_scale = cv2.resize(after_roi, size, interpolation=cv2.INTER_AREA)
        score, similarity = structural_similarity(before_scale, after_scale, full=True)
        scores.append(float(score))
        if similarity.shape != before_roi.shape:
            similarity = cv2.resize(similarity, (before_roi.shape[1], before_roi.shape[0]), interpolation=cv2.INTER_LINEAR)
        maps.append(similarity)
    similarity_map = np.mean(np.stack(maps), axis=0)
    return float(np.mean(scores)), np.clip((1.0 - similarity_map) * 255.0, 0, 255).astype(np.uint8)


def _heatmap_overlay(before: np.ndarray, heatmap: np.ndarray, difference: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Blend meaningful heatmap pixels over before coordinates for review."""

    overlay = before.copy()
    changed = (difference > 0) & (valid_mask > 0)
    blended = cv2.addWeighted(before, 0.60, heatmap, 0.40, 0)
    overlay[changed] = blended[changed]
    cv2.putText(overlay, "DERIVED: SSIM heatmap overlay", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    return overlay


def detect_changes(
    before_path: str | Path,
    after_path: str | Path,
    output_dir: str | Path | None = None,
    config: DetectionConfig | None = None,
    alignment_config: AlignmentConfig | None = None,
) -> ChangeDetectionResult:
    """Compare two images and optionally save visual analysis artefacts.

    Original input files are opened read-only and are never overwritten.  The
    With no ``alignment_config`` (the Phase 1 default), the method requires
    matching dimensions and makes no geometric changes. When alignment is
    requested, ``after`` is transformed into ``before`` coordinates only after
    passing strict feature, geometry, and overlap checks. Returned regions are
    potential visual changes only.
    """

    settings = config or DetectionConfig()
    before = _load_image(before_path)
    after = _load_image(after_path)
    alignment: AlignmentResult | None = None
    if alignment_config is None:
        _validate_matching_dimensions(before, after)
        comparable_after = after
        valid_mask = np.full(before.shape[:2], 255, dtype=np.uint8)
    else:
        alignment = align_images(before, after, alignment_config)
        comparable_after = alignment.aligned_after
        valid_mask = alignment.valid_overlap_mask

    before_gray = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY)
    after_gray = cv2.cvtColor(comparable_after, cv2.COLOR_BGR2GRAY)
    roi_x, roi_y, roi_width, roi_height = _largest_valid_rectangle(valid_mask)
    if roi_width < 7 or roi_height < 7:
        raise AlignmentError("Alignment rejected: no sufficiently large rectangular valid-overlap region for SSIM.")
    before_roi = before_gray[roi_y : roi_y + roi_height, roi_x : roi_x + roi_width]
    after_roi = after_gray[roi_y : roi_y + roi_height, roi_x : roi_x + roi_width]
    if settings.normalize_illumination:
        after_roi = _normalise_illumination(before_roi, after_roi)
    if settings.gaussian_blur_kernel:
        before_roi = cv2.GaussianBlur(before_roi, (settings.gaussian_blur_kernel, settings.gaussian_blur_kernel), 0)
        after_roi = cv2.GaussianBlur(after_roi, (settings.gaussian_blur_kernel, settings.gaussian_blur_kernel), 0)
    score, roi_difference = _ssim_difference(before_roi, after_roi, settings)

    # SSIM values are -1..1; clipping protects conversion against tiny float error.
    difference_image = np.zeros(before_gray.shape, dtype=np.uint8)
    difference_image[roi_y : roi_y + roi_height, roi_x : roi_x + roi_width] = roi_difference
    # Do not let half-windows at the valid-ROI edge create false contours.
    window_margin = 3
    difference_image[roi_y : roi_y + window_margin, :] = 0
    difference_image[roi_y + roi_height - window_margin : roi_y + roi_height, :] = 0
    difference_image[:, roi_x : roi_x + window_margin] = 0
    difference_image[:, roi_x + roi_width - window_margin : roi_x + roi_width] = 0
    difference_image[valid_mask == 0] = 0
    threshold_type = cv2.THRESH_BINARY if settings.threshold_method == "fixed" else cv2.THRESH_BINARY + cv2.THRESH_OTSU
    threshold_value = settings.difference_threshold if settings.threshold_method == "fixed" else 0
    _, threshold_mask = cv2.threshold(difference_image, threshold_value, 255, threshold_type)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (settings.morphology_kernel_size, settings.morphology_kernel_size),
    )
    cleaned_mask = cv2.morphologyEx(
        threshold_mask,
        cv2.MORPH_OPEN,
        kernel,
        iterations=settings.morphology_iterations,
    )
    cleaned_mask[valid_mask == 0] = 0
    cleaned_mask = cv2.morphologyEx(
        cleaned_mask,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=settings.morphology_iterations,
    )

    regions = []
    component_count, _, statistics, _ = cv2.connectedComponentsWithStats(cleaned_mask, connectivity=8)
    for label in range(1, component_count):
        x, y, width, height, area = statistics[label]
        if float(area) >= settings.minimum_region_area:
            regions.append(ChangeRegion(int(x), int(y), int(width), int(height), float(area)))
    regions.sort(key=lambda region: (region.y, region.x))
    valid_area = int(np.count_nonzero(valid_mask))
    scene_scale_region = any(region.area / max(valid_area, 1) >= settings.inconclusive_region_ratio for region in regions)
    analysis_status: Literal["complete", "inconclusive"] = "inconclusive" if alignment is not None and scene_scale_region else "complete"
    finding_note = (
        "Inconclusive: a detected region covers a scene-scale portion of the valid overlap. "
        "The potential changes are retained for review but are not a reliable localized finding."
        if analysis_status == "inconclusive" else None
    )

    output_paths: dict[str, str] = {}
    if output_dir is not None:
        destination = _validate_output_destination(output_dir, before_path, after_path)
        destination.mkdir(parents=True, exist_ok=True)
        annotated_before = _annotate(before, regions)
        annotated_after = _annotate(comparable_after, regions)
        heatmap = cv2.applyColorMap(difference_image, cv2.COLORMAP_JET)
        output_paths = {
            "annotated_before": _write_image(destination / "annotated_before.png", annotated_before),
            "annotated_after": _write_image(destination / "annotated_after.png", annotated_after),
            "difference_mask": _write_image(destination / "difference_mask.png", cleaned_mask),
            "difference_heatmap": _write_image(destination / "difference_heatmap.png", heatmap),
            "side_by_side": _write_image(
                destination / "side_by_side.png",
                _side_by_side(annotated_before, annotated_after, "Aligned after (derived)" if alignment else "After"),
            ),
        }
        if alignment is not None:
            output_paths.update({
                "aligned_after": _write_image(destination / "aligned_after.png", _derived_alignment_label(alignment.aligned_after)),
                "feature_matches": _write_image(destination / "feature_matches.png", alignment.feature_matches),
                "feature_distribution": _write_image(destination / "feature_distribution.png", alignment.feature_distribution),
                "alignment_overlay": _write_image(destination / "alignment_overlay.png", alignment.overlay),
                "valid_overlap_mask": _write_image(destination / "valid_overlap_mask.png", alignment.valid_overlap_mask),
                "heatmap_overlay": _write_image(destination / "heatmap_overlay.png", _heatmap_overlay(before, heatmap, difference_image, valid_mask)),
            })

    return ChangeDetectionResult(
        ssim_score=float(score),
        changed_region_count=len(regions),
        regions=tuple(regions),
        output_paths=output_paths,
        alignment_metrics=alignment.metrics.to_dict() if alignment is not None else None,
        analysis_status=analysis_status,
        finding_note=finding_note,
    )
