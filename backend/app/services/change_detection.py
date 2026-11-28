"""SSIM-based, evidence-safe visual change detection.

This module compares two photographs from an already aligned camera position.
It identifies *potential visual changes*; it does not recognise objects or
establish that evidence was altered.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from skimage.metrics import structural_similarity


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

    def __post_init__(self) -> None:
        if not 0 <= self.difference_threshold <= 255:
            raise ValueError("difference_threshold must be between 0 and 255.")
        if self.minimum_region_area < 0:
            raise ValueError("minimum_region_area must be non-negative.")
        if self.morphology_kernel_size < 1 or self.morphology_kernel_size % 2 == 0:
            raise ValueError("morphology_kernel_size must be a positive odd number.")
        if self.morphology_iterations < 1:
            raise ValueError("morphology_iterations must be at least 1.")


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

    def to_dict(self) -> dict[str, Any]:
        return {
            "ssim_score": self.ssim_score,
            "changed_region_count": self.changed_region_count,
            "bounding_boxes": [region.to_dict() for region in self.regions],
            "output_paths": self.output_paths,
        }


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


def _side_by_side(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    comparison = np.hstack((before, after))
    cv2.putText(comparison, "Before", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(
        comparison,
        "After",
        (before.shape[1] + 15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return comparison


def detect_changes(
    before_path: str | Path,
    after_path: str | Path,
    output_dir: str | Path | None = None,
    config: DetectionConfig | None = None,
) -> ChangeDetectionResult:
    """Compare two images and optionally save visual analysis artefacts.

    Original input files are opened read-only and are never overwritten.  The
    method expects matching dimensions, fixed camera position, and broadly
    similar illumination.  Returned regions are potential visual changes only.
    """

    settings = config or DetectionConfig()
    before = _load_image(before_path)
    after = _load_image(after_path)
    _validate_matching_dimensions(before, after)

    before_gray = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY)
    after_gray = cv2.cvtColor(after, cv2.COLOR_BGR2GRAY)
    score, similarity_map = structural_similarity(before_gray, after_gray, full=True)

    # SSIM values are -1..1; clipping protects conversion against tiny float error.
    difference_image = np.clip((1.0 - similarity_map) * 255.0, 0, 255).astype(np.uint8)
    _, threshold_mask = cv2.threshold(
        difference_image, settings.difference_threshold, 255, cv2.THRESH_BINARY
    )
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
    cleaned_mask = cv2.morphologyEx(
        cleaned_mask,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=settings.morphology_iterations,
    )

    contours, _ = cv2.findContours(cleaned_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    regions = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area >= settings.minimum_region_area:
            x, y, width, height = cv2.boundingRect(contour)
            regions.append(ChangeRegion(x, y, width, height, area))
    regions.sort(key=lambda region: (region.y, region.x))

    output_paths: dict[str, str] = {}
    if output_dir is not None:
        destination = _validate_output_destination(output_dir, before_path, after_path)
        destination.mkdir(parents=True, exist_ok=True)
        annotated_before = _annotate(before, regions)
        annotated_after = _annotate(after, regions)
        heatmap = cv2.applyColorMap(difference_image, cv2.COLORMAP_JET)
        output_paths = {
            "annotated_before": _write_image(destination / "annotated_before.png", annotated_before),
            "annotated_after": _write_image(destination / "annotated_after.png", annotated_after),
            "difference_mask": _write_image(destination / "difference_mask.png", cleaned_mask),
            "difference_heatmap": _write_image(destination / "difference_heatmap.png", heatmap),
            "side_by_side": _write_image(destination / "side_by_side.png", _side_by_side(annotated_before, annotated_after)),
        }

    return ChangeDetectionResult(
        ssim_score=float(score),
        changed_region_count=len(regions),
        regions=tuple(regions),
        output_paths=output_paths,
    )
