"""Command-line entry point for Phase 1 detection with optional Phase 2 alignment."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIRECTORY = PROJECT_ROOT / "backend"
if str(BACKEND_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIRECTORY))

from app.services.change_detection import DetectionConfig, ImageValidationError, detect_changes  # noqa: E402
from app.services.image_alignment import AlignmentConfig, AlignmentError  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Find potential visual changes between two scene photographs.")
    parser.add_argument("--before", type=Path, default=PROJECT_ROOT / "samples" / "before" / "synthetic_before.png")
    parser.add_argument("--after", type=Path, default=PROJECT_ROOT / "samples" / "after" / "synthetic_after.png")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs")
    parser.add_argument("--threshold", type=int, default=25, help="SSIM difference threshold from 0 to 255.")
    parser.add_argument("--minimum-area", type=float, default=100.0, help="Ignore regions smaller than this pixel area.")
    parser.add_argument("--gaussian-blur", type=int, default=0, help="Odd SSIM smoothing kernel; zero disables smoothing.")
    parser.add_argument("--normalize-illumination", action="store_true", help="Use capped global illumination normalisation.")
    parser.add_argument("--multiscale-ssim", action="store_true", help="Average full and half-resolution SSIM maps.")
    parser.add_argument("--threshold-method", choices=("fixed", "otsu"), default="fixed")
    parser.add_argument("--align", action="store_true", help="Align the after image to before-image coordinates before comparison.")
    parser.add_argument("--alignment-model", choices=("auto", "similarity", "affine", "homography"), default="auto")
    parser.add_argument("--feature-detector", choices=("orb", "sift"), default="orb")
    parser.add_argument("--grid-rows", type=int, default=4)
    parser.add_argument("--grid-columns", type=int, default=4)
    parser.add_argument("--features-per-cell", type=int, default=180)
    parser.add_argument("--minimum-overlap", type=float, default=0.55, help="Minimum valid aligned overlap ratio when --align is used.")
    arguments = parser.parse_args()

    try:
        config = DetectionConfig(
            difference_threshold=arguments.threshold,
            minimum_region_area=arguments.minimum_area,
            gaussian_blur_kernel=arguments.gaussian_blur,
            normalize_illumination=arguments.normalize_illumination,
            multiscale_ssim=arguments.multiscale_ssim,
            threshold_method=arguments.threshold_method,
        )
        alignment_config = AlignmentConfig(
            model=arguments.alignment_model,
            minimum_overlap_ratio=arguments.minimum_overlap,
            feature_detector=arguments.feature_detector,
            grid_rows=arguments.grid_rows,
            grid_columns=arguments.grid_columns,
            maximum_features_per_cell=arguments.features_per_cell,
        ) if arguments.align else None
        result = detect_changes(
            arguments.before,
            arguments.after,
            arguments.output_dir,
            config,
            alignment_config,
        )
    except (ImageValidationError, AlignmentError, ValueError, OSError) as error:
        parser.exit(2, f"Change detection failed: {error}\n")

    print(json.dumps(result.to_dict(), indent=2))
    if result.analysis_status == "inconclusive":
        print("\nInterpretation: INCONCLUSIVE — no reliable localized finding is reported.")
    else:
        print("\nInterpretation: these are potential visual changes, not proof of evidence tampering.")


if __name__ == "__main__":
    main()
