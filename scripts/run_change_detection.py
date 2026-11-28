"""Command-line entry point for the Phase 1 change-detection demonstration."""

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


def main() -> None:
    parser = argparse.ArgumentParser(description="Find potential visual changes between two aligned images.")
    parser.add_argument("--before", type=Path, default=PROJECT_ROOT / "samples" / "before" / "synthetic_before.png")
    parser.add_argument("--after", type=Path, default=PROJECT_ROOT / "samples" / "after" / "synthetic_after.png")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs")
    parser.add_argument("--threshold", type=int, default=25, help="SSIM difference threshold from 0 to 255.")
    parser.add_argument("--minimum-area", type=float, default=100.0, help="Ignore regions smaller than this pixel area.")
    arguments = parser.parse_args()

    try:
        config = DetectionConfig(
            difference_threshold=arguments.threshold,
            minimum_region_area=arguments.minimum_area,
        )
        result = detect_changes(arguments.before, arguments.after, arguments.output_dir, config)
    except (ImageValidationError, ValueError, OSError) as error:
        parser.exit(2, f"Change detection failed: {error}\n")

    print(json.dumps(result.to_dict(), indent=2))
    print("\nInterpretation: these are potential visual changes, not proof of evidence tampering.")


if __name__ == "__main__":
    main()
