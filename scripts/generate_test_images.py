"""Create deterministic synthetic photographs for the Phase 1 demonstration.

The generated files are illustrations, not real evidence.  Existing images are
replaced only in the local sample folders; originals outside those folders are
never accessed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def build_scene() -> np.ndarray:
    """Return a neutral synthetic scene with stable background details."""

    image = np.full((600, 900, 3), (214, 210, 202), dtype=np.uint8)
    cv2.rectangle(image, (25, 25), (875, 575), (120, 120, 120), 3)
    cv2.line(image, (25, 430), (875, 430), (155, 155, 155), 3)
    cv2.rectangle(image, (110, 300), (740, 390), (88, 105, 125), -1)
    cv2.rectangle(image, (110, 300), (740, 390), (50, 55, 65), 3)
    cv2.rectangle(image, (665, 85), (810, 245), (180, 162, 135), -1)
    cv2.rectangle(image, (665, 85), (810, 245), (85, 75, 60), 3)
    cv2.putText(image, "SYNTHETIC SCENE", (45, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (60, 60, 60), 2)
    return image


def generate_samples(before_path: Path, after_path: Path) -> None:
    """Generate a pair containing added, removed, and relocated visual elements."""

    before = build_scene()
    after = before.copy()

    # Removed visual element: blue circle appears only in the before image.
    cv2.circle(before, (210, 220), 48, (190, 90, 35), -1)
    cv2.circle(before, (210, 220), 48, (60, 60, 60), 2)
    # Added visual element: red rectangle appears only in the after image.
    cv2.rectangle(after, (390, 145), (510, 245), (30, 30, 205), -1)
    cv2.rectangle(after, (390, 145), (510, 245), (60, 60, 60), 2)
    # Relocated visual element: same green marker changes position.
    cv2.rectangle(before, (535, 450), (600, 510), (45, 150, 45), -1)
    cv2.rectangle(after, (735, 450), (800, 510), (45, 150, 45), -1)

    before_path.parent.mkdir(parents=True, exist_ok=True)
    after_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(before_path), before) or not cv2.imwrite(str(after_path), after):
        raise OSError("Could not write synthetic sample images.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate CrimeScene AI synthetic Phase 1 sample images.")
    parser.add_argument("--before", type=Path, default=PROJECT_ROOT / "samples" / "before" / "synthetic_before.png")
    parser.add_argument("--after", type=Path, default=PROJECT_ROOT / "samples" / "after" / "synthetic_after.png")
    arguments = parser.parse_args()
    generate_samples(arguments.before, arguments.after)
    print(f"Created synthetic before image: {arguments.before.resolve()}")
    print(f"Created synthetic after image:  {arguments.after.resolve()}")


if __name__ == "__main__":
    main()
