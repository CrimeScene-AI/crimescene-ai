"""Run evidence-safe pretrained YOLO object detection through the Python API."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIRECTORY = PROJECT_ROOT / "backend"
if str(BACKEND_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIRECTORY))

from app.services.object_detection import ObjectDetectionConfig, ObjectDetectionError, ObjectDetectionService  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run pretrained YOLO object detection without changing source images.")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="cpu")
    arguments = parser.parse_args()
    try:
        service = ObjectDetectionService(ObjectDetectionConfig(
            model_path=arguments.model,
            confidence_threshold=arguments.confidence,
            image_size=arguments.imgsz,
            device=arguments.device,
        ))
        result = service.analyse(arguments.image, arguments.output_dir)
    except (ObjectDetectionError, ValueError, OSError) as error:
        parser.exit(2, f"Object detection failed: {error}\n")
    print(json.dumps(result.to_dict(), indent=2))
    print("\nInterpretation: detections are model outputs; missing detections do not confirm removal.")


if __name__ == "__main__":
    main()
