"""Offline unit tests for the injectable YOLO object-detection service."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.object_detection import (  # noqa: E402
    ObjectDetectionConfig,
    ObjectDetectionError,
    ObjectDetectionService,
)


class FakeBoxes:
    def __init__(self, xyxy: list[list[float]], confidence: list[float], classes: list[int]) -> None:
        self.xyxy = np.asarray(xyxy, dtype=np.float32)
        self.conf = np.asarray(confidence, dtype=np.float32)
        self.cls = np.asarray(classes, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.xyxy)


class FakeResult:
    def __init__(self, boxes: FakeBoxes | None, names: dict[int, str] | None = None) -> None:
        self.boxes = boxes
        self.names = names or {41: "cup", 76: "scissors"}


class FakeModel:
    def __init__(self, result: FakeResult) -> None:
        self.result = result
        self.calls: list[tuple[str, dict[str, object]]] = []

    def __call__(self, source: str, **kwargs: object) -> list[FakeResult]:
        self.calls.append((source, kwargs))
        return [self.result]


class ObjectDetectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_directory = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp_directory.name)
        self.image_path = self.directory / "scene.png"
        image = np.full((100, 160, 3), 220, dtype=np.uint8)
        cv2.rectangle(image, (10, 15), (70, 80), (10, 10, 10), -1)
        self.assertTrue(cv2.imwrite(str(self.image_path), image))
        self.model_path = self.directory / "fake_yolo.pt"
        self.model_path.touch()

    def tearDown(self) -> None:
        self.temp_directory.cleanup()

    def service(self, model: FakeModel, confidence: float = 0.25) -> ObjectDetectionService:
        return ObjectDetectionService(
            ObjectDetectionConfig(model_path=self.model_path, confidence_threshold=confidence),
            model_loader=lambda _: model,
        )

    def test_valid_result_contains_original_pixel_coordinates(self) -> None:
        model = FakeModel(FakeResult(FakeBoxes([[10.5, 15.0, 70.5, 80.0]], [0.94], [41])))
        result = self.service(model).detect(self.image_path)
        item = result.detected_objects[0]
        self.assertEqual(result.image_width, 160)
        self.assertEqual(result.image_height, 100)
        self.assertEqual(item.class_name, "cup")
        self.assertAlmostEqual(item.center_x, 40.5)
        self.assertAlmostEqual(item.width, 60.0)
        self.assertEqual(item.detection_id, "det_001")

    def test_multiple_detected_objects_are_returned(self) -> None:
        model = FakeModel(FakeResult(FakeBoxes([[10, 15, 70, 80], [80, 20, 140, 90]], [0.94, 0.77], [41, 76])))
        result = self.service(model).detect(self.image_path)
        self.assertEqual(result.detected_object_count, 2)
        self.assertEqual([item.class_name for item in result.detected_objects], ["cup", "scissors"])

    def test_no_objects_is_a_valid_result(self) -> None:
        result = self.service(FakeModel(FakeResult(None))).detect(self.image_path)
        self.assertEqual(result.detected_object_count, 0)
        self.assertEqual(result.analysis_status, "no_detections")

    def test_confidence_threshold_is_forwarded_and_enforced(self) -> None:
        model = FakeModel(FakeResult(FakeBoxes([[10, 15, 70, 80], [80, 20, 140, 90]], [0.91, 0.40], [41, 76])))
        result = self.service(model, confidence=0.80).detect(self.image_path)
        self.assertEqual(result.detected_object_count, 1)
        self.assertEqual(model.calls[0][1]["conf"], 0.80)

    def test_coordinates_are_clamped_to_input_image(self) -> None:
        model = FakeModel(FakeResult(FakeBoxes([[-5, -10, 180, 130]], [0.9], [41])))
        item = self.service(model).detect(self.image_path).detected_objects[0]
        self.assertEqual((item.x_min, item.y_min, item.x_max, item.y_max), (0.0, 0.0, 160.0, 100.0))

    def test_invalid_path_is_rejected(self) -> None:
        with self.assertRaisesRegex(ObjectDetectionError, "does not exist"):
            self.service(FakeModel(FakeResult(None))).detect(self.directory / "missing.png")

    def test_invalid_file_is_rejected(self) -> None:
        invalid = self.directory / "invalid.png"
        invalid.write_text("not an image", encoding="utf-8")
        with self.assertRaisesRegex(ObjectDetectionError, "decode"):
            self.service(FakeModel(FakeResult(None))).detect(invalid)

    def test_result_is_json_serialisable(self) -> None:
        result = self.service(FakeModel(FakeResult(FakeBoxes([[10, 15, 70, 80]], [0.94], [41])))).detect(self.image_path)
        payload = json.loads(json.dumps(result.to_dict()))
        self.assertEqual(payload["detections"][0]["bounding_box"]["x_min"], 10.0)
        self.assertIn("missing detections", payload["interpretation"].lower())

    def test_annotated_outputs_are_generated_without_changing_original(self) -> None:
        model = FakeModel(FakeResult(FakeBoxes([[10, 15, 70, 80]], [0.94], [41])))
        service = self.service(model)
        original = self.image_path.read_bytes()
        result = service.detect(self.image_path)
        output_directory = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(output_directory, ignore_errors=True))
        outputs = service.save_outputs(self.image_path, output_directory, result)
        self.assertEqual(self.image_path.read_bytes(), original)
        self.assertTrue(Path(outputs["annotated_image"]).is_file())
        self.assertTrue(Path(outputs["detections_json"]).is_file())

    def test_output_directory_inside_evidence_directory_is_rejected(self) -> None:
        result = self.service(FakeModel(FakeResult(None))).detect(self.image_path)
        with self.assertRaisesRegex(ObjectDetectionError, "separate"):
            ObjectDetectionService.save_outputs(self.image_path, self.directory / "derived", result)

    def test_model_is_loaded_lazily_and_reused(self) -> None:
        model = FakeModel(FakeResult(None))
        load_calls: list[str] = []
        service = ObjectDetectionService(
            ObjectDetectionConfig(model_path=self.model_path),
            model_loader=lambda path: (load_calls.append(path) or model),
        )
        self.assertEqual(load_calls, [])
        service.detect(self.image_path)
        service.detect(self.image_path)
        self.assertEqual(len(load_calls), 1)
        self.assertEqual(len(model.calls), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
