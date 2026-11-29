"""Evidence-safe object detection using the Ultralytics Python API.

Pretrained COCO detections are descriptive leads for human review only. A
missing detection is never interpreted here as a confirmed removed object.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Protocol

import cv2
import numpy as np


SUPPORTED_IMAGE_EXTENSIONS = frozenset({".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"})
PROJECT_ROOT = Path(__file__).resolve().parents[3]


class ObjectDetectionError(ValueError):
    """Raised when an image or object-detection operation is not usable."""


class PredictionModel(Protocol):
    """The minimal Ultralytics model surface used by this service."""

    def __call__(self, source: str, **kwargs: Any) -> list[Any]: ...


ModelLoader = Callable[[str], PredictionModel]


@dataclass(frozen=True)
class ObjectDetectionConfig:
    """Runtime configuration for a pretrained object detector."""

    model_path: str | Path = "yolo11n.pt"
    confidence_threshold: float = 0.25
    image_size: int = 640
    device: str = "cpu"

    def __post_init__(self) -> None:
        if not 0 <= self.confidence_threshold <= 1:
            raise ValueError("confidence_threshold must be between 0 and 1.")
        if self.image_size < 32:
            raise ValueError("image_size must be at least 32 pixels.")
        if not self.device:
            raise ValueError("device must not be empty.")


@dataclass(frozen=True)
class DetectedObject:
    """One COCO-model detection in original input-image pixel coordinates."""

    detection_id: str
    class_id: int
    class_name: str
    confidence: float
    x_min: float
    y_min: float
    x_max: float
    y_max: float
    center_x: float
    center_y: float
    width: float
    height: float

    def to_dict(self) -> dict[str, int | float | str | dict[str, float]]:
        data = asdict(self)
        data["bounding_box"] = {
            "x_min": self.x_min,
            "y_min": self.y_min,
            "x_max": self.x_max,
            "y_max": self.y_max,
            "width": self.width,
            "height": self.height,
        }
        data["center"] = {"x": self.center_x, "y": self.center_y}
        return data


@dataclass(frozen=True)
class ObjectDetectionResult:
    """JSON-serialisable result of analysing one image."""

    image_path: str
    image_width: int
    image_height: int
    model_name: str
    inference_time_ms: float
    detected_objects: tuple[DetectedObject, ...]
    analysis_status: str

    @property
    def detected_object_count(self) -> int:
        return len(self.detected_objects)

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_path": self.image_path,
            "image_dimensions": {"width": self.image_width, "height": self.image_height},
            "model_name": self.model_name,
            "inference_time_ms": self.inference_time_ms,
            "detected_object_count": self.detected_object_count,
            "analysis_status": self.analysis_status,
            "detections": [item.to_dict() for item in self.detected_objects],
            "interpretation": (
                "Detections are model outputs for human review. Missing detections do not confirm object removal."
            ),
        }


def _to_numpy(value: Any) -> np.ndarray:
    """Convert Ultralytics/Torch values or test doubles into NumPy arrays."""

    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _default_model_loader(model_path: str) -> PredictionModel:
    try:
        from ultralytics import YOLO
    except ImportError as error:  # pragma: no cover - environment configuration
        raise ObjectDetectionError("Ultralytics is not installed. Install the documented CPU dependencies.") from error
    return YOLO(model_path)


class ObjectDetectionService:
    """Lazily loaded reusable YOLO service, suitable for a future API layer."""

    def __init__(
        self,
        config: ObjectDetectionConfig | None = None,
        model_loader: ModelLoader | None = None,
    ) -> None:
        self.config = config or ObjectDetectionConfig()
        self._model_loader = model_loader or _default_model_loader
        self._model: PredictionModel | None = None
        self._resolved_model_path: Path | None = None

    def _resolve_model_path(self) -> Path:
        configured = Path(self.config.model_path)
        if configured.is_file():
            return configured.resolve()
        if configured.name == "yolo11n.pt":
            root_model = PROJECT_ROOT / "yolo11n.pt"
            managed_model = PROJECT_ROOT / "models" / "yolo11n.pt"
            if root_model.is_file():
                return root_model.resolve()
            if managed_model.is_file():
                return managed_model.resolve()
        raise ObjectDetectionError(
            f"Model weights were not found: {configured}. Place existing yolo11n.pt in the project root or models directory."
        )

    def _get_model(self) -> PredictionModel:
        if self._model is None:
            self._resolved_model_path = self._resolve_model_path()
            try:
                self._model = self._model_loader(str(self._resolved_model_path))
            except Exception as error:
                raise ObjectDetectionError(f"Could not load YOLO model '{self._resolved_model_path.name}': {error}") from error
        return self._model

    @staticmethod
    def _load_image(image_path: str | Path) -> tuple[Path, np.ndarray]:
        path = Path(image_path)
        if not path.is_file():
            raise ObjectDetectionError(f"Image path does not exist or is not a file: {path}")
        if path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            raise ObjectDetectionError(f"Unsupported image format: {path.suffix or '(none)'}")
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None or image.size == 0:
            raise ObjectDetectionError(f"Could not decode image file: {path}")
        return path.resolve(), image

    def detect(self, image_path: str | Path) -> ObjectDetectionResult:
        """Run one evidence-safe prediction; source files are read but never changed."""

        resolved_path, image = self._load_image(image_path)
        model = self._get_model()
        started = perf_counter()
        try:
            predictions = model(
                str(resolved_path),
                conf=self.config.confidence_threshold,
                imgsz=self.config.image_size,
                device=self.config.device,
                verbose=False,
            )
        except Exception as error:
            raise ObjectDetectionError(f"YOLO prediction failed: {error}") from error
        elapsed_ms = (perf_counter() - started) * 1000
        if not predictions:
            raise ObjectDetectionError("YOLO prediction returned no result object.")

        prediction = predictions[0]
        reported_speed = getattr(prediction, "speed", {})
        inference_time_ms = float(reported_speed.get("inference", elapsed_ms)) if isinstance(reported_speed, dict) else elapsed_ms
        names = getattr(prediction, "names", getattr(model, "names", {}))
        boxes = getattr(prediction, "boxes", None)
        detections: list[DetectedObject] = []
        if boxes is not None and len(boxes) > 0:
            coordinates = _to_numpy(boxes.xyxy)
            confidences = _to_numpy(boxes.conf).reshape(-1)
            class_ids = _to_numpy(boxes.cls).reshape(-1)
            detection_number = 0
            for box, confidence, class_id in zip(coordinates, confidences, class_ids):
                if float(confidence) < self.config.confidence_threshold:
                    continue
                x_min, y_min, x_max, y_max = (float(value) for value in box[:4])
                x_min, x_max = sorted((max(0.0, x_min), min(float(image.shape[1]), x_max)))
                y_min, y_max = sorted((max(0.0, y_min), min(float(image.shape[0]), y_max)))
                numeric_class_id = int(class_id)
                class_name = names.get(numeric_class_id, str(numeric_class_id)) if isinstance(names, dict) else str(numeric_class_id)
                detection_number += 1
                detections.append(
                    DetectedObject(
                        detection_id=f"det_{detection_number:03d}",
                        class_id=numeric_class_id,
                        class_name=str(class_name),
                        confidence=float(confidence),
                        x_min=x_min,
                        y_min=y_min,
                        x_max=x_max,
                        y_max=y_max,
                        center_x=(x_min + x_max) / 2,
                        center_y=(y_min + y_max) / 2,
                        width=x_max - x_min,
                        height=y_max - y_min,
                    )
                )
        height, width = image.shape[:2]
        return ObjectDetectionResult(
            image_path=str(resolved_path),
            image_width=width,
            image_height=height,
            model_name=(self._resolved_model_path or Path(self.config.model_path)).name,
            inference_time_ms=round(inference_time_ms, 3),
            detected_objects=tuple(detections),
            analysis_status="complete" if detections else "no_detections",
        )

    @staticmethod
    def annotate_image(image_path: str | Path, result: ObjectDetectionResult) -> np.ndarray:
        """Return a labelled derived copy using a stable colour per class."""

        _, image = ObjectDetectionService._load_image(image_path)
        annotated = image.copy()
        for item in result.detected_objects:
            hue = (item.class_id * 47) % 180
            colour = tuple(int(channel) for channel in cv2.cvtColor(np.uint8([[[hue, 210, 255]]]), cv2.COLOR_HSV2BGR)[0, 0])
            start = (round(item.x_min), round(item.y_min))
            end = (round(item.x_max), round(item.y_max))
            cv2.rectangle(annotated, start, end, colour, 2)
            label = f"{item.class_name} {item.confidence:.2f}"
            text_y = max(start[1] - 7, 18)
            cv2.putText(annotated, label, (start[0], text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 2, cv2.LINE_AA)
        return annotated

    @staticmethod
    def save_outputs(image_path: str | Path, output_dir: str | Path, result: ObjectDetectionResult) -> dict[str, str]:
        """Write derived annotation and JSON outside the original image directory."""

        source_path, _ = ObjectDetectionService._load_image(image_path)
        destination = Path(output_dir).resolve()
        if destination == source_path.parent or source_path.parent in destination.parents:
            raise ObjectDetectionError("Output directory must be separate from the original evidence image directory.")
        destination.mkdir(parents=True, exist_ok=True)
        annotated_path = destination / "annotated_image.png"
        if not cv2.imwrite(str(annotated_path), ObjectDetectionService.annotate_image(source_path, result)):
            raise OSError(f"Could not write annotated image: {annotated_path}")
        json_path = destination / "detections.json"
        json_path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
        return {"annotated_image": str(annotated_path.resolve()), "detections_json": str(json_path.resolve())}

    def analyse(self, image_path: str | Path, output_dir: str | Path | None = None) -> ObjectDetectionResult:
        """Detect objects and optionally create derived outputs in ``output_dir``."""

        result = self.detect(image_path)
        if output_dir is not None:
            self.save_outputs(image_path, output_dir, result)
        return result
