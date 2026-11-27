from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

from .config import settings


CHARACTER_CLASSES = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
PLATE_CLASS_NAMES = [
    f"plate_{color}_{plate_type}"
    for color in ("white", "yellow", "blue", "red", "unknown")
    for plate_type in ("one_line", "two_line")
]
UNIFIED_CLASS_NAMES = PLATE_CLASS_NAMES + [f"char_{character}" for character in CHARACTER_CLASSES]


def infer_onnx_input_size(path: Path, fallback: int) -> int:
    try:
        model_input = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).get_inputs()[0].shape
        if len(model_input) >= 4 and isinstance(model_input[-1], int) and isinstance(model_input[-2], int) and model_input[-1] == model_input[-2]:
            return int(model_input[-1])
    except Exception:
        pass
    return fallback


@dataclass(frozen=True)
class ModelDetection:
    x: int
    y: int
    width: int
    height: int
    confidence: float
    class_name: str = "license_plate"
    class_id: int = 0


class OnnxPlateDetector:
    def __init__(self, path: Path, input_size: int) -> None:
        self.path = path
        metadata = {}
        metadata_path = path.with_suffix(".json")
        if metadata_path.exists():
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            except (OSError, ValueError, TypeError):
                metadata = {}
        inferred_size = infer_onnx_input_size(path, input_size)
        self.input_size = int(metadata.get("input_size") or metadata.get("imgsz") or inferred_size)
        names = metadata.get("class_names")
        if isinstance(names, dict):
            names = [names.get(str(index), names.get(index)) for index in range(len(names))]
        self.class_names = [str(name) for name in names] if isinstance(names, list) and names else ["license_plate"]
        self.is_unified = any(name.startswith("char_") for name in self.class_names)
        self.net = cv2.dnn.readNetFromONNX(str(path))
        self._inference_lock = Lock()
        self.name = self._model_name()

    def _model_name(self) -> str:
        metadata_path = self.path.with_suffix(".json")
        if metadata_path.exists():
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                name = str(metadata.get("name") or self.path.stem)
                version = str(metadata.get("version") or "onnx")
                return f"{name}:{version}"
            except (OSError, ValueError, TypeError):
                pass
        return f"{self.path.stem}:onnx"

    def predict_all(self, image: Image.Image, threshold: float) -> list[ModelDetection]:
        rgb = np.asarray(image.convert("RGB"))
        source_height, source_width = rgb.shape[:2]
        scale = min(self.input_size / source_width, self.input_size / source_height)
        resized_width = max(1, int(round(source_width * scale)))
        resized_height = max(1, int(round(source_height * scale)))
        resized = cv2.resize(rgb, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
        pad_x = (self.input_size - resized_width) // 2
        pad_y = (self.input_size - resized_height) // 2
        canvas = np.full((self.input_size, self.input_size, 3), 114, dtype=np.uint8)
        canvas[pad_y : pad_y + resized_height, pad_x : pad_x + resized_width] = resized
        blob = cv2.dnn.blobFromImage(canvas, 1.0 / 255.0, (self.input_size, self.input_size), swapRB=True, crop=False)
        with self._inference_lock:
            self.net.setInput(blob)
            output = self.net.forward()
        rows = self._prediction_rows(output)

        boxes: list[list[int]] = []
        scores: list[float] = []
        class_ids: list[int] = []
        for row in rows:
            parsed = self._parse_row(row, len(self.class_names))
            if parsed is None:
                continue
            center_x, center_y, width, height, score, class_id = parsed
            if score < threshold or width <= 1 or height <= 1:
                continue
            left = int(round((center_x - width / 2 - pad_x) / scale))
            top = int(round((center_y - height / 2 - pad_y) / scale))
            box_width = int(round(width / scale))
            box_height = int(round(height / scale))
            left = max(0, min(source_width - 1, left))
            top = max(0, min(source_height - 1, top))
            box_width = max(1, min(source_width - left, box_width))
            box_height = max(1, min(source_height - top, box_height))
            boxes.append([left, top, box_width, box_height])
            scores.append(score)
            class_ids.append(class_id)

        if not boxes:
            return []
        indexes: list[int] = []
        for class_id in sorted(set(class_ids)):
            candidates = [index for index, value in enumerate(class_ids) if value == class_id]
            kept = cv2.dnn.NMSBoxes([boxes[index] for index in candidates], [scores[index] for index in candidates], threshold, 0.45)
            indexes.extend(candidates[int(index)] for index in np.asarray(kept).reshape(-1).tolist())
        return [
            ModelDetection(
                *boxes[index],
                float(scores[index]),
                self.class_names[class_ids[index]] if class_ids[index] < len(self.class_names) else str(class_ids[index]),
                class_ids[index],
            )
            for index in indexes
        ]

    def predict(self, image: Image.Image, threshold: float) -> list[ModelDetection]:
        return [
            item for item in self.predict_all(image, threshold)
            if item.class_name == "license_plate" or item.class_name.startswith("plate_")
        ]

    def recognize(self, image: Image.Image, threshold: float = 0.25) -> tuple[str, float, list[ModelDetection]]:
        characters = [item for item in self.predict_all(image, threshold) if item.class_name.startswith("char_")]
        if not characters:
            return "", 0.0, []
        centers = np.asarray([item.y + item.height / 2 for item in characters], dtype=np.float32)
        median_height = float(np.median([item.height for item in characters]))
        if len(characters) < 2 or float(centers.max() - centers.min()) <= max(4.0, median_height * 0.60):
            ordered = sorted(characters, key=lambda item: item.x)
        else:
            split = float(np.median(centers))
            top = sorted((item for item in characters if item.y + item.height / 2 <= split), key=lambda item: item.x)
            bottom = sorted((item for item in characters if item.y + item.height / 2 > split), key=lambda item: item.x)
            ordered = top + bottom
        text = "".join(item.class_name.removeprefix("char_") for item in ordered)
        return text, float(np.mean([item.confidence for item in ordered])), ordered

    @staticmethod
    def plate_attributes(detection: ModelDetection) -> tuple[str, str]:
        if not detection.class_name.startswith("plate_"):
            return "unknown", "unknown"
        label = detection.class_name.removeprefix("plate_")
        plate_type = "two_line" if label.endswith("_two_line") else "one_line"
        color = label.removesuffix("_two_line").removesuffix("_one_line")
        return color, plate_type

    @staticmethod
    def _prediction_rows(output: np.ndarray) -> np.ndarray:
        array = np.asarray(output)
        while array.ndim > 2 and array.shape[0] == 1:
            array = array[0]
        if array.ndim == 1:
            array = array.reshape(1, -1)
        if array.ndim != 2:
            raise ValueError(f"Unsupported ONNX detector output shape: {tuple(np.asarray(output).shape)}")
        if array.shape[0] <= 128 and array.shape[1] > array.shape[0]:
            array = array.T
        return array

    @staticmethod
    def _parse_row(row: np.ndarray, configured_class_count: int = 1) -> tuple[float, float, float, float, float, int] | None:
        values = np.asarray(row, dtype=np.float32).reshape(-1)
        if values.size < 5:
            return None
        center_x, center_y, width, height = (float(value) for value in values[:4])
        class_count = min(configured_class_count, values.size - 4)
        if class_count <= 0:
            return None
        if values.size == 4 + class_count:
            objectness = 1.0
            class_scores = values[4 : 4 + class_count]
        else:
            objectness = float(values[4])
            class_scores = values[5 : 5 + class_count]
        class_id = int(np.argmax(class_scores))
        score = objectness * float(class_scores[class_id])
        return center_x, center_y, width, height, score, class_id


_lock = Lock()
_cached_detector: OnnxPlateDetector | None = None
_cached_signature: tuple[str, int, int] | None = None
_load_error = ""


def _signature(path: Path) -> tuple[str, int, int] | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    return str(path.resolve()), stat.st_mtime_ns, stat.st_size


def get_detector() -> tuple[OnnxPlateDetector | None, str]:
    global _cached_detector, _cached_signature, _load_error
    path = settings.detector_model_path
    signature = _signature(path)
    if signature is None:
        _cached_detector = None
        _cached_signature = None
        _load_error = ""
        return None, ""
    with _lock:
        if _cached_signature == signature and (_cached_detector is not None or _load_error):
            return _cached_detector, _load_error
        try:
            _cached_detector = OnnxPlateDetector(path, settings.detector_input_size)
            _load_error = ""
        except Exception as exc:
            _cached_detector = None
            _load_error = f"ONNX detector could not be loaded: {exc}"
        _cached_signature = signature
    return _cached_detector, _load_error


def detector_status() -> dict:
    detector, error = get_detector()
    path = settings.detector_model_path
    signature = _signature(path)
    modified_at = None
    if signature:
        modified_at = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()
    return {
        "mode": "onnx" if detector else "opencv_fallback",
        "model_name": detector.name if detector else "opencv-hybrid-baseline-v3",
        "model_path": str(path),
        "model_exists": path.exists(),
        "model_size_bytes": signature[2] if signature else 0,
        "modified_at": modified_at,
        "error": error,
        "unified": bool(detector and detector.is_unified),
        "capabilities": ["plate_detection", "character_ocr", "plate_color", "plate_type"] if detector and detector.is_unified else ["plate_detection"],
    }


def validate_onnx_model(path: Path) -> str:
    detector = OnnxPlateDetector(path, settings.detector_input_size)
    return detector.name


def validate_unified_onnx_model(path: Path) -> str:
    detector = OnnxPlateDetector(path, settings.detector_input_size)
    if detector.class_names != UNIFIED_CLASS_NAMES:
        raise ValueError(f"Unified model must use the fixed {len(UNIFIED_CLASS_NAMES)}-class PlateAI schema")
    blob = np.zeros((1, 3, detector.input_size, detector.input_size), dtype=np.float32)
    with detector._inference_lock:
        detector.net.setInput(blob)
        rows = detector._prediction_rows(detector.net.forward())
    output_width = int(rows.shape[1])
    expected_widths = {4 + len(UNIFIED_CLASS_NAMES), 5 + len(UNIFIED_CLASS_NAMES)}
    if output_width not in expected_widths:
        raise ValueError(
            f"Unified model output has {output_width - 4} prediction channels; expected {len(UNIFIED_CLASS_NAMES)} classes"
        )
    return detector.name
