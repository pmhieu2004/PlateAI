from __future__ import annotations

import json
import math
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
SVTR_CHARACTER_CLASSES = list("0123456789ABCDĐEFGHIJKLMNOPQRSTUVWXYZ")
SVTR_BASE_SHAPES = ((64, 64), (96, 48), (112, 40), (128, 32))


def cpu_session(path: Path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
CLASSIFIER_CLASSES = [
    "blue_one_line",
    "blue_two_line",
    "red_one_line",
    "red_two_line",
    "unknown_one_line",
    "unknown_two_line",
    "white_one_line",
    "white_two_line",
    "yellow_one_line",
    "yellow_two_line",
]


def _metadata(path: Path) -> dict:
    metadata_path = path.with_suffix(".json")
    if not metadata_path.exists():
        return {}
    try:
        return json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {}


def _model_name(path: Path) -> str:
    metadata = _metadata(path)
    return f"{metadata.get('name') or path.stem}:{metadata.get('version') or 'onnx'}"


def _class_names(path: Path, defaults: list[str]) -> list[str]:
    names = _metadata(path).get("class_names")
    if isinstance(names, dict):
        try:
            return [str(names[str(index)] if str(index) in names else names[index]) for index in range(len(names))]
        except (KeyError, TypeError):
            return defaults
    if isinstance(names, list) and names:
        return [str(value) for value in names]
    return defaults


def _signature(path: Path) -> tuple[str, int, int] | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    # A model and its class-order/threshold metadata form one runtime version.
    # Reload if metadata arrives just after the ONNX file during an import.
    metadata_path = path.with_suffix(".json")
    try:
        metadata_time = metadata_path.stat().st_mtime_ns
    except OSError:
        metadata_time = 0
    return str(path.resolve()), max(stat.st_mtime_ns, metadata_time), stat.st_size


def _prediction_rows(output: np.ndarray) -> np.ndarray:
    array = np.asarray(output)
    while array.ndim > 2 and array.shape[0] == 1:
        array = array[0]
    if array.ndim == 1:
        array = array.reshape(1, -1)
    if array.ndim != 2:
        raise ValueError(f"Unsupported YOLO ONNX output shape: {tuple(np.asarray(output).shape)}")
    if array.shape[0] <= 256 and array.shape[1] > array.shape[0]:
        array = array.T
    return array


@dataclass(frozen=True)
class CharacterDetection:
    x: int
    y: int
    width: int
    height: int
    confidence: float
    character: str


def order_character_detections(detections: list[CharacterDetection]) -> list[CharacterDetection]:
    """Return natural reading order for one-line and two-line plates."""
    if len(detections) < 2:
        return detections
    centers = np.asarray([item.y + item.height / 2 for item in detections], dtype=np.float32)
    median_height = float(np.median([item.height for item in detections]))
    if float(centers.max() - centers.min()) <= max(4.0, median_height * 0.60):
        return sorted(detections, key=lambda item: item.x)

    low, high = float(centers.min()), float(centers.max())
    for _ in range(8):
        low_group = centers[np.abs(centers - low) <= np.abs(centers - high)]
        high_group = centers[np.abs(centers - low) > np.abs(centers - high)]
        if not len(low_group) or not len(high_group):
            return sorted(detections, key=lambda item: item.x)
        low, high = float(low_group.mean()), float(high_group.mean())
    split = (low + high) / 2
    top = sorted((item for item in detections if item.y + item.height / 2 <= split), key=lambda item: item.x)
    bottom = sorted((item for item in detections if item.y + item.height / 2 > split), key=lambda item: item.x)
    return top + bottom


class YoloCharacterRecognizer:
    def __init__(self, path: Path, input_size: int) -> None:
        self.path = path
        metadata = _metadata(path)
        self.input_size = int(metadata.get("input_size") or metadata.get("imgsz") or input_size)
        self.net = cv2.dnn.readNetFromONNX(str(path))
        self.class_names = _class_names(path, CHARACTER_CLASSES)
        self.name = _model_name(path)
        self._lock = Lock()

    def recognize(self, image: Image.Image, threshold: float = 0.25) -> tuple[str, float, list[CharacterDetection]]:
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
        blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0, (self.input_size, self.input_size), swapRB=True, crop=False)
        with self._lock:
            self.net.setInput(blob)
            rows = _prediction_rows(self.net.forward())

        boxes: list[list[int]] = []
        scores: list[float] = []
        class_ids: list[int] = []
        class_count = len(self.class_names)
        for row in rows:
            values = np.asarray(row, dtype=np.float32).reshape(-1)
            if values.size < 4 + class_count:
                continue
            center_x, center_y, width, height = (float(value) for value in values[:4])
            if values.size >= 5 + class_count:
                objectness = float(values[4])
                class_scores = values[5 : 5 + class_count]
            else:
                objectness = 1.0
                class_scores = values[4 : 4 + class_count]
            class_id = int(np.argmax(class_scores))
            score = objectness * float(class_scores[class_id])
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
            return "", 0.0, []
        indexes = np.asarray(cv2.dnn.NMSBoxes(boxes, scores, threshold, 0.35)).reshape(-1).tolist()
        detections = order_character_detections(
            [
                CharacterDetection(*boxes[index], float(scores[index]), self.class_names[class_ids[index]])
                for index in indexes
            ]
        )
        text = "".join(item.character for item in detections)
        confidence = float(np.mean([item.confidence for item in detections])) if detections else 0.0
        return text, confidence, detections


class SvtrSequenceRecognizer:
    """CTC sequence recognizer used by LiteALPR's SVTR26-Tiny model."""

    is_sequence = True

    def __init__(self, path: Path, input_size: int) -> None:
        self.path = path
        self.input_size = input_size
        self.class_names = _class_names(path, SVTR_CHARACTER_CLASSES)
        self.session = cpu_session(path)
        self.input_name = self.session.get_inputs()[0].name
        self.name = _model_name(path)
        self._lock = Lock()

    @staticmethod
    def _preprocess(image: Image.Image) -> np.ndarray:
        rgb = image.convert("RGB")
        ratio = min(4, max(1, int(round(rgb.width / max(1, rgb.height)))))
        width, height = SVTR_BASE_SHAPES[ratio - 1]
        resized = rgb.resize((width, height), Image.Resampling.BICUBIC)
        array = np.asarray(resized, dtype=np.float32) / 255.0
        return np.ascontiguousarray(((array - 0.5) / 0.5).transpose(2, 0, 1)[None])

    def recognize(self, image: Image.Image, threshold: float = 0.25) -> tuple[str, float, list[CharacterDetection]]:
        with self._lock:
            prediction = np.asarray(self.session.run(None, {self.input_name: self._preprocess(image)})[0], dtype=np.float32)
        if prediction.ndim != 3 or prediction.shape[0] != 1:
            raise ValueError(f"Unsupported SVTR output shape: {tuple(prediction.shape)}")
        row_sums = prediction.sum(axis=2, keepdims=True)
        if np.any(prediction < 0) or not np.allclose(row_sums, 1.0, atol=0.05):
            shifted = prediction - prediction.max(axis=2, keepdims=True)
            prediction = np.exp(shifted) / np.exp(shifted).sum(axis=2, keepdims=True)
        indices = prediction.argmax(axis=2)[0]
        probabilities = prediction.max(axis=2)[0]
        output: list[str] = []
        scores: list[float] = []
        previous = -1
        for index, score in zip(indices, probabilities):
            index = int(index)
            if index != 0 and index != previous and index - 1 < len(self.class_names):
                output.append(self.class_names[index - 1])
                scores.append(float(score))
            previous = index
        text = "".join(output)
        confidence = float(np.mean(scores)) if scores else 0.0
        return text, confidence, []


class YoloPlateClassifier:
    def __init__(self, path: Path, input_size: int) -> None:
        self.path = path
        metadata = _metadata(path)
        self.input_size = int(metadata.get("input_size") or metadata.get("imgsz") or input_size)
        self.net = cv2.dnn.readNetFromONNX(str(path))
        self.class_names = _class_names(path, CLASSIFIER_CLASSES)
        self.name = _model_name(path)
        self._lock = Lock()

    def classify(self, image: Image.Image) -> tuple[str, str, float, str]:
        rgb = np.asarray(image.convert("RGB"))
        blob = cv2.dnn.blobFromImage(rgb, 1 / 255.0, (self.input_size, self.input_size), swapRB=True, crop=True)
        with self._lock:
            self.net.setInput(blob)
            values = np.asarray(self.net.forward(), dtype=np.float32).reshape(-1)
        if values.size != len(self.class_names):
            raise ValueError(f"Classifier output has {values.size} classes; expected {len(self.class_names)}")
        if np.any(values < 0) or not 0.99 <= float(values.sum()) <= 1.01:
            shifted = values - values.max()
            values = np.exp(shifted) / np.exp(shifted).sum()
        class_id = int(np.argmax(values))
        label = self.class_names[class_id]
        plate_type = "two_line" if label.endswith("_two_line") else "one_line"
        color = label.removesuffix("_two_line").removesuffix("_one_line")
        return color, plate_type, float(values[class_id]), label


class AppearancePlateClassifier:
    """RGB plate appearance CNN, exported by training/train_appearance.py."""

    def __init__(self, path: Path, input_size: int = 160) -> None:
        self.path = path
        metadata = _metadata(path)
        self.class_names = metadata["class_names"]
        self.name = _model_name(path)
        self.session = cpu_session(path)
        model_input = self.session.get_inputs()[0]
        self.input_name = model_input.name
        self.height, self.width = model_input.shape[2:]
        if not isinstance(self.height, int) or not isinstance(self.width, int):
            raise ValueError("Appearance model must have a fixed image size")
        self.input_size = self.width
        self._lock = Lock()

    def predict_appearance(self, image: Image.Image) -> dict:
        resized = image.convert("RGB").resize((self.width, self.height), Image.Resampling.BILINEAR)
        array = np.asarray(resized, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
        with self._lock:
            values = np.asarray(self.session.run(None, {self.input_name: array})[0]).reshape(-1)
        if len(values) != len(self.class_names) or not np.isfinite(values).all():
            raise ValueError("Invalid appearance classifier output")
        probabilities = np.exp(values - values.max())
        probabilities /= probabilities.sum()
        index = int(probabilities.argmax())
        label = self.class_names[index]
        layout = "two_line" if label.endswith("_two_line") else "one_line"
        appearance = label.removesuffix("_" + layout)
        background, text_color = appearance.split("_", 1)
        return {"background_color": background, "text_color": text_color,
                "plate_type": layout, "confidence": float(probabilities[index]), "label": label}

    def classify(self, image: Image.Image) -> tuple[str, str, float, str]:
        prediction = self.predict_appearance(image)
        return prediction["background_color"], prediction["plate_type"], prediction["confidence"], prediction["label"]


class MultiTaskPlateClassifier:
    """Independent color/layout heads fine tuned on grouped real plate crops."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.metadata = _metadata(path)
        self.class_names = self.metadata["class_names"]
        self.layouts = self.metadata["layout_names"]
        if self.layouts != ["one_line", "two_line"]:
            raise ValueError("Unsupported layout class order")
        self.name = _model_name(path)
        self.session = cpu_session(path)
        if [item.name for item in self.session.get_inputs()] != ["images", "log_aspect"]:
            raise ValueError("Invalid multitask model inputs")
        self.height, self.width = self.session.get_inputs()[0].shape[2:]
        self.input_size = self.width
        self._lock = Lock()

    def predict_appearance(self, image: Image.Image) -> dict:
        resized = image.convert("RGB").resize((self.width, self.height), Image.Resampling.BILINEAR)
        array = np.asarray(resized, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
        aspect = np.array([[math.log(max(.2, min(8, image.width / max(1, image.height))))]], dtype=np.float32)
        with self._lock:
            outputs = self.session.run(None, {"images": array, "log_aspect": aspect})
        if len(outputs) != 2:
            raise ValueError("Invalid multitask model outputs")
        probabilities = []
        for output, count in zip(outputs, (len(self.class_names), len(self.layouts))):
            values = np.asarray(output).reshape(-1)
            if len(values) != count or not np.isfinite(values).all():
                raise ValueError("Invalid multitask classifier logits")
            exp = np.exp(values - values.max())
            probabilities.append(exp / exp.sum())
        colors, layouts = probabilities
        color_index, layout_index = int(colors.argmax()), int(layouts.argmax())
        label = self.class_names[color_index]
        background, text_color = label.split("_", 1)
        color_confidence = float(colors[color_index])
        layout_confidence = float(layouts[layout_index])
        return {"background_color": background, "text_color": text_color,
                "plate_type": self.layouts[layout_index], "label": label,
                "confidence": min(color_confidence, layout_confidence),
                "color_confidence": color_confidence, "layout_confidence": layout_confidence,
                "color_accepted": label in self.metadata.get("color_supported_classes", [])
                    and color_confidence >= float(self.metadata.get("color_threshold", .90)),
                "layout_accepted": layout_confidence >= float(self.metadata.get("layout_threshold", .85))}

    def classify(self, image: Image.Image) -> tuple[str, str, float, str]:
        prediction = self.predict_appearance(image)
        return prediction["background_color"], prediction["plate_type"], prediction["confidence"], prediction["label"]


def load_plate_classifier(path: Path):
    if _metadata(path).get("architecture") == "plate-appearance-multitask-v2":
        return MultiTaskPlateClassifier(path)
    if _metadata(path).get("architecture") == "plate-appearance-cnn-v1":
        return AppearancePlateClassifier(path)
    return YoloPlateClassifier(path, settings.classifier_input_size)


_character_lock = Lock()
_character_model: YoloCharacterRecognizer | None = None
_character_signature: tuple[str, int, int] | None = None
_character_error = ""
_classifier_lock = Lock()
_classifier_model: YoloPlateClassifier | None = None
_classifier_signature: tuple[str, int, int] | None = None
_classifier_error = ""


def get_character_recognizer() -> tuple[YoloCharacterRecognizer | None, str]:
    global _character_model, _character_signature, _character_error
    path = settings.character_model_path
    signature = _signature(path)
    if signature is None:
        _character_model, _character_signature, _character_error = None, None, ""
        return None, ""
    with _character_lock:
        if _character_signature != signature:
            try:
                metadata = _metadata(path)
                if metadata.get("architecture") == "svtr26_tiny_ctc":
                    _character_model = SvtrSequenceRecognizer(path, settings.character_input_size)
                else:
                    _character_model = YoloCharacterRecognizer(path, settings.character_input_size)
                _character_error = ""
            except Exception as exc:
                _character_model = None
                _character_error = f"YOLO character model could not be loaded: {exc}"
            _character_signature = signature
    return _character_model, _character_error


def get_plate_classifier() -> tuple[YoloPlateClassifier | None, str]:
    global _classifier_model, _classifier_signature, _classifier_error
    path = settings.classifier_model_path
    signature = _signature(path)
    if signature is None:
        _classifier_model, _classifier_signature, _classifier_error = None, None, ""
        return None, ""
    with _classifier_lock:
        if _classifier_signature != signature:
            try:
                _classifier_model = load_plate_classifier(path)
                _classifier_error = ""
            except Exception as exc:
                _classifier_model = None
                _classifier_error = f"YOLO classifier could not be loaded: {exc}"
            _classifier_signature = signature
    return _classifier_model, _classifier_error


def _status(path: Path, model, error: str, fallback: str) -> dict:
    signature = _signature(path)
    modified_at = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat() if signature else None
    return {
        "mode": "onnx" if model else "fallback",
        "model_name": model.name if model else fallback,
        "model_path": str(path),
        "model_exists": path.exists(),
        "model_size_bytes": signature[2] if signature else 0,
        "modified_at": modified_at,
        "error": error,
    }


def character_status() -> dict:
    model, error = get_character_recognizer()
    return _status(settings.character_model_path, model, error, "tesseract-ensemble-v2")


def classifier_status() -> dict:
    model, error = get_plate_classifier()
    result = _status(settings.classifier_model_path, model, error, "opencv-color-shape-v1")
    metadata = _metadata(settings.classifier_model_path)
    result.update({key: metadata[key] for key in ("architecture", "real_counts", "real_test", "production_policy_real_test", "limitations", "training_source") if key in metadata})
    return result


def validate_character_model(path: Path) -> str:
    metadata = _metadata(path)
    if metadata.get("architecture") == "svtr26_tiny_ctc":
        return SvtrSequenceRecognizer(path, settings.character_input_size).name
    return YoloCharacterRecognizer(path, settings.character_input_size).name


def validate_classifier_model(path: Path) -> str:
    model = load_plate_classifier(path)
    model.classify(Image.new("RGB", (200, 100), "white"))
    return model.name

