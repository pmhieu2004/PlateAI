import numpy as np

from backend.app.detector_model import OnnxPlateDetector
from backend.app.yolo_models import CharacterDetection, order_character_detections


def test_ultralytics_output_is_transposed_to_prediction_rows():
    output = np.zeros((1, 5, 8400), dtype=np.float32)
    rows = OnnxPlateDetector._prediction_rows(output)
    assert rows.shape == (8400, 5)


def test_single_class_prediction_score_is_parsed():
    parsed = OnnxPlateDetector._parse_row(np.array([320, 320, 100, 50, 0.87], dtype=np.float32))
    assert parsed is not None
    assert parsed[:4] == (320.0, 320.0, 100.0, 50.0)
    assert abs(parsed[4] - 0.87) < 1e-6


def test_character_detections_are_ordered_by_plate_rows():
    detections = [
        CharacterDetection(50, 60, 10, 20, 0.9, "2"),
        CharacterDetection(10, 10, 10, 20, 0.9, "2"),
        CharacterDetection(30, 10, 10, 20, 0.9, "9"),
        CharacterDetection(10, 60, 10, 20, 0.9, "1"),
    ]
    ordered = order_character_detections(detections)
    assert "".join(item.character for item in ordered) == "2912"
