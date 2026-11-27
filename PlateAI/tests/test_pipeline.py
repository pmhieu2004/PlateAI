from pathlib import Path

from PIL import Image, ImageDraw

from backend.app.ai_pipeline import detect_plates, levenshtein, normalize_plate, normalize_vietnam_plate, recognize_plate, run_pipeline


def test_normalize_plate_and_distance():
    assert normalize_plate("30g-123.45") == "30G12345"
    assert normalize_vietnam_plate("29B-011O1") == ("29B01101", 1)
    assert normalize_vietnam_plate("XMSY4DC") == ("XMSY4DC", None)
    assert levenshtein("30G12345", "30G12346") == 1


def test_pipeline_returns_traceable_candidate(tmp_path: Path):
    image = Image.new("RGB", (800, 450), "#555555")
    draw = ImageDraw.Draw(image)
    draw.rectangle((280, 280, 560, 360), fill="white", outline="black", width=5)
    draw.text((325, 300), "30G12345", fill="black")
    source = tmp_path / "sample.jpg"
    image.save(source)
    items = run_pipeline(source, tmp_path / "crops", detector_threshold=0.1)
    assert items
    assert Path(items[0].crop_path).exists()
    assert 0 <= items[0].detector_confidence <= 1
    assert 0 <= items[0].ocr_confidence <= 1


def test_detector_accepts_two_line_motorcycle_plate(monkeypatch):
    monkeypatch.setattr("backend.app.ai_pipeline.get_detector", lambda: (None, ""))
    image = Image.new("RGB", (474, 296), "#666666")
    draw = ImageDraw.Draw(image)
    draw.rectangle((154, 115, 327, 224), fill="white", outline="black", width=5)
    draw.text((185, 135), "29-B1", fill="black")
    draw.text((175, 180), "555.55", fill="black")

    candidates, warnings, detector = detect_plates(image, threshold=0.55)

    assert not warnings
    assert detector == "opencv-hybrid-baseline-v3"
    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate.width >= 170
    assert candidate.height >= 105
    assert candidate.x <= 154 <= candidate.x + candidate.width
    assert candidate.y <= 115 <= candidate.y + candidate.height


def test_detector_accepts_close_up_plate_with_clipped_border(monkeypatch):
    monkeypatch.setattr("backend.app.ai_pipeline.get_detector", lambda: (None, ""))
    image = Image.new("RGB", (900, 450), "#222222")
    draw = ImageDraw.Draw(image)
    draw.rectangle((60, 0, 899, 449), fill="#d7e7ed")
    draw.text((350, 80), "36A", fill="black")
    draw.text((250, 250), "888.88", fill="black")

    candidates, warnings, detector = detect_plates(image, threshold=0.55)

    assert not warnings
    assert detector == "opencv-hybrid-baseline-v3"
    assert candidates
    assert candidates[0].width >= 800
    assert candidates[0].height >= 420


def test_svtr_can_recover_an_incomplete_two_line_read(monkeypatch):
    class Recognizer:
        is_sequence = True
        name = "sequence-test"

        def recognize(self, image):
            if image.height == 72:
                return "29B155", .72, []
            center = image.getpixel((image.width // 2, image.height // 2))[0]
            return ("29B1" if center < 128 else "55555"), .94, []

    image = Image.new("RGB", (100, 72), "#eeeeee")
    ImageDraw.Draw(image).rectangle((0, 0, 99, 35), fill="#222222")
    monkeypatch.setattr("backend.app.ai_pipeline.get_detector", lambda: (None, ""))
    monkeypatch.setattr("backend.app.ai_pipeline.get_character_recognizer", lambda: (Recognizer(), ""))
    raw, score, model, _ = recognize_plate(image)
    assert raw == "29B155555"
    assert score > .90
    assert model == "sequence-test"


def test_video_ocr_cache_reuses_only_identical_crops(monkeypatch, tmp_path):
    from backend.app import ai_pipeline
    calls = []
    image = Image.new("RGB", (200, 100), "white")
    def detect(source, threshold):
        return [ai_pipeline.DetectionCandidate(0, 0, source.width, source.height, .95, source)], [], "test"
    def recognize(crop):
        calls.append(crop.size)
        return "30A12345", .96, "test", []
    monkeypatch.setattr(ai_pipeline, "detect_plates", detect)
    monkeypatch.setattr(ai_pipeline, "recognize_plate", recognize)
    monkeypatch.setattr(ai_pipeline, "get_plate_classifier", lambda: (None, ""))
    cache = {}
    for _ in range(2):
        ai_pipeline.run_pipeline_image(image, tmp_path, .5, cache)
    assert calls == [(200, 100)]
    # Same byte count and pixels, different layout must receive its own OCR.
    ai_pipeline.run_pipeline_image(Image.new("RGB", (100, 200), "white"), tmp_path, .5, cache)
    assert calls == [(200, 100), (100, 200)]

