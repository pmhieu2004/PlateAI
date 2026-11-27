from PIL import Image, ImageDraw

from backend.app import ai_pipeline


def crop(background, foreground):
    image = Image.new("RGB", (240, 100), background)
    draw = ImageDraw.Draw(image)
    for x in range(25, 210, 25):
        draw.rectangle((x, 30, x + 8, 72), fill=foreground)
    return image


class Classifier:
    name = "test-real-multitask"

    def __init__(self, **overrides):
        self.calls = 0
        self.prediction = dict(background_color="yellow", text_color="black", plate_type="one_line",
                               confidence=.50, color_confidence=.50, layout_confidence=.98,
                               color_accepted=False, layout_accepted=True, label="yellow_black")
        self.prediction.update(overrides)

    def predict_appearance(self, image):
        self.calls += 1
        return self.prediction


def test_layout_head_works_when_color_head_is_uncertain(monkeypatch):
    model = Classifier()
    monkeypatch.setattr(ai_pipeline, "get_plate_classifier", lambda: (model, ""))
    color, layout, confidence, evidence = ai_pipeline.classify_plate_details(crop("#eeeeee", "#181818"), "30A12345")
    assert color == "white"
    assert layout == "one_line"  # Ratio fallback would choose two lines.
    assert evidence["layout_confidence"] == .98
    assert evidence["method"] != model.name
    assert model.calls == 1


def test_unsupported_neural_color_preserves_actual_blue(monkeypatch):
    model = Classifier(background_color="red", text_color="white", color_confidence=.99, color_accepted=False)
    monkeypatch.setattr(ai_pipeline, "get_plate_classifier", lambda: (model, ""))
    color, _, _, evidence = ai_pipeline.classify_plate_details(crop("#164a9b", "#eeeeee"), "80A12345")
    assert color == "blue"
    assert evidence["category"] == "government"


def test_white_background_prediction_preserves_observed_red_foreign_code(monkeypatch):
    model = Classifier(background_color="white", text_color="black", color_confidence=.99, color_accepted=True)
    monkeypatch.setattr(ai_pipeline, "get_plate_classifier", lambda: (model, ""))
    image = crop("#eeeeee", "#181818")
    ImageDraw.Draw(image).rectangle((80, 30, 115, 72), fill="#b71524")
    color, _, _, evidence = ai_pipeline.classify_plate_details(image, "80123NG01")
    assert color == "white"
    assert evidence["text_color"] == "red_black"
    assert evidence["category"] == "diplomatic"
    assert not evidence["needs_review"]


def test_neural_failure_keeps_fallback_available(monkeypatch):
    model = Classifier()
    def fail(image):
        raise ValueError("corrupted output")
    model.predict_appearance = fail
    monkeypatch.setattr(ai_pipeline, "get_plate_classifier", lambda: (model, ""))
    color, layout, _, evidence = ai_pipeline.classify_plate_details(crop("#e8c52b", "#181818"), "30A12345")
    assert (color, layout) == ("yellow", "two_line")
    assert evidence["model_error"] == "Classifier fallback: ValueError"
