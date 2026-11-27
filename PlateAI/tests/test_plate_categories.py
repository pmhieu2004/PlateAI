import pytest
from PIL import Image, ImageDraw

from backend.app.ai_pipeline import VIETNAM_PLATE, normalize_vietnam_plate
from backend.app.plate_categories import analyse_plate_colors, usage_group


def plate_crop(background, foreground):
    image = Image.new("RGB", (240, 120), background)
    draw = ImageDraw.Draw(image)
    for x in range(32, 200, 26):
        draw.rectangle((x, 37, x + 10, 82), fill=foreground)
    return image


@pytest.mark.parametrize("background,foreground,plate,color,text,category", [
    ("#164a9b", "#eeeeee", "80A12345", "blue", "white", "government"),
    ("#ae1028", "#eeeeee", "AB1234", "red", "white", "military"),
    ("#e8c52b", "#181818", "30A12345", "yellow", "black", "commercial"),
    ("#e9eef2", "#181818", "18A12345", "white", "black", "domestic"),
    ("#e9eef2", "#181818", "80123CV01", "white", "black", "foreign_service"),
    ("#e9eef2", "#181818", "80123NN01", "white", "black", "foreign"),
    ("#bed1df", "#181818", "18A12345", "white", "black", "domestic"),
])
def test_color_populations_and_usage(background, foreground, plate, color, text, category):
    classification = analyse_plate_colors(plate_crop(background, foreground), plate)
    assert classification["background_color"] == color
    assert classification["text_color"] == text
    assert classification["category"] == category
    assert not classification["needs_review"]
    assert VIETNAM_PLATE.fullmatch(plate)
    assert normalize_vietnam_plate(plate) == (plate, 0)


@pytest.mark.parametrize("code,category", [("NG", "diplomatic"), ("QT", "international")])
def test_foreign_red_code_does_not_become_red_background(code, category):
    image = plate_crop("#eeeeee", "#141414")
    ImageDraw.Draw(image).rectangle((78, 37, 108, 82), fill="#b71524")
    result = analyse_plate_colors(image, f"80123{code}01")
    assert result["background_color"] == "white"
    assert result["text_color"] == "red_black"
    assert result["special_code"] == code
    assert result["category"] == category
    assert not result["needs_review"]


def test_uncertain_or_conflicting_evidence_requires_review():
    assert usage_group("white", "red_black", "80123CV01")["needs_review"]
    assert usage_group("white", "unknown", "")["category"] == "unknown"
    assert usage_group("blue", "black", "80A12345")["category"] == "unknown"
    assert analyse_plate_colors(Image.new("RGB", (240, 120), "#444444"), "")["needs_review"]
