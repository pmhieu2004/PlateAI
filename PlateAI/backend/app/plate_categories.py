"""Visual colour evidence and Vietnamese plate usage groups."""
from __future__ import annotations

import re

import numpy as np
from PIL import Image


GROUPS = {
    "government": "Cơ quan Đảng, Nhà nước, tổ chức chính trị-xã hội, đơn vị sự nghiệp công lập",
    "military": "Xe quân sự",
    "commercial": "Xe kinh doanh vận tải",
    "domestic": "Tổ chức, cá nhân trong nước",
    "diplomatic": "Cơ quan đại diện ngoại giao, lãnh sự và nhân viên ngoại giao",
    "international": "Tổ chức quốc tế và nhân viên mang chứng minh thư ngoại giao",
    "foreign_service": "Nhân viên hành chính, kỹ thuật mang chứng minh thư công vụ",
    "foreign": "Tổ chức, văn phòng đại diện, cá nhân nước ngoài",
    "unknown": "Chưa đủ bằng chứng để phân loại",
}


def usage_group(background: str, text_color: str, plate: str) -> dict:
    compact = re.sub(r"[^A-Z0-9]", "", plate.upper())
    foreign = re.fullmatch(r"\d{2,5}(NG|QT|CV|NN)\d{2,5}", compact)
    code = foreign.group(1) if foreign else ""
    category = "unknown"
    if background == "white" and code:
        category = {"NG": "diplomatic", "QT": "international", "CV": "foreign_service", "NN": "foreign"}[code]
    elif background == "blue" and text_color == "white":
        category = "government"
    elif background == "red" and text_color == "white":
        category = "military"
    elif background == "yellow" and text_color == "black":
        category = "commercial"
    elif background == "white" and text_color == "black":
        # An unreadable/special registration must not silently become domestic.
        if re.fullmatch(r"\d{2}[A-Z]{1,2}\d{4,6}", compact) and not re.search(r"NG|QT|CV|NN", compact):
            category = "domestic"
    expected_text = "red_black" if code in {"NG", "QT"} else "black" if code else {
        "blue": "white", "red": "white", "white": "black", "yellow": "black"
    }.get(background, "unknown")
    conflict = text_color != "unknown" and expected_text != "unknown" and text_color != expected_text
    return {
        "category": category,
        "category_label": GROUPS[category],
        "special_code": code,
        "expected_text_color": expected_text,
        "needs_review": category == "unknown" or conflict,
    }


def analyse_plate_colors(crop: Image.Image, plate: str) -> dict:
    # Ignore the crop border and use pixel populations instead of the mean:
    # dark glyphs, reflections and a tinted camera should not turn white blue.
    image = crop.convert("RGB")
    margin_x, margin_y = max(1, image.width // 15), max(1, image.height // 12)
    image = image.crop((margin_x, margin_y, image.width - margin_x, image.height - margin_y))
    rgb = np.asarray(image.resize((180, 90)), dtype=np.float32) / 255
    high, low = rgb.max(axis=2), rgb.min(axis=2)
    saturation = (high - low) / np.maximum(high, .001)
    red, green, blue = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    colored = (saturation > .42) & (high > .20)
    masks = {
        "blue": colored & (blue > red * 1.3) & (blue > green * 1.08),
        "red": colored & (red > green * 1.45) & (red > blue * 1.4),
        "yellow": colored & (red > .35) & (green > .30) & (blue < np.minimum(red, green) * .70),
        "white": (saturation < .34) & (high > .50),
    }
    fractions = {name: float(mask.mean()) for name, mask in masks.items()}
    background = max(fractions, key=fractions.get)
    coverage = fractions[background]
    if coverage < .27:
        background = "unknown"
    dark = float(((high < .42) & (saturation < .65)).mean())
    light = fractions["white"]
    text_color = "unknown"
    if background in {"blue", "red"} and light > .025:
        text_color = "white"
    elif background in {"white", "yellow"} and dark > .025:
        text_color = "black"
        if background == "white" and fractions["red"] > .012:
            text_color = "red_black"
    classification = usage_group(background, text_color, plate)
    classification.update(
        background_color=background,
        text_color=text_color,
        color_confidence=round(min(.95, .40 + coverage * .60) if background != "unknown" else 0, 4),
        method="pixel-color-populations-v2+plate-code",
    )
    return classification
