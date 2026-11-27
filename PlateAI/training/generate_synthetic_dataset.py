from __future__ import annotations

import argparse
import json
import random
import string
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont


CHARACTERS = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
COLORS = {
    "white": ((235, 240, 238), (20, 24, 24)),
    "yellow": ((238, 196, 42), (25, 25, 20)),
    "blue": ((36, 93, 166), (245, 247, 245)),
    "red": ((172, 38, 52), (250, 250, 245)),
}


def find_font(configured: str, size: int) -> ImageFont.FreeTypeFont:
    candidates = [
        Path(configured) if configured else None,
        Path(r"C:\Windows\Fonts\arialbd.ttf"),
        Path(r"C:\Windows\Fonts\bahnschrift.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed-Bold.ttf"),
    ]
    for candidate in candidates:
        if candidate and candidate.exists():
            return ImageFont.truetype(str(candidate), size=size)
    raise FileNotFoundError("No suitable TrueType font found; pass --font")


def random_plate(two_line: bool) -> tuple[str, list[str]]:
    province = f"{random.randint(11, 99):02d}"
    letter = random.choice(string.ascii_uppercase)
    if two_line:
        series_digit = str(random.randint(1, 9))
        serial = f"{random.randint(0, 99999):05d}"
        return province + letter + series_digit + serial, [province + letter + series_digit, serial]
    serial = f"{random.randint(0, 99999):05d}"
    return province + letter + serial, [province + letter + serial]


def draw_centered_row(
    image: Image.Image,
    text: str,
    y: int,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int],
) -> list[tuple[str, tuple[int, int, int, int]]]:
    draw = ImageDraw.Draw(image)
    spacing = max(2, font.size // 12)
    widths = [draw.textbbox((0, 0), char, font=font, stroke_width=1)[2] for char in text]
    total = sum(widths) + spacing * (len(text) - 1)
    x = (image.width - total) // 2
    boxes = []
    for char, width in zip(text, widths):
        bbox = draw.textbbox((x, y), char, font=font, stroke_width=1)
        draw.text((x, y), char, font=font, fill=fill, stroke_width=1, stroke_fill=fill)
        boxes.append((char, (bbox[0], bbox[1], bbox[2], bbox[3])))
        x += width + spacing
    return boxes


def create_sample(index: int, output: Path, split: str, font_path: str) -> dict:
    two_line = random.random() < 0.55
    color = random.choice(list(COLORS))
    background, foreground = COLORS[color]
    width, height = ((440, 150) if not two_line else (300, 260))
    image = Image.new("RGB", (width, height), background)
    draw = ImageDraw.Draw(image)
    border = max(4, width // 80)
    draw.rounded_rectangle((border, border, width - border, height - border), radius=12, outline=foreground, width=border)
    plate, rows = random_plate(two_line)
    boxes: list[tuple[str, tuple[int, int, int, int]]] = []
    if two_line:
        font = find_font(font_path, 82)
        boxes.extend(draw_centered_row(image, rows[0], 22, font, foreground))
        boxes.extend(draw_centered_row(image, rows[1], 125, font, foreground))
    else:
        font = find_font(font_path, 76)
        boxes.extend(draw_centered_row(image, rows[0], 34, font, foreground))

    image = ImageEnhance.Brightness(image).enhance(random.uniform(0.82, 1.15))
    image = ImageEnhance.Contrast(image).enhance(random.uniform(0.85, 1.18))
    if random.random() < 0.45:
        image = image.filter(ImageFilter.GaussianBlur(random.uniform(0.15, 0.75)))
    stem = f"synthetic-{index:06d}"
    character_image = output / "characters" / "images" / split / f"{stem}.jpg"
    character_label = output / "characters" / "labels" / split / f"{stem}.txt"
    classifier_label = f"{color}_{'two_line' if two_line else 'one_line'}"
    classifier_image = output / "classifier" / split / classifier_label / f"{stem}.jpg"
    character_image.parent.mkdir(parents=True, exist_ok=True)
    character_label.parent.mkdir(parents=True, exist_ok=True)
    classifier_image.parent.mkdir(parents=True, exist_ok=True)
    image.save(character_image, quality=random.randint(80, 96))
    image.save(classifier_image, quality=random.randint(80, 96))
    lines = []
    for character, (left, top, right, bottom) in boxes:
        left, top = max(0, left), max(0, top)
        right, bottom = min(width, right), min(height, bottom)
        box_width, box_height = right - left, bottom - top
        lines.append(
            f"{CHARACTERS.index(character)} {(left + box_width / 2) / width:.6f} "
            f"{(top + box_height / 2) / height:.6f} {box_width / width:.6f} {box_height / height:.6f}"
        )
    character_label.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"image": character_image.name, "plate": plate, "split": split, "class": classifier_label}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic Vietnamese-style plates for YOLO OCR bootstrap training.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=5000)
    parser.add_argument("--font", default="")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    random.seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    for index in range(args.count):
        selector = index / max(1, args.count)
        split = "test" if selector >= 0.95 else "val" if selector >= 0.80 else "train"
        records.append(create_sample(index, args.output, split, args.font))
    yaml = ["path: .", "train: images/train", "val: images/val", "test: images/test", "names:"]
    yaml.extend(f"  {index}: {name}" for index, name in enumerate(CHARACTERS))
    (args.output / "characters" / "dataset.yaml").write_text("\n".join(yaml) + "\n", encoding="utf-8")
    (args.output / "synthetic-manifest.json").write_text(
        json.dumps({"count": len(records), "seed": args.seed, "samples": records}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({"output": str(args.output.resolve()), "count": len(records)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
