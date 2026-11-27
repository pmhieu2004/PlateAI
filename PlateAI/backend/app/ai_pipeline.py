from __future__ import annotations

import re
import hashlib
import shutil
import time
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from .config import settings
from .detector_model import get_detector
from .yolo_models import get_character_recognizer, get_plate_classifier
from .plate_categories import analyse_plate_colors, usage_group

try:
    import cv2  # type: ignore
    cv2.setNumThreads(2)
except ImportError:  # pragma: no cover - optional runtime dependency
    cv2 = None

try:
    import pytesseract  # type: ignore
except ImportError:  # pragma: no cover - optional runtime dependency
    pytesseract = None


ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP", "BMP"}
PLATE_CHARS = re.compile(r"[^A-Z0-9]")
VIETNAM_PLATE = re.compile(r"^(?:\d{2}[A-Z]{1,2}\d{4,6}|[A-Z]{2}\d{4,6}|\d{2,5}(?:NG|QT|CV|NN)\d{2,5})$")
DIGIT_SUBSTITUTIONS = {
    "O": ("0",),
    "Q": ("0",),
    "D": ("0",),
    "I": ("1",),
    "L": ("1",),
    "Z": ("2",),
    "S": ("5",),
    "G": ("6",),
    "T": ("7",),
    "B": ("8",),
}
LETTER_SUBSTITUTIONS = {
    "0": ("D", "O"),
    "1": ("I",),
    "2": ("Z",),
    "5": ("S",),
    "6": ("G",),
    "7": ("T",),
    "8": ("B",),
}


def normalize_plate(value: str) -> str:
    return PLATE_CHARS.sub("", value.upper().strip())


def normalize_vietnam_plate(value: str) -> tuple[str, int | None]:
    """Normalize OCR confusions only when they produce a valid VN plate layout.

    The raw OCR is still retained for traceability.  The returned substitution
    count lets callers lower confidence when an ambiguous O/0, B/8, ... had to
    be repaired instead of silently presenting it as an exact read.
    """
    compact = normalize_plate(value)
    if VIETNAM_PLATE.fullmatch(compact):
        return compact, 0
    if not 7 <= len(compact) <= 10:
        return compact, None

    candidates: list[tuple[int, str]] = []
    for letter_count in (1, 2):
        trailing_digits = len(compact) - 2 - letter_count
        if not 4 <= trailing_digits <= 6:
            continue
        choices: list[tuple[str, ...]] = []
        possible = True
        for index, char in enumerate(compact):
            expects_letter = 2 <= index < 2 + letter_count
            if expects_letter:
                options = (char,) if char.isalpha() else LETTER_SUBSTITUTIONS.get(char, ())
            else:
                options = (char,) if char.isdigit() else DIGIT_SUBSTITUTIONS.get(char, ())
            if not options:
                possible = False
                break
            choices.append(options)
        if not possible:
            continue
        for variant in product(*choices):
            candidate = "".join(variant)
            if VIETNAM_PLATE.fullmatch(candidate) and candidate[:2] != "00":
                changes = sum(left != right for left, right in zip(compact, candidate))
                candidates.append((changes, candidate))
    if not candidates:
        return compact, None
    changes, candidate = min(candidates, key=lambda item: (item[0], item[1]))
    return candidate, changes


def display_plate(value: str) -> str:
    compact = normalize_plate(value)
    if len(compact) >= 7:
        return compact[:3] + "-" + compact[3:]
    return compact


@dataclass
class DetectionCandidate:
    x: int
    y: int
    width: int
    height: int
    confidence: float
    crop: Image.Image
    plate_color: str = "unknown"
    plate_type: str = "unknown"
    classifier_confidence: float = 0.0


@dataclass
class PipelineItem:
    bbox: tuple[int, int, int, int]
    detector_confidence: float
    crop_path: str
    plate_raw: str
    plate_normalized: str
    ocr_confidence: float
    plate_color: str
    plate_type: str
    classifier_confidence: float
    detector_model: str
    ocr_model: str
    processing_ms: int
    warnings: list[str] = field(default_factory=list)
    classification: dict = field(default_factory=dict)


def validate_image(path: Path) -> Image.Image:
    with Image.open(path) as probe:
        probe.verify()
    image = Image.open(path)
    image.load()
    if image.format not in ALLOWED_IMAGE_FORMATS:
        raise ValueError(f"Unsupported image format: {image.format}")
    if image.width < 32 or image.height < 32:
        raise ValueError("Image is too small")
    return image.convert("RGB")


def _opencv_candidates(image: Image.Image, threshold: float) -> list[DetectionCandidate]:
    array = np.asarray(image)
    gray = cv2.cvtColor(array, cv2.COLOR_RGB2GRAY)
    gray = cv2.bilateralFilter(gray, 11, 17, 17)
    edges = cv2.Canny(gray, 30, 200)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    area_total = image.width * image.height
    ranked: list[tuple[float, float, tuple[int, int, int, int]]] = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:80]:
        x, y, width, height = cv2.boundingRect(contour)
        if height == 0:
            continue
        ratio = width / height
        area_ratio = (width * height) / area_total
        # Vietnamese motorcycle plates are commonly close to square (two
        # lines), while car plates are wide. Reject tiny edge fragments that
        # previously outranked the real plate in otherwise clear images.
        if not (1.15 <= ratio <= 6.5 and 0.006 <= area_ratio <= 0.35):
            continue
        perimeter = cv2.arcLength(contour, True)
        polygon = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        rectangularity = min(1.0, cv2.contourArea(contour) / max(1, width * height))
        polygon_score = 1.0 if 4 <= len(polygon) <= 8 else 0.0
        ratio_score = 1.0 if (1.2 <= ratio <= 2.3 or 2.3 < ratio <= 5.8) else 0.5
        shape_score = 0.35 + 0.35 * rectangularity + 0.15 * polygon_score + 0.15 * ratio_score
        confidence = float(max(0.1, min(0.98, shape_score)))
        if confidence < threshold:
            continue
        ranked.append((confidence, area_ratio, (x, y, width, height)))

    # A close-up photo may cut off the physical plate border, leaving no
    # closed rectangular contour. In that case the light plate background is
    # still a large connected component. Add it as a candidate so characters
    # near the image edges are not mistaken for separate plates.
    for bright_threshold in (150, 170, 130):
        _, bright = cv2.threshold(gray, bright_threshold, 255, cv2.THRESH_BINARY)
        component_count, _, stats, _ = cv2.connectedComponentsWithStats(bright, 8)
        if component_count <= 1:
            continue
        x, y, width, height, pixel_area = max(
            (tuple(int(value) for value in stats[index]) for index in range(1, component_count)),
            key=lambda item: item[4],
        )
        if height == 0:
            continue
        ratio = width / height
        bbox_area = width * height
        area_ratio = bbox_area / area_total
        fill_ratio = pixel_area / max(1, bbox_area)
        if not (1.15 <= ratio <= 6.5 and 0.02 <= area_ratio <= 0.98 and fill_ratio >= 0.25):
            continue
        confidence = float(min(0.90, 0.55 + 0.25 * fill_ratio + 0.10 * min(1.0, area_ratio / 0.15)))
        if confidence >= threshold:
            ranked.append((confidence, area_ratio, (x, y, width, height)))

    # RETR_LIST returns both inner and outer borders and can also return
    # character contours inside a plate. Keep only non-overlapping regions,
    # preferring the strongest and largest rectangle.
    ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
    selected: list[tuple[int, int, int, int]] = []
    candidates: list[DetectionCandidate] = []
    for confidence, _, (x, y, width, height) in ranked:
        area = width * height
        nested_or_duplicate = False
        for kept_x, kept_y, kept_width, kept_height in selected:
            intersection_width = max(0, min(x + width, kept_x + kept_width) - max(x, kept_x))
            intersection_height = max(0, min(y + height, kept_y + kept_height) - max(y, kept_y))
            intersection = intersection_width * intersection_height
            kept_area = kept_width * kept_height
            overlap_of_smaller = intersection / max(1, min(area, kept_area))
            if overlap_of_smaller >= 0.80:
                nested_or_duplicate = True
                break
        if nested_or_duplicate:
            continue

        margin_x, margin_y = max(2, int(width * 0.03)), max(2, int(height * 0.05))
        left, top = max(0, x - margin_x), max(0, y - margin_y)
        right, bottom = min(image.width, x + width + margin_x), min(image.height, y + height + margin_y)
        selected.append((x, y, width, height))
        candidates.append(DetectionCandidate(left, top, right - left, bottom - top, confidence, image.crop((left, top, right, bottom))))
        if len(candidates) == 3:
            break
    return candidates


def detect_plates(image: Image.Image, threshold: float) -> tuple[list[DetectionCandidate], list[str], str]:
    warnings: list[str] = []
    trained_detector, detector_error = get_detector()
    if detector_error:
        warnings.append(detector_error)
    if trained_detector is not None:
        try:
            predictions = trained_detector.predict(image, threshold)
            if predictions:
                candidates: list[DetectionCandidate] = []
                for prediction in predictions[:20]:
                    margin_x = max(2, int(prediction.width * 0.03))
                    margin_y = max(2, int(prediction.height * 0.05))
                    left = max(0, prediction.x - margin_x)
                    top = max(0, prediction.y - margin_y)
                    right = min(image.width, prediction.x + prediction.width + margin_x)
                    bottom = min(image.height, prediction.y + prediction.height + margin_y)
                    color, plate_type = trained_detector.plate_attributes(prediction)
                    candidates.append(
                        DetectionCandidate(
                            left,
                            top,
                            right - left,
                            bottom - top,
                            prediction.confidence,
                            image.crop((left, top, right, bottom)),
                            color,
                            plate_type,
                            prediction.confidence if color != "unknown" else 0.0,
                        )
                    )
                return candidates, warnings, trained_detector.name
            warnings.append("Trained detector found no plate; OpenCV fallback was used")
        except Exception as exc:
            warnings.append(f"Trained detector inference failed; OpenCV fallback was used: {exc}")
    if cv2 is not None:
        candidates = _opencv_candidates(image, threshold)
        if candidates:
            return candidates, warnings, "opencv-hybrid-baseline-v3"
        warnings.append("No plate-like rectangle met the configured detector threshold")
    else:
        warnings.append("OpenCV is unavailable; using a low-confidence center crop")

    width = max(32, int(image.width * 0.55))
    height = max(24, int(image.height * 0.22))
    x = max(0, (image.width - width) // 2)
    y = max(0, int(image.height * 0.60) - height // 2)
    fallback = DetectionCandidate(x, y, width, height, 0.10, image.crop((x, y, x + width, y + height)))
    return [fallback], warnings, "fallback-center-crop-v1"


def preprocess_for_ocr(crop: Image.Image) -> Image.Image:
    scale = min(4, max(1, 240 // max(1, crop.height)))
    image = crop.resize((crop.width * scale, crop.height * scale), Image.Resampling.LANCZOS)
    image = ImageOps.grayscale(image)
    image = ImageOps.autocontrast(image)
    image = ImageEnhance.Contrast(image).enhance(1.6)
    return image.filter(ImageFilter.SHARPEN)


def ocr_preprocessing_variants(crop: Image.Image) -> list[Image.Image]:
    """Build complementary views for dark, reflective and low-contrast plates."""
    primary = preprocess_for_ocr(crop)
    variants = [primary]
    if cv2 is None:
        return variants

    scale = min(4, max(1, 240 // max(1, crop.height)))
    resized = crop.resize((crop.width * scale, crop.height * scale), Image.Resampling.LANCZOS)
    rgb = np.asarray(resized)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(gray)
    _, otsu = cv2.threshold(clahe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adaptive = cv2.adaptiveThreshold(
        clahe,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        9,
    )
    # Blue pen and blue plates have much stronger contrast in the red channel.
    # This also remains useful for ordinary black-on-white registrations.
    red_channel = cv2.normalize(rgb[:, :, 0], None, 0, 255, cv2.NORM_MINMAX)
    variants.extend(Image.fromarray(value) for value in (clahe, otsu, adaptive, red_channel))
    return variants


def _tesseract_available() -> bool:
    if pytesseract is None:
        return False
    if settings.tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = settings.tesseract_cmd
        return Path(settings.tesseract_cmd).exists()
    return shutil.which("tesseract") is not None


def _recognize_plate_tesseract(crop: Image.Image) -> tuple[str, float, str, list[str]]:
    warnings: list[str] = []
    if not _tesseract_available():
        warnings.append("OCR engine is not installed; result is left empty instead of fabricating a plate")
        return "", 0.0, "unavailable", warnings
    variants = ocr_preprocessing_variants(crop)
    processed = variants[0]
    crop_ratio = crop.width / max(1, crop.height)
    page_modes = (6,) if crop_ratio < 2.4 else (7,)
    attempts: list[tuple[float, str, float, str, int | None]] = []

    def collect_attempt(image: Image.Image, page_mode: int) -> None:
        data = pytesseract.image_to_data(
            image,
            config=f"--psm {page_mode} -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-.",
            output_type=pytesseract.Output.DICT,
        )
        tokens: list[str] = []
        confidences: list[float] = []
        for text, confidence in zip(data.get("text", []), data.get("conf", [])):
            token = normalize_plate(text)
            try:
                score = float(confidence)
            except (TypeError, ValueError):
                score = -1
            if token:
                tokens.append(token)
                if score >= 0:
                    confidences.append(score / 100.0)
        raw = "".join(tokens)
        compact = normalize_plate(raw)
        normalized, substitutions = normalize_vietnam_plate(raw)
        confidence = sum(confidences) / len(confidences) if confidences else 0.0
        plausibility = confidence
        if 7 <= len(compact) <= 10:
            plausibility += 0.30
        if VIETNAM_PLATE.fullmatch(normalized):
            # Tesseract may return confidence 0 for stylized embossed plate
            # fonts even when the text is structurally exact. Prefer a valid
            # Vietnamese registration layout over high-confidence fragments.
            plausibility += 1.00 - 0.08 * (substitutions or 0)
        attempts.append((plausibility, raw, confidence, normalized, substitutions))

    for page_mode in page_modes:
        collect_attempt(processed, page_mode)

    best = max(attempts, key=lambda item: item[0])
    # Only pay for the additional OCR passes when the normal view is uncertain.
    # Thresholding helps video compression and glare; the red channel helps
    # blue characters without making it the default for real black plates.
    primary_page_mode = page_modes[0]
    if not VIETNAM_PLATE.fullmatch(best[3]) or best[2] < 0.72:
        # Otsu handles compression/glare while the red channel improves blue
        # text.  Restrict the ensemble to these complementary views so video
        # and camera bursts do not multiply Tesseract latency excessively.
        for variant in variants[2::2]:
            collect_attempt(variant, primary_page_mode)

    _, raw, confidence, normalized, substitutions = max(attempts, key=lambda item: item[0])
    if not raw:
        warnings.append("Tesseract could not find plate characters in the selected crop")
    elif VIETNAM_PLATE.fullmatch(normalized) and confidence <= 0:
        confidence = 0.55
        warnings.append("OCR confidence was estimated from a valid Vietnamese plate layout")
    if substitutions:
        confidence *= max(0.55, 1.0 - 0.10 * substitutions)
        warnings.append(f"Normalized {substitutions} ambiguous OCR character(s) to Vietnamese plate layout")
    return raw, float(max(0.0, min(1.0, confidence))), "tesseract-ensemble-v2", warnings


def _read_two_lines(recognizer, crop: Image.Image) -> tuple[str, float]:
    """Read the registration prefix and serial number separately with SVTR."""
    if crop.height < 24 or crop.width / crop.height > 2.15:
        return "", 0.0
    gray = np.asarray(ImageOps.grayscale(crop), dtype=np.float32)
    left, right = round(crop.width * 0.10), round(crop.width * 0.90)
    # Horizontal text edges peak where a row contains glyphs. Find the
    # quieter gap near the middle, with a little padding around each row.
    ink = np.abs(np.diff(gray[:, left:right], axis=1)).mean(axis=1)
    window = max(3, crop.height // 12)
    smooth = np.convolve(ink, np.ones(window) / window, mode="same")
    start, end = round(crop.height * 0.42), round(crop.height * 0.62)
    split = start + int(np.argmin(smooth[start:end]))
    padding = max(2, crop.height // 16)
    top, top_score, _ = recognizer.recognize(crop.crop((0, 0, crop.width, split + padding)))
    bottom, bottom_score, _ = recognizer.recognize(crop.crop((0, split - padding, crop.width, crop.height)))
    top, bottom = normalize_plate(top), normalize_plate(bottom)
    if not re.fullmatch(r"\d{2}[A-Z][A-Z0-9]?", top) or not re.fullmatch(r"\d{4,6}", bottom):
        return "", 0.0
    return top + bottom, min(top_score, bottom_score) * 0.97


def recognize_plate(crop: Image.Image) -> tuple[str, float, str, list[str]]:
    unified_model, unified_error = get_detector()
    unified_warnings = [unified_error] if unified_error else []
    if unified_model is not None and unified_model.is_unified:
        try:
            raw, confidence, detections = unified_model.recognize(crop)
            normalized, substitutions = normalize_vietnam_plate(raw)
            if raw and VIETNAM_PLATE.fullmatch(normalized):
                if substitutions:
                    confidence *= max(0.55, 1.0 - 0.10 * substitutions)
                    unified_warnings.append(f"Unified YOLO normalized {substitutions} ambiguous character(s)")
                unified_warnings.append(f"Unified YOLO detected {len(detections)} ordered character boxes")
                return raw, confidence, unified_model.name, unified_warnings
            unified_warnings.append("Unified YOLO did not produce a valid plate; fallback OCR was used")
        except Exception as exc:
            unified_warnings.append(f"Unified YOLO character inference failed; fallback OCR was used: {exc}")
    recognizer, model_error = get_character_recognizer()
    warnings = unified_warnings + ([model_error] if model_error else [])
    if recognizer is not None:
        try:
            raw, confidence, detections = recognizer.recognize(crop)
            normalized, substitutions = normalize_vietnam_plate(raw)
            if getattr(recognizer, "is_sequence", False) and (
                not VIETNAM_PLATE.fullmatch(normalized) or substitutions or confidence < 0.86
            ):
                split_read, split_score = _read_two_lines(recognizer, crop)
                full_score = confidence * max(0.55, 1.0 - 0.10 * (substitutions or 0))
                if split_read and (not VIETNAM_PLATE.fullmatch(normalized) or split_score > full_score):
                    return split_read, split_score, recognizer.name, ["SVTR selected separate reads for the two plate rows"]
            if raw and VIETNAM_PLATE.fullmatch(normalized):
                if substitutions:
                    confidence *= max(0.55, 1.0 - 0.10 * substitutions)
                    warnings.append(f"YOLO OCR normalized {substitutions} ambiguous character(s)")
                if detections:
                    warnings.append(f"YOLO OCR detected {len(detections)} ordered character boxes")
                else:
                    warnings.append("Sequence OCR recognized the complete plate crop")
                return raw, confidence, recognizer.name, warnings
            warnings.append("YOLO character model did not produce a valid plate; Tesseract fallback was used")
        except Exception as exc:
            warnings.append(f"YOLO character inference failed; Tesseract fallback was used: {exc}")
    raw, confidence, model_name, fallback_warnings = _recognize_plate_tesseract(crop)
    return raw, confidence, model_name, warnings + fallback_warnings


def _classify_plate_heuristic(crop: Image.Image) -> tuple[str, str, float]:
    evidence = analyse_plate_colors(crop, "")
    plate_type = "two_line" if crop.width / max(1, crop.height) < 2.6 else "one_line"
    return evidence["background_color"], plate_type, evidence["color_confidence"]


def classify_plate(crop: Image.Image) -> tuple[str, str, float]:
    classifier, _ = get_plate_classifier()
    if classifier is not None:
        try:
            color, plate_type, confidence, _ = classifier.classify(crop)
            return color, plate_type, confidence
        except Exception:
            pass
    return _classify_plate_heuristic(crop)


def classify_plate_details(crop: Image.Image, plate: str, detector_type: str = "unknown") -> tuple[str, str, float, dict]:
    """One classifier call; accept each learned head on its own evidence."""
    classification = analyse_plate_colors(crop, plate)
    plate_type = detector_type if detector_type in {"one_line", "two_line"} else (
        "two_line" if crop.width / max(1, crop.height) < 2.6 else "one_line")
    classification["layout_method"] = "detector" if detector_type != "unknown" else "aspect-ratio-fallback"
    model, error = get_plate_classifier()
    if model is not None:
        try:
            if hasattr(model, "predict_appearance"):
                prediction = model.predict_appearance(crop)
                classification.update(model_name=model.name,
                    model_color_confidence=prediction.get("color_confidence", prediction["confidence"]),
                    layout_confidence=prediction.get("layout_confidence", prediction["confidence"]))
                if prediction.get("layout_accepted", prediction["confidence"] >= .80):
                    plate_type = prediction["plate_type"]
                    classification["layout_method"] = model.name
                if prediction.get("color_accepted", prediction["confidence"] >= .80):
                    predicted_color = prediction["background_color"]
                    if classification["background_color"] in {"unknown", predicted_color} or classification["color_confidence"] < .60:
                        # Preserve observed red foreign codes when the neural
                        # head supplies only the white background class.
                        text_color = classification["text_color"] if classification["background_color"] == predicted_color and classification["text_color"] != "unknown" else prediction["text_color"]
                        classification.update(usage_group(predicted_color, text_color, plate),
                            background_color=predicted_color, text_color=text_color,
                            color_confidence=prediction.get("color_confidence", prediction["confidence"]), method=model.name)
                    else:
                        classification.update(needs_review=True, model_color_conflict=True)
            else:
                _, learned_layout, _, _ = model.classify(crop)
                plate_type = learned_layout
        except Exception as exc:
            error = f"Classifier fallback: {type(exc).__name__}"
    if error:
        classification["model_error"] = error
    return classification["background_color"], plate_type, classification["color_confidence"], classification


def run_pipeline(image_path: Path, crop_dir: Path, detector_threshold: float = 0.55) -> list[PipelineItem]:
    image = validate_image(image_path)
    return run_pipeline_image(image, crop_dir, detector_threshold)


def run_pipeline_image(image: Image.Image, crop_dir: Path, detector_threshold: float = 0.55, ocr_cache: dict | None = None) -> list[PipelineItem]:
    started = time.perf_counter()
    crop_dir.mkdir(parents=True, exist_ok=True)
    candidates, detector_warnings, detector_model = detect_plates(image, detector_threshold)
    items: list[PipelineItem] = []
    best_joint_confidence = 0.0
    for index, candidate in enumerate(sorted(candidates, key=lambda item: item.confidence, reverse=True)):
        # A lower detector score is an upper bound on combined confidence.
        # Such a crop cannot beat the valid winner already evaluated.
        if best_joint_confidence > candidate.confidence:
            break
        crop_path = crop_dir / f"crop-{index + 1}.jpg"
        candidate.crop.save(crop_path, quality=94)
        # Reuse OCR only for byte-identical detected crops. Nearby or improved
        # crops are still evaluated independently for best-result selection.
        cache_key = (candidate.crop.size, hashlib.sha256(candidate.crop.tobytes()).hexdigest())
        cached = ocr_cache.get(cache_key) if ocr_cache is not None else None
        if cached is None:
            cached = recognize_plate(candidate.crop)
            if ocr_cache is not None:
                if len(ocr_cache) >= 128:
                    ocr_cache.clear()
                ocr_cache[cache_key] = cached
        raw, ocr_confidence, ocr_model, cached_warnings = cached
        ocr_warnings = list(cached_warnings)
        if VIETNAM_PLATE.fullmatch(normalize_vietnam_plate(raw)[0]):
            best_joint_confidence = max(best_joint_confidence, min(candidate.confidence, ocr_confidence))
        color, plate_type, classifier_confidence, classification = classify_plate_details(
            candidate.crop, normalize_vietnam_plate(raw)[0], candidate.plate_type)
        elapsed = int((time.perf_counter() - started) * 1000)
        items.append(
            PipelineItem(
                bbox=(candidate.x, candidate.y, candidate.width, candidate.height),
                detector_confidence=candidate.confidence,
                crop_path=str(crop_path),
                plate_raw=raw,
                plate_normalized=normalize_vietnam_plate(raw)[0],
                ocr_confidence=ocr_confidence,
                plate_color=color,
                plate_type=plate_type,
                classifier_confidence=classifier_confidence,
                detector_model=detector_model,
                ocr_model=ocr_model,
                processing_ms=elapsed,
                warnings=detector_warnings + ocr_warnings,
                classification=classification,
            )
        )
    plausible_items = [item for item in items if VIETNAM_PLATE.fullmatch(item.plate_normalized)]
    return plausible_items or items


def levenshtein(left: str, right: str) -> int:
    left, right = normalize_plate(left), normalize_plate(right)
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]

