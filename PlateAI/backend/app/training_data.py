from __future__ import annotations

import io
import hashlib
import json
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from sqlalchemy import select
from sqlalchemy.orm import Session

from .config import settings
from .models import MediaFile, RecognitionJob, RecognitionResult, Source
from .detector_model import CHARACTER_CLASSES, PLATE_CLASS_NAMES, UNIFIED_CLASS_NAMES


REVIEWED_STATUSES = ("confirmed", "corrected", "auto_accepted")
VIETNAM_PLATE_LABEL = re.compile(r"^\d{2}[A-Z]{1,2}\d{4,6}$")


@dataclass
class TrainingSample:
    source_id: str
    source_path: Path
    sha256: str
    width: int
    height: int
    boxes: list[tuple[int, int, int, int]]


def collect_training_samples(db: Session, include_pending: bool = False) -> list[TrainingSample]:
    statuses = REVIEWED_STATUSES + (("pending",) if include_pending else ())
    results = db.scalars(
        select(RecognitionResult)
        .join(RecognitionJob, RecognitionResult.job_id == RecognitionJob.id)
        .join(Source, RecognitionJob.source_id == Source.id)
        .join(MediaFile, Source.media_id == MediaFile.id)
        .where(RecognitionResult.review_status.in_(statuses))
        .order_by(RecognitionResult.created_at.asc())
    ).all()

    grouped: dict[str, dict] = {}
    for result in results:
        media = result.job.source.media
        detection = result.detection
        if media is None or detection is None:
            continue
        if media.media_type == "video":
            path = settings.storage_dir / "frames" / result.job_id / f"frame-{detection.frame_index:08d}.jpg"
            source_id = f"{media.id}-frame-{detection.frame_index}"
            if not path.exists():
                continue
            source_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        elif media.media_type == "image":
            path = Path(media.path)
            source_id = media.id
            source_hash = media.sha256
        else:
            continue
        if not path.exists():
            continue
        # Group by content hash rather than database row so repeated uploads of
        # the same image never leak across train/validation/test splits.
        group = grouped.setdefault(
            source_hash,
            {"source_id": source_id, "source_path": path, "sha256": source_hash, "boxes": set()},
        )
        group["boxes"].add((detection.x, detection.y, detection.width, detection.height))

    samples: list[TrainingSample] = []
    for group in grouped.values():
        try:
            with Image.open(group["source_path"]) as image:
                width, height = image.size
        except (OSError, ValueError):
            continue
        boxes = []
        for x, y, box_width, box_height in sorted(group["boxes"]):
            left = max(0, min(width - 1, x))
            top = max(0, min(height - 1, y))
            right = max(left + 1, min(width, x + box_width))
            bottom = max(top + 1, min(height, y + box_height))
            boxes.append((left, top, right - left, bottom - top))
        if boxes:
            samples.append(
                TrainingSample(
                    group["source_id"],
                    group["source_path"],
                    group["sha256"],
                    width,
                    height,
                    boxes,
                )
            )
    return sorted(samples, key=lambda sample: (sample.sha256, sample.source_id))


def _assign_splits(samples: list[TrainingSample]) -> dict[str, list[TrainingSample]]:
    count = len(samples)
    splits: dict[str, list[TrainingSample]] = {"train": [], "val": [], "test": []}
    if count == 1:
        splits["train"] = samples
        return splits
    if count == 2:
        splits["train"] = samples[:1]
        splits["val"] = samples[1:]
        return splits
    test_count = max(1, round(count * 0.10))
    val_count = max(1, round(count * 0.20))
    if test_count + val_count >= count:
        test_count, val_count = 1, 1
    train_count = count - val_count - test_count
    splits["train"] = samples[:train_count]
    splits["val"] = samples[train_count : train_count + val_count]
    splits["test"] = samples[train_count + val_count :]
    return splits


def build_yolo_dataset(db: Session, include_pending: bool = False) -> tuple[bytes, dict]:
    samples = collect_training_samples(db, include_pending=include_pending)
    if not samples:
        raise ValueError("No reviewed image detections are available for training export")
    splits = _assign_splits(samples)
    manifest = {
        "format": "ultralytics-yolo-detection",
        "class_names": ["license_plate"],
        "include_pending": include_pending,
        "sample_count": len(samples),
        "box_count": sum(len(sample.boxes) for sample in samples),
        "splits": {name: len(items) for name, items in splits.items()},
        "samples": [],
    }
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        dataset_yaml = "\n".join(
            [
                "path: .",
                "train: images/train",
                "val: images/val",
                "test: images/test",
                "names:",
                "  0: license_plate",
                "",
            ]
        )
        archive.writestr("dataset.yaml", dataset_yaml)
        for split, split_samples in splits.items():
            for sample in split_samples:
                source = sample.source_path
                suffix = source.suffix.lower() if source.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"} else ".jpg"
                safe_source_id = sample.source_id.replace("-frame-", "f").replace("-", "")[:8]
                stem = f"{sample.sha256[:16]}-{safe_source_id}"
                image_name = f"{stem}{suffix}"
                label_name = f"{stem}.txt"
                archive.write(source, f"images/{split}/{image_name}")
                lines = []
                for x, y, width, height in sample.boxes:
                    center_x = (x + width / 2) / sample.width
                    center_y = (y + height / 2) / sample.height
                    normalized_width = width / sample.width
                    normalized_height = height / sample.height
                    lines.append(f"0 {center_x:.6f} {center_y:.6f} {normalized_width:.6f} {normalized_height:.6f}")
                archive.writestr(f"labels/{split}/{label_name}", "\n".join(lines) + "\n")
                manifest["samples"].append(
                    {
                        "source_id": sample.source_id,
                        "sha256": sample.sha256,
                        "split": split,
                        "image": image_name,
                        "boxes": len(sample.boxes),
                    }
                )
        archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
    return output.getvalue(), manifest


def _character_boxes(image: Image.Image, expected_count: int) -> list[tuple[int, int, int, int]]:
    """Create conservative weak labels; return nothing when alignment is unsafe."""
    gray = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    height, width = gray.shape
    candidates: list[tuple[int, int, int, int]] = []
    for contour in contours:
        x, y, box_width, box_height = cv2.boundingRect(contour)
        if not (0.015 * width <= box_width <= 0.24 * width):
            continue
        if not (0.20 * height <= box_height <= 0.88 * height):
            continue
        if box_width * box_height < 0.003 * width * height:
            continue
        candidates.append((x, y, box_width, box_height))
    if len(candidates) < expected_count:
        return []
    if len(candidates) > expected_count:
        median_height = float(np.median([item[3] for item in candidates]))
        candidates = sorted(
            candidates,
            key=lambda item: (abs(item[3] - median_height), -(item[2] * item[3])),
        )[:expected_count]
    centers = [y + box_height / 2 for _, y, _, box_height in candidates]
    median_height = float(np.median([item[3] for item in candidates]))
    if max(centers) - min(centers) > median_height * 0.60:
        split = (min(centers) + max(centers)) / 2
        top = sorted((item for item in candidates if item[1] + item[3] / 2 <= split), key=lambda item: item[0])
        bottom = sorted((item for item in candidates if item[1] + item[3] / 2 > split), key=lambda item: item[0])
        candidates = top + bottom
    else:
        candidates.sort(key=lambda item: item[0])
    return candidates if len(candidates) == expected_count else []


def _plate_class_name(color: str, plate_type: str, width: int, height: int) -> str:
    safe_color = color if color in {"white", "yellow", "blue", "red", "unknown"} else "unknown"
    safe_type = plate_type if plate_type in {"one_line", "two_line"} else ("two_line" if width / max(1, height) < 2.6 else "one_line")
    return f"plate_{safe_color}_{safe_type}"


def build_unified_yolo_dataset(db: Session) -> tuple[bytes, dict]:
    """Export one YOLO dataset for plate boxes, characters, color and type."""
    results = db.scalars(
        select(RecognitionResult)
        .where(RecognitionResult.review_status.in_(REVIEWED_STATUSES))
        .order_by(RecognitionResult.created_at.asc())
    ).all()
    grouped: dict[str, dict] = {}
    for result in results:
        detection = result.detection
        media = result.job.source.media if result.job and result.job.source else None
        if detection is None or media is None:
            continue
        if media.media_type == "video":
            source_path = settings.storage_dir / "frames" / result.job_id / f"frame-{detection.frame_index:08d}.jpg"
        elif media.media_type == "image":
            source_path = Path(media.path)
        else:
            continue
        if not source_path.exists():
            continue
        digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
        record = grouped.setdefault(digest, {"sha256": digest, "path": source_path, "results": []})
        record["results"].append(result)
    records = sorted(grouped.values(), key=lambda item: item["sha256"])
    if not records:
        raise ValueError("No reviewed results are available for unified YOLO export")
    total = len(records)
    for index, record in enumerate(records):
        ratio = index / max(1, total)
        record["split"] = "test" if ratio >= 0.90 and total >= 10 else "val" if ratio >= 0.75 and total >= 4 else "train"

    manifest = {
        "format": "plateai-yolo-unified-v1",
        "task": "plate-detection-character-ocr-color-type",
        "class_names": UNIFIED_CLASS_NAMES,
        "source_images": total,
        "plate_boxes": 0,
        "character_boxes": 0,
        "character_crops": 0,
        "red_plates": 0,
        "splits": {"train": 0, "val": 0, "test": 0},
        "samples": [],
    }
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        yaml_lines = ["path: .", "train: images/train", "val: images/val", "test: images/test", "names:"]
        yaml_lines.extend(f"  {index}: {name}" for index, name in enumerate(UNIFIED_CLASS_NAMES))
        archive.writestr("dataset.yaml", "\n".join(yaml_lines) + "\n")
        for record in records:
            split = record["split"]
            source_path = record["path"]
            with Image.open(source_path) as source_image:
                source = source_image.convert("RGB")
                source.load()
            source_width, source_height = source.size
            stem = record["sha256"][:20]
            image_name = f"{stem}.jpg"
            image_buffer = io.BytesIO()
            source.save(image_buffer, format="JPEG", quality=95)
            archive.writestr(f"images/{split}/{image_name}", image_buffer.getvalue())
            lines: list[str] = []
            sample = {"image": image_name, "split": split, "results": []}
            for result in record["results"]:
                detection = result.detection
                if detection is None:
                    continue
                x = max(0, min(source_width - 1, detection.x))
                y = max(0, min(source_height - 1, detection.y))
                width = max(1, min(source_width - x, detection.width))
                height = max(1, min(source_height - y, detection.height))
                plate_class = _plate_class_name(result.plate_color, result.plate_type, width, height)
                plate_class_id = PLATE_CLASS_NAMES.index(plate_class)
                lines.append(
                    f"{plate_class_id} {(x + width / 2) / source_width:.6f} {(y + height / 2) / source_height:.6f} "
                    f"{width / source_width:.6f} {height / source_height:.6f}"
                )
                manifest["plate_boxes"] += 1
                if result.plate_color == "red":
                    manifest["red_plates"] += 1
                text = "".join(char for char in (result.plate_final or "").upper() if char in CHARACTER_CLASSES)
                crop_path = Path(detection.crop_path)
                character_boxes: list[tuple[int, int, int, int]] = []
                crop = None
                if VIETNAM_PLATE_LABEL.fullmatch(text) and crop_path.exists():
                    try:
                        with Image.open(crop_path) as crop_image:
                            crop = crop_image.convert("RGB")
                            crop.load()
                        character_boxes = _character_boxes(crop, len(text))
                    except (OSError, ValueError):
                        crop = None
                        character_boxes = []
                if crop is not None and character_boxes:
                    scale_x = width / max(1, crop.width)
                    scale_y = height / max(1, crop.height)
                    crop_lines = [f"{plate_class_id} 0.500000 0.500000 0.980000 0.980000"]
                    for character, (char_x, char_y, char_width, char_height) in zip(text, character_boxes):
                        class_id = len(PLATE_CLASS_NAMES) + CHARACTER_CLASSES.index(character)
                        source_char_x = x + char_x * scale_x
                        source_char_y = y + char_y * scale_y
                        source_char_width = char_width * scale_x
                        source_char_height = char_height * scale_y
                        lines.append(
                            f"{class_id} {(source_char_x + source_char_width / 2) / source_width:.6f} "
                            f"{(source_char_y + source_char_height / 2) / source_height:.6f} "
                            f"{source_char_width / source_width:.6f} {source_char_height / source_height:.6f}"
                        )
                        crop_lines.append(
                            f"{class_id} {(char_x + char_width / 2) / crop.width:.6f} {(char_y + char_height / 2) / crop.height:.6f} "
                            f"{char_width / crop.width:.6f} {char_height / crop.height:.6f}"
                        )
                    crop_stem = f"{stem}-{result.id.replace('-', '')[:8]}-crop"
                    crop_buffer = io.BytesIO()
                    crop.save(crop_buffer, format="JPEG", quality=95)
                    archive.writestr(f"images/{split}/{crop_stem}.jpg", crop_buffer.getvalue())
                    archive.writestr(f"labels/{split}/{crop_stem}.txt", "\n".join(crop_lines) + "\n")
                    manifest["character_boxes"] += len(character_boxes)
                    manifest["character_crops"] += 1
                sample["results"].append({"result_id": result.id, "plate_class": plate_class, "characters": len(character_boxes)})
            archive.writestr(f"labels/{split}/{stem}.txt", "\n".join(lines) + "\n")
            manifest["splits"][split] += 1
            manifest["samples"].append(sample)
        archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
    return output.getvalue(), manifest


def build_recognition_yolo_dataset(db: Session) -> tuple[bytes, dict]:
    results = db.scalars(
        select(RecognitionResult)
        .where(RecognitionResult.review_status.in_(REVIEWED_STATUSES))
        .order_by(RecognitionResult.created_at.asc())
    ).all()
    grouped_records: dict[str, dict] = {}
    for result in results:
        text = "".join(char for char in result.plate_final.upper() if char in CHARACTER_CLASSES)
        crop_path = Path(result.detection.crop_path) if result.detection else None
        if not VIETNAM_PLATE_LABEL.fullmatch(text) or crop_path is None or not crop_path.exists():
            continue
        try:
            with Image.open(crop_path) as source:
                crop = source.convert("RGB")
                crop.load()
        except (OSError, ValueError):
            continue
        digest = hashlib.sha256(crop_path.read_bytes()).hexdigest()
        # A repeated upload must never leak the same pixels across train/val.
        # Keep only the latest reviewed label for each unique crop hash.
        grouped_records[digest] = {"result": result, "text": text, "path": crop_path, "image": crop, "sha256": digest}
    records = list(grouped_records.values())
    if not records:
        raise ValueError("No reviewed plate crops are available for YOLO OCR/classifier export")
    records.sort(key=lambda item: item["sha256"])
    total = len(records)
    for index, record in enumerate(records):
        ratio = index / max(1, total)
        record["split"] = "test" if ratio >= 0.90 and total >= 10 else "val" if ratio >= 0.75 and total >= 4 else "train"

    manifest = {
        "format": "plateai-yolo-multitask-v1",
        "sample_count": total,
        "character_classes": CHARACTER_CLASSES,
        "character_labeled_samples": 0,
        "character_skipped_samples": 0,
        "classifier_samples": 0,
        "splits": {"train": 0, "val": 0, "test": 0},
        "samples": [],
    }
    labels_csv = ["image,plate,split,color,plate_type"]
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        yaml_lines = ["path: .", "train: images/train", "val: images/val", "test: images/test", "names:"]
        yaml_lines.extend(f"  {index}: {name}" for index, name in enumerate(CHARACTER_CLASSES))
        archive.writestr("characters/dataset.yaml", "\n".join(yaml_lines) + "\n")
        for record in records:
            result = record["result"]
            split = record["split"]
            stem = f"{record['sha256'][:16]}-{result.id.replace('-', '')[:8]}"
            image_name = f"{stem}.jpg"
            buffer = io.BytesIO()
            record["image"].save(buffer, format="JPEG", quality=95)
            image_bytes = buffer.getvalue()
            archive.writestr(f"seed/images/{image_name}", image_bytes)
            color = result.plate_color if result.plate_color in {"white", "yellow", "blue", "red", "unknown"} else "unknown"
            plate_type = result.plate_type if result.plate_type in {"one_line", "two_line"} else "unknown"
            labels_csv.append(f"{image_name},{record['text']},{split},{color},{plate_type}")

            boxes = _character_boxes(record["image"], len(record["text"]))
            if boxes:
                archive.writestr(f"characters/images/{split}/{image_name}", image_bytes)
                width, height = record["image"].size
                lines = []
                for character, (x, y, box_width, box_height) in zip(record["text"], boxes):
                    class_id = CHARACTER_CLASSES.index(character)
                    lines.append(
                        f"{class_id} {(x + box_width / 2) / width:.6f} {(y + box_height / 2) / height:.6f} "
                        f"{box_width / width:.6f} {box_height / height:.6f}"
                    )
                archive.writestr(f"characters/labels/{split}/{stem}.txt", "\n".join(lines) + "\n")
                manifest["character_labeled_samples"] += 1
            else:
                manifest["character_skipped_samples"] += 1

            classifier_label = f"{color}_{plate_type}" if plate_type != "unknown" else f"{color}_one_line"
            archive.writestr(f"classifier/{split}/{classifier_label}/{image_name}", image_bytes)
            manifest["classifier_samples"] += 1
            manifest["splits"][split] += 1
            manifest["samples"].append(
                {"result_id": result.id, "image": image_name, "plate": record["text"], "split": split, "character_boxes": len(boxes)}
            )
        archive.writestr("seed/labels.csv", "\n".join(labels_csv) + "\n")
        archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
    return output.getvalue(), manifest


def training_dataset_summary(db: Session) -> dict:
    reviewed = collect_training_samples(db, include_pending=False)
    with_pending = collect_training_samples(db, include_pending=True)
    reviewed_results = db.scalars(select(RecognitionResult).where(RecognitionResult.review_status.in_(REVIEWED_STATUSES))).all()
    recognition_hashes = {
        hashlib.sha256(Path(result.detection.crop_path).read_bytes()).hexdigest()
        for result in reviewed_results
        if VIETNAM_PLATE_LABEL.fullmatch(result.plate_final or "") and result.detection and Path(result.detection.crop_path).exists()
    }
    red_samples = sum(1 for result in reviewed_results if result.plate_color == "red")
    return {
        "reviewed_samples": len(reviewed),
        "reviewed_boxes": sum(len(sample.boxes) for sample in reviewed),
        "recognition_crops": len(recognition_hashes),
        "red_samples": red_samples,
        "pending_samples": max(0, len(with_pending) - len(reviewed)),
        "eligible_statuses": list(REVIEWED_STATUSES),
    }
