from __future__ import annotations

import hashlib
import io
import json
import re
import shutil
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO

from sqlalchemy import select
from sqlalchemy.orm import Session
from PIL import Image

from .ai_pipeline import PipelineItem, VIETNAM_PLATE, cv2, normalize_plate, run_pipeline, run_pipeline_image
from .config import settings
from .plate_categories import analyse_plate_colors, usage_group
from .models import (
    AuditLog,
    Detection,
    MediaFile,
    ModelConfig,
    RecognitionJob,
    RecognitionResult,
    Source,
    utcnow,
)


SAFE_FILENAME = re.compile(r"[^A-Za-z0-9._-]")


def backfill_plate_classification(db: Session) -> None:
    results = db.scalars(select(RecognitionResult).where(RecognitionResult.classification_json == "{}")).all()
    updated = 0
    for result in results:
        try:
            with Image.open(result.detection.crop_path) as crop:
                evidence = analyse_plate_colors(crop, result.plate_final)
        except (OSError, ValueError):
            continue
        result.classification_json = json.dumps(evidence, ensure_ascii=False)
        if result.review_status != "corrected":
            result.plate_color = evidence["background_color"]
            result.classifier_confidence = evidence["color_confidence"]
        result.row_version += 1
        updated += 1
    if updated:
        audit(db, "classification.upgraded", "recognition_result", "batch", None,
              {"updated": updated, "method": "pixel-color-populations-v2+plate-code"})
        db.commit()


def active_config(db: Session) -> ModelConfig:
    config = db.scalar(select(ModelConfig).where(ModelConfig.is_active.is_(True)).order_by(ModelConfig.created_at.desc()))
    if config is None:
        config = ModelConfig(name="baseline-v1", detector_threshold=0.55, ocr_threshold=0.60, review_threshold=0.75)
        db.add(config)
        db.commit()
        db.refresh(config)
    return config


def save_upload(db: Session, stream: BinaryIO, original_name: str, mime_type: str, media_type: str) -> tuple[MediaFile, Path]:
    extension = Path(original_name).suffix.lower()
    if media_type == "image" and extension not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
        raise ValueError("Unsupported image extension")
    if media_type == "video" and extension not in {".mp4", ".avi", ".mov", ".mkv", ".webm"}:
        raise ValueError("Unsupported video extension")

    upload_dir = settings.storage_dir / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    content = bytearray()
    while chunk := stream.read(1024 * 1024):
        content.extend(chunk)
        digest.update(chunk)
        if len(content) > settings.max_upload_bytes:
            raise ValueError(f"Upload exceeds {settings.max_upload_mb} MB")
    if not content:
        raise ValueError("Uploaded file is empty")
    sha256 = digest.hexdigest()
    existing = db.scalar(
        select(MediaFile).where(
            MediaFile.sha256 == sha256,
            MediaFile.media_type == media_type,
        )
    )
    if existing is not None:
        existing_path = Path(existing.path)
        if not existing_path.exists():
            existing_path.parent.mkdir(parents=True, exist_ok=True)
            existing_path.write_bytes(content)
        return existing, existing_path

    safe_stem = SAFE_FILENAME.sub("_", Path(original_name).stem)[:80] or "upload"
    stored_name = f"{sha256[:16]}-{safe_stem}{extension}"
    path = upload_dir / stored_name
    if not path.exists():
        path.write_bytes(content)
    media = MediaFile(
        original_name=original_name,
        stored_name=stored_name,
        media_type=media_type,
        mime_type=mime_type or "application/octet-stream",
        sha256=sha256,
        size_bytes=len(content),
        path=str(path),
    )
    return media, path


def audit(db: Session, action: str, entity_type: str, entity_id: str, user_id: str | None, details: dict, correlation_id: str | None = None) -> None:
    db.add(
        AuditLog(
            user_id=user_id,
            action=action,
            entity_type=entity_type,
            entity_id=entity_id,
            details_json=json.dumps(details, ensure_ascii=False),
            correlation_id=correlation_id,
        )
    )


def create_media_job(db: Session, media: MediaFile, user_id: str, kind: str, camera_id: str | None = None) -> RecognitionJob:
    db.add(media)
    db.flush()
    source = Source(kind=kind, media_id=media.id, camera_id=camera_id, created_by=user_id)
    db.add(source)
    db.flush()
    config = active_config(db)
    job = RecognitionJob(source_id=source.id, config_id=config.id, created_by=user_id)
    db.add(job)
    db.flush()
    audit(db, "job.created", "recognition_job", job.id, user_id, {"source_kind": kind}, job.correlation_id)
    db.commit()
    db.refresh(job)
    return job


def create_image_job(db: Session, media: MediaFile, user_id: str) -> RecognitionJob:
    return create_media_job(db, media, user_id, "image")


def candidate_rank(item: PipelineItem) -> tuple[bool, float, float, float]:
    """Use the same combined confidence as automatic verification."""
    valid = bool(VIETNAM_PLATE.fullmatch(item.plate_normalized))
    detector = item.detector_confidence
    ocr = item.ocr_confidence
    return (valid, min(detector, ocr), ocr, detector) if valid else (False, detector, ocr, detector)


def _save_winner(db: Session, job: RecognitionJob, item: PipelineItem, frame_index: int) -> list[RecognitionResult]:
    crop_path = settings.storage_dir / "crops" / job.id / "crop-1.jpg"
    crop_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(item.crop_path, crop_path)
    item.crop_path = str(crop_path)
    return _store_pipeline_items(db, job, [item], frame_index)


def _store_pipeline_items(db: Session, job: RecognitionJob, items, frame_index: int) -> list[RecognitionResult]:
    config = job.config or active_config(db)
    results: list[RecognitionResult] = []
    for item in items:
        valid_plate = item.plate_normalized if VIETNAM_PLATE.fullmatch(item.plate_normalized) else ""
        if item.plate_normalized and not valid_plate:
            item.warnings.append("OCR text was rejected because it does not match a Vietnamese plate layout")
        x, y, width, height = item.bbox
        detection = Detection(
            job_id=job.id,
            frame_index=frame_index,
            x=x,
            y=y,
            width=width,
            height=height,
            detector_confidence=item.detector_confidence,
            crop_path=item.crop_path,
        )
        db.add(detection)
        db.flush()
        confidence = min(item.detector_confidence, item.ocr_confidence) if valid_plate else 0.0
        accepted = valid_plate and confidence >= config.review_threshold and not item.classification.get("needs_review", False)
        status = "auto_accepted" if accepted else "pending"
        result = RecognitionResult(
            job_id=job.id,
            detection_id=detection.id,
            plate_ai_raw=item.plate_raw,
            plate_ai_normalized=item.plate_normalized,
            plate_final=valid_plate,
            ocr_confidence=item.ocr_confidence,
            plate_color=item.plate_color,
            plate_type=item.plate_type,
            classifier_confidence=item.classifier_confidence,
            classification_json=json.dumps(item.classification, ensure_ascii=False),
            review_status=status,
            detector_model=item.detector_model,
            ocr_model=item.ocr_model,
            processing_ms=item.processing_ms,
            warnings_json=json.dumps(item.warnings, ensure_ascii=False),
        )
        db.add(result)
        results.append(result)
    return results


def process_image_job(db: Session, job: RecognitionJob) -> list[RecognitionResult]:
    job.status = "running"
    job.current_stage = "detecting"
    job.progress = 10
    job.started_at = utcnow()
    db.commit()
    try:
        source = db.get(Source, job.source_id)
        if source is None or source.media is None:
            raise ValueError("Job source is missing")
        config = job.config or active_config(db)
        with TemporaryDirectory(prefix="plateai-image-") as temporary:
            items = run_pipeline(Path(source.media.path), Path(temporary), config.detector_threshold)
            best = max(items, key=candidate_rank, default=None)
            results = _save_winner(db, job, best, 0) if best else []
        job.status = "completed"
        job.current_stage = "completed"
        job.progress = 100
        job.completed_at = utcnow()
        audit(db, "job.completed", "recognition_job", job.id, job.created_by, {"result_count": len(results)}, job.correlation_id)
        db.commit()
        for result in results:
            db.refresh(result)
        return results
    except Exception as exc:
        db.rollback()
        job.status = "failed"
        job.current_stage = "failed"
        job.error_message = str(exc)[:2000]
        job.completed_at = utcnow()
        audit(db, "job.failed", "recognition_job", job.id, job.created_by, {"error": str(exc)[:500]}, job.correlation_id)
        db.commit()
        raise


def process_video_job(db: Session, job: RecognitionJob, sample_every_n_frames: int, max_sampled_frames: int = 60) -> list[RecognitionResult]:
    if cv2 is None:
        raise ValueError("OpenCV is required for video processing")
    job.status = "running"
    job.current_stage = "decoding_video"
    job.progress = 1
    job.started_at = utcnow()
    db.commit()
    capture = None
    temporary = TemporaryDirectory(prefix="plateai-video-")
    try:
        source = db.get(Source, job.source_id)
        if source is None or source.media is None:
            raise ValueError("Video source is missing")
        config = job.config or active_config(db)
        capture = cv2.VideoCapture(source.media.path)
        if not capture.isOpened():
            raise ValueError("Video cannot be decoded")
        total_frames = max(1, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        workspace = Path(temporary.name)
        winning_frame = workspace / "winner.jpg"
        winning_crop = workspace / "winner-crop.jpg"
        results: list[RecognitionResult] = []
        best_item: PipelineItem | None = None
        best_index = 0
        best_sharpness = 0.0
        frame_index = 0
        sampled = 0
        blurred_skipped = 0
        ocr_cache: dict = {}
        last_progress = -1
        # Spread the inference budget over the complete file, rather than
        # exhausting it at the beginning of a long video.
        effective_stride = max(1, sample_every_n_frames, math.ceil(total_frames / max_sampled_frames))
        while sampled < max_sampled_frames:
            # grab() advances the decoder without allocating/converting a
            # full output array for frames outside the inference schedule.
            if frame_index % effective_stride and hasattr(capture, "grab"):
                if not capture.grab():
                    break
                frame_index += 1
                continue
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index % effective_stride == 0:
                sampled += 1
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                if sharpness < 35.0:
                    blurred_skipped += 1
                    job.current_stage = "skipping_blurred_frames"
                    job.progress = min(99, int((frame_index + 1) / total_frames * 100))
                    if job.progress >= last_progress + 5:
                        db.commit()
                        last_progress = job.progress
                    frame_index += 1
                    continue
                image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                items = run_pipeline_image(image, workspace / "crops", config.detector_threshold, ocr_cache)
                candidate = max(items, key=candidate_rank, default=None)
                if candidate and (
                    best_item is None
                    or (*candidate_rank(candidate), sharpness) > (*candidate_rank(best_item), best_sharpness)
                ):
                    image.save(winning_frame, quality=94)
                    shutil.copyfile(candidate.crop_path, winning_crop)
                    best_item, best_index, best_sharpness = candidate, frame_index, sharpness
                job.current_stage = "recognizing_video"
                job.progress = min(99, int((frame_index + 1) / total_frames * 100))
                if job.progress >= last_progress + 5:
                    db.commit()
                    last_progress = job.progress
            frame_index += 1
        if best_item is not None:
            evidence = settings.storage_dir / "frames" / job.id / f"frame-{best_index:08d}.jpg"
            evidence.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(winning_frame, evidence)
            best_item.crop_path = str(winning_crop)
            results = _save_winner(db, job, best_item, best_index)
        job.status = "completed"
        job.current_stage = "completed"
        job.progress = 100
        job.completed_at = utcnow()
        audit(
            db,
            "job.completed",
            "recognition_job",
            job.id,
            job.created_by,
            {
                "result_count": len(results),
                "sampled_frames": sampled,
                "blurred_frames_skipped": blurred_skipped,
                "requested_stride": sample_every_n_frames,
                "effective_stride": effective_stride,
            },
            job.correlation_id,
        )
        db.commit()
        for result in results:
            db.refresh(result)
        return results
    except Exception as exc:
        db.rollback()
        job.status = "failed"
        job.current_stage = "failed"
        job.error_message = str(exc)[:2000]
        job.completed_at = utcnow()
        audit(db, "job.failed", "recognition_job", job.id, job.created_by, {"error": str(exc)[:500]}, job.correlation_id)
        db.commit()
        raise
    finally:
        if capture is not None:
            capture.release()
        temporary.cleanup()


def process_camera_burst(db: Session, frames: list[BinaryIO], user_id: str) -> list[RecognitionResult]:
    config = active_config(db)
    with TemporaryDirectory(prefix="plateai-camera-") as temporary:
        workspace = Path(temporary)
        best_item = None
        best_frame = None
        for index, stream in enumerate(frames):
            content = stream.read(settings.max_upload_bytes + 1)
            if len(content) > settings.max_upload_bytes:
                raise ValueError(f"Camera frame exceeds {settings.max_upload_mb} MB")
            frame = workspace / f"frame-{index}.jpg"
            frame.write_bytes(content)
            items = run_pipeline(frame, workspace / f"crops-{index}", config.detector_threshold)
            candidate = max(items, key=candidate_rank, default=None)
            if candidate and (best_item is None or candidate_rank(candidate) > candidate_rank(best_item)):
                best_item, best_frame = candidate, frame
        if best_item is None:
            return []
        with best_frame.open("rb") as stream:
            media, _ = save_upload(db, stream, f"webcam-{utcnow():%Y%m%d-%H%M%S}.jpg", "image/jpeg", "image")
        job = create_media_job(db, media, user_id, "camera")
        results = _save_winner(db, job, best_item, 0)
        job.status = job.current_stage = "completed"
        job.progress = 100
        job.started_at = job.created_at
        job.completed_at = utcnow()
        audit(db, "job.completed", "recognition_job", job.id, user_id, {"result_count": 1, "sampled_frames": len(frames)}, job.correlation_id)
        db.commit()
        return results


def capture_camera_frame(db: Session, camera, user_id: str) -> tuple[RecognitionJob, list[RecognitionResult]]:
    if cv2 is None:
        raise ValueError("OpenCV is required for camera capture")
    capture = cv2.VideoCapture(camera.stream_url)
    try:
        if not capture.isOpened():
            raise ValueError("Camera stream is unavailable")
        ok, frame = capture.read()
        if not ok:
            raise ValueError("Camera did not return a frame")
        ok, encoded = cv2.imencode(".jpg", frame)
        if not ok:
            raise ValueError("Camera frame could not be encoded")
        media, _ = save_upload(db, io.BytesIO(encoded.tobytes()), f"{camera.code}-snapshot.jpg", "image/jpeg", "image")
        job = create_media_job(db, media, user_id, "camera", camera.id)
        results = process_image_job(db, job)
        camera.status = "online"
        db.commit()
        return job, results
    finally:
        capture.release()


def serialize_result(result: RecognitionResult) -> dict:
    detection = result.detection
    job = result.job
    source = job.source
    media = source.media
    if media and media.media_type == "video":
        frame_path = settings.storage_dir / "frames" / job.id / f"frame-{detection.frame_index:08d}.jpg"
        source_url = f"/storage/{frame_path.relative_to(settings.storage_dir).as_posix()}" if frame_path.exists() else None
        source_name = f"{media.original_name} · frame {detection.frame_index}"
    else:
        source_url = f"/storage/{Path(media.path).relative_to(settings.storage_dir).as_posix()}" if media else None
        source_name = media.original_name if media else (source.camera.name if source.camera else "unknown")
    return {
        "id": result.id,
        "job_id": result.job_id,
        "plate_ai_raw": result.plate_ai_raw,
        "plate_ai_normalized": result.plate_ai_normalized,
        "plate_final": result.plate_final,
        "ocr_confidence": result.ocr_confidence,
        "detector_confidence": detection.detector_confidence,
        "classifier_confidence": result.classifier_confidence,
        "classification": {
            **json.loads(result.classification_json or "{}"),
            **usage_group(result.plate_color, json.loads(result.classification_json or "{}").get("text_color", "unknown"), result.plate_final),
        },
        "plate_color": result.plate_color,
        "plate_type": result.plate_type,
        "review_status": result.review_status,
        "bbox": {"x": detection.x, "y": detection.y, "width": detection.width, "height": detection.height},
        "crop_url": f"/storage/{Path(detection.crop_path).relative_to(settings.storage_dir).as_posix()}",
        "source_url": source_url,
        "source_name": source_name,
        "source_kind": source.kind,
        "frame_index": detection.frame_index,
        "detector_model": result.detector_model,
        "ocr_model": result.ocr_model,
        "processing_ms": result.processing_ms,
        "warnings": json.loads(result.warnings_json or "[]"),
        "row_version": result.row_version,
        "created_at": result.created_at.isoformat(),
    }


def normalized_revision(value: str) -> str:
    result = normalize_plate(value)
    if not 3 <= len(result) <= 12:
        raise ValueError("Normalized plate must contain 3 to 12 letters or digits")
    return result

