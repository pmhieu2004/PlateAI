from __future__ import annotations

import csv
import hashlib
import io
import json
import os
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated
from uuid import uuid4

from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from openpyxl import Workbook
from PIL import Image
from sqlalchemy import func, inspect, or_, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .ai_pipeline import classify_plate_details, levenshtein, normalize_plate
from .config import settings
from .database import Base, SessionLocal, engine, get_db
from .detector_model import UNIFIED_CLASS_NAMES, detector_status, infer_onnx_input_size, validate_onnx_model, validate_unified_onnx_model
from .models import (
    AIModel,
    AuditLog,
    Camera,
    DetectionRevision,
    EvaluationRun,
    ModelConfig,
    RecognitionJob,
    RecognitionResult,
    ResultRevision,
    User,
    utcnow,
)
from .schemas import BBoxRevisionRequest, BulkResultRequest, CameraCreate, ConfigUpdate, EvaluationRequest, LoginRequest, ModelCreate, RevisionRequest, ReviewRequest, UserCreate
from .security import create_access_token, decode_access_token, hash_password, verify_password
from .services import (
    active_config,
    backfill_plate_classification,
    audit,
    capture_camera_frame,
    create_media_job,
    create_image_job,
    normalized_revision,
    process_camera_burst,
    process_image_job,
    process_video_job,
    save_upload,
    serialize_result,
)
from .training_data import build_recognition_yolo_dataset, build_unified_yolo_dataset, build_yolo_dataset, training_dataset_summary
from .yolo_models import (
    CHARACTER_CLASSES,
    CLASSIFIER_CLASSES,
    character_status,
    classifier_status,
    validate_character_model,
    validate_classifier_model,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
WEB_DIR = PROJECT_ROOT / "web"
settings.storage_dir.mkdir(parents=True, exist_ok=True)
WEB_DIR.mkdir(parents=True, exist_ok=True)
security = HTTPBearer(auto_error=False)


def seed_database(db: Session) -> None:
    user = db.scalar(select(User).where(User.username == settings.admin_username))
    if user is None:
        db.add(
            User(
                username=settings.admin_username,
                full_name="System Administrator",
                password_hash=hash_password(settings.admin_password),
                role="admin",
            )
        )
    if db.scalar(select(ModelConfig).limit(1)) is None:
        db.add(ModelConfig(name="baseline-v1", detector_threshold=0.55, ocr_threshold=0.60, review_threshold=0.75))
    if db.scalar(select(AIModel).limit(1)) is None:
        bundled_models = []
        for kind, status_reader in (("detector", detector_status), ("ocr", character_status), ("classifier", classifier_status)):
            runtime = status_reader()
            if runtime["mode"] != "onnx":
                continue
            try:
                metadata = json.loads(Path(runtime["model_path"]).with_suffix(".json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                metadata = {}
            bundled_models.append(AIModel(
                name=str(metadata.get("name") or runtime["model_name"])[:120], kind=kind,
                version=str(metadata.get("version") or "bundled")[:80], provider="bundled-onnx",
                status="active", metadata_json=json.dumps(metadata),
            ))
        db.add_all(
            bundled_models +
            [
                AIModel(name="OpenCV contour baseline", kind="detector", version="1.0", provider="local", status="fallback" if bundled_models else "active"),
                AIModel(name="Tesseract adapter", kind="ocr", version="runtime", provider="local", status="available_if_installed"),
            ]
        )
    db.commit()


def apply_postgres_hardening() -> None:
    if engine.dialect.name != "postgresql":
        return
    script_path = PROJECT_ROOT / "db" / "postgresql_hardening.sql"
    if not script_path.exists():
        return
    statements = [item.strip() for item in script_path.read_text(encoding="utf-8").split("-- statement-break") if item.strip()]
    with engine.begin() as connection:
        for statement in statements:
            # Let SQLAlchemy compile literal percent signs for psycopg's
            # ``pyformat`` paramstyle before sending the PL/pgSQL block.
            connection.execute(text(statement))


@asynccontextmanager
async def lifespan(_: FastAPI):
    if settings.database_url.startswith("sqlite"):
        Path(settings.database_url.removeprefix("sqlite:///" )).parent.mkdir(parents=True, exist_ok=True)
    Base.metadata.create_all(engine)
    with engine.begin() as connection:
        columns = {column["name"] for column in inspect(connection).get_columns("recognition_results")}
        if "classification_json" not in columns:
            connection.execute(text("ALTER TABLE recognition_results ADD COLUMN classification_json TEXT NOT NULL DEFAULT '{}'"))
    apply_postgres_hardening()
    with SessionLocal() as db:
        seed_database(db)
        backfill_plate_classification(db)
    yield


app = FastAPI(title=settings.app_name, version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost", "http://localhost:8000", "http://127.0.0.1:8000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(ValueError)
async def value_error_handler(_: Request, exc: ValueError):
    return JSONResponse(status_code=422, content={"detail": str(exc)})


def current_user(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(security)],
    db: Annotated[Session, Depends(get_db)],
) -> User:
    if credentials is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required")
    try:
        payload = decode_access_token(credentials.credentials)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(exc)) from exc
    user = db.get(User, payload.get("sub"))
    if user is None or not user.is_active:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Account is unavailable")
    return user


def require_admin(user: Annotated[User, Depends(current_user)]) -> User:
    if user.role != "admin":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Administrator permission required")
    return user


def user_json(user: User) -> dict:
    return {"id": user.id, "username": user.username, "full_name": user.full_name, "role": user.role}


def job_json(job: RecognitionJob) -> dict:
    return {
        "id": job.id,
        "correlation_id": job.correlation_id,
        "source_id": job.source_id,
        "status": job.status,
        "current_stage": job.current_stage,
        "progress": job.progress,
        "error_message": job.error_message,
        "created_at": job.created_at.isoformat(),
        "started_at": job.started_at.isoformat() if job.started_at else None,
        "completed_at": job.completed_at.isoformat() if job.completed_at else None,
    }


@app.get("/api/v1/health")
def health() -> dict:
    return {"status": "ok", "service": settings.app_name, "version": "1.0.0"}


@app.post("/api/v1/auth/login")
def login(payload: LoginRequest, db: Annotated[Session, Depends(get_db)]) -> dict:
    user = db.scalar(select(User).where(User.username == payload.username))
    if user is None or not verify_password(payload.password, user.password_hash) or not user.is_active:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid username or password")
    token = create_access_token(user.id, user.role)
    audit(db, "auth.login", "user", user.id, user.id, {})
    db.commit()
    return {"access_token": token, "token_type": "bearer", "user": user_json(user)}


@app.get("/api/v1/auth/me")
def me(user: Annotated[User, Depends(current_user)]) -> dict:
    return user_json(user)


@app.get("/api/v1/users")
def list_users(user: Annotated[User, Depends(require_admin)], db: Annotated[Session, Depends(get_db)]) -> dict:
    users = db.scalars(select(User).order_by(User.created_at.desc())).all()
    return {"items": [user_json(item) | {"is_active": item.is_active, "created_at": item.created_at.isoformat()} for item in users]}


@app.post("/api/v1/users")
def create_user(payload: UserCreate, user: Annotated[User, Depends(require_admin)], db: Annotated[Session, Depends(get_db)]) -> dict:
    account = User(
        username=payload.username,
        full_name=payload.full_name,
        role=payload.role,
        password_hash=hash_password(payload.password),
    )
    db.add(account)
    try:
        db.flush()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(status_code=409, detail="Username already exists") from exc
    audit(db, "user.created", "user", account.id, user.id, {"username": account.username, "role": account.role})
    db.commit()
    db.refresh(account)
    return user_json(account)


@app.post("/api/v1/jobs/images")
def upload_images(
    files: Annotated[list[UploadFile], File(description="One or more image files")],
    user: Annotated[User, Depends(current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> dict:
    if len(files) > 20:
        raise HTTPException(status_code=422, detail="At most 20 images are accepted per request")
    jobs: list[dict] = []
    for upload in files:
        media, _ = save_upload(db, upload.file, upload.filename or "image.jpg", upload.content_type or "application/octet-stream", "image")
        job = create_image_job(db, media, user.id)
        try:
            results = process_image_job(db, job)
            jobs.append({"job": job_json(job), "results": [serialize_result(item) for item in results]})
        except Exception:
            db.refresh(job)
            jobs.append({"job": job_json(job), "results": []})
    return {"items": jobs}


@app.post("/api/v1/jobs/videos")
def upload_video(
    file: Annotated[UploadFile, File(description="Video file")],
    user: Annotated[User, Depends(current_user)],
    db: Annotated[Session, Depends(get_db)],
    sample_every_n_frames: int = Query(10, ge=1, le=300),
    max_sampled_frames: int = Query(60, ge=1, le=3000),
) -> dict:
    media, _ = save_upload(db, file.file, file.filename or "video.mp4", file.content_type or "application/octet-stream", "video")
    job = create_media_job(db, media, user.id, "video")
    try:
        results = process_video_job(db, job, sample_every_n_frames, max_sampled_frames)
    except Exception as exc:
        db.refresh(job)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"job": job_json(job), "results": [serialize_result(item) for item in results]}


@app.post("/api/v1/jobs/camera-burst")
def upload_camera_burst(
    files: Annotated[list[UploadFile], File(description="One burst of up to five webcam frames")],
    user: Annotated[User, Depends(current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> dict:
    if not 1 <= len(files) <= 5:
        raise HTTPException(status_code=422, detail="A burst must contain one to five frames")
    try:
        results = process_camera_burst(db, [upload.file for upload in files], user.id)
    except (ValueError, OSError) as exc:
        db.rollback()
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"results": [serialize_result(item) for item in results]}


@app.get("/api/v1/jobs")
def list_jobs(
    user: Annotated[User, Depends(current_user)],
    db: Annotated[Session, Depends(get_db)],
    limit: int = Query(30, ge=1, le=200),
) -> dict:
    statement = select(RecognitionJob).order_by(RecognitionJob.created_at.desc()).limit(limit)
    if user.role != "admin":
        statement = statement.where(RecognitionJob.created_by == user.id)
    jobs = db.scalars(statement).all()
    return {"items": [job_json(job) for job in jobs]}


@app.get("/api/v1/jobs/{job_id}")
def get_job(job_id: str, user: Annotated[User, Depends(current_user)], db: Annotated[Session, Depends(get_db)]) -> dict:
    job = db.get(RecognitionJob, job_id)
    if job is None or (user.role != "admin" and job.created_by != user.id):
        raise HTTPException(status_code=404, detail="Job not found")
    results = db.scalars(
        select(RecognitionResult).where(
            RecognitionResult.job_id == job.id,
            RecognitionResult.review_status != "deleted",
        )
    ).all()
    return {"job": job_json(job), "results": [serialize_result(item) for item in results]}


@app.get("/api/v1/results")
def list_results(
    user: Annotated[User, Depends(current_user)],
    db: Annotated[Session, Depends(get_db)],
    plate: str = "",
    review_status: str = "",
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> dict:
    filters = [RecognitionResult.review_status != "deleted"]
    if plate:
        term = f"%{normalize_plate(plate)}%"
        filters.append(or_(RecognitionResult.plate_final.like(term), RecognitionResult.plate_ai_normalized.like(term)))
    if review_status:
        filters.append(RecognitionResult.review_status == review_status)
    if user.role != "admin":
        filters.append(RecognitionJob.created_by == user.id)
    statement = select(RecognitionResult).join(RecognitionJob)
    count_statement = select(func.count(RecognitionResult.id)).join(RecognitionJob)
    for condition in filters:
        statement = statement.where(condition)
        count_statement = count_statement.where(condition)
    total = db.scalar(count_statement) or 0
    results = db.scalars(statement.order_by(RecognitionResult.created_at.desc()).offset(offset).limit(limit)).all()
    return {"total": total, "limit": limit, "offset": offset, "items": [serialize_result(item) for item in results]}


@app.get("/api/v1/results/{result_id}")
def get_result(result_id: str, user: Annotated[User, Depends(current_user)], db: Annotated[Session, Depends(get_db)]) -> dict:
    result = db.get(RecognitionResult, result_id)
    if result is None or result.review_status == "deleted" or (user.role != "admin" and result.job.created_by != user.id):
        raise HTTPException(status_code=404, detail="Result not found")
    revisions = db.scalars(select(ResultRevision).where(ResultRevision.result_id == result.id).order_by(ResultRevision.created_at.desc())).all()
    bbox_revisions = db.scalars(
        select(DetectionRevision)
        .where(DetectionRevision.detection_id == result.detection_id)
        .order_by(DetectionRevision.created_at.desc())
    ).all()
    return {
        **serialize_result(result),
        "revisions": [
            {
                "id": item.id,
                "before_plate": item.before_plate,
                "after_plate": item.after_plate,
                "reason": item.reason,
                "created_by": item.created_by,
                "created_at": item.created_at.isoformat(),
            }
            for item in revisions
        ],
        "bbox_revisions": [
            {
                "id": item.id,
                "before": {"x": item.before_x, "y": item.before_y, "width": item.before_width, "height": item.before_height},
                "after": {"x": item.after_x, "y": item.after_y, "width": item.after_width, "height": item.after_height},
                "reason": item.reason,
                "created_by": item.created_by,
                "created_at": item.created_at.isoformat(),
            }
            for item in bbox_revisions
        ],
    }


@app.post("/api/v1/results/{result_id}/revisions")
def revise_result(
    result_id: str,
    payload: RevisionRequest,
    user: Annotated[User, Depends(current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> dict:
    result = db.get(RecognitionResult, result_id)
    if result is None or (user.role != "admin" and result.job.created_by != user.id):
        raise HTTPException(status_code=404, detail="Result not found")
    if result.row_version != payload.row_version:
        raise HTTPException(status_code=409, detail="Result changed in another session; reload before saving")
    plate = normalized_revision(payload.plate)
    revision = ResultRevision(
        result_id=result.id,
        before_plate=result.plate_final,
        after_plate=plate,
        reason=payload.reason,
        created_by=user.id,
    )
    db.add(revision)
    result.plate_final = plate
    if payload.plate_color is not None:
        result.plate_color = payload.plate_color
    if payload.plate_type is not None:
        result.plate_type = payload.plate_type
    result.review_status = "corrected"
    result.row_version += 1
    audit(
        db,
        "result.revised",
        "recognition_result",
        result.id,
        user.id,
        {"before": revision.before_plate, "after": plate, "plate_color": result.plate_color, "plate_type": result.plate_type},
        result.job.correlation_id,
    )
    db.commit()
    db.refresh(result)
    return serialize_result(result)


@app.post("/api/v1/results/{result_id}/bbox-revisions")
def revise_detection_bbox(
    result_id: str,
    payload: BBoxRevisionRequest,
    user: Annotated[User, Depends(current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> dict:
    result = db.get(RecognitionResult, result_id)
    if result is None or (user.role != "admin" and result.job.created_by != user.id):
        raise HTTPException(status_code=404, detail="Result not found")
    if result.row_version != payload.row_version:
        raise HTTPException(status_code=409, detail="Result changed; reload before correcting the bounding box")
    media = result.job.source.media
    if media is None:
        raise HTTPException(status_code=422, detail="Result has no editable media source")
    if media.media_type == "video":
        source_path = settings.storage_dir / "frames" / result.job_id / f"frame-{result.detection.frame_index:08d}.jpg"
    elif media.media_type == "image":
        source_path = Path(media.path)
    else:
        raise HTTPException(status_code=422, detail="Bounding-box correction supports image and video-frame sources")
    try:
        with Image.open(source_path) as source:
            source.load()
            image_width, image_height = source.size
            if payload.x + payload.width > image_width or payload.y + payload.height > image_height:
                raise HTTPException(status_code=422, detail=f"Bounding box exceeds source image {image_width}x{image_height}")
            corrected_crop = source.convert("RGB").crop(
                (payload.x, payload.y, payload.x + payload.width, payload.y + payload.height)
            )
            corrected_crop.save(result.detection.crop_path, quality=94)
    except HTTPException:
        raise
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"Source image cannot be edited: {exc}") from exc

    detection = result.detection
    revision = DetectionRevision(
        detection_id=detection.id,
        before_x=detection.x,
        before_y=detection.y,
        before_width=detection.width,
        before_height=detection.height,
        after_x=payload.x,
        after_y=payload.y,
        after_width=payload.width,
        after_height=payload.height,
        reason=payload.reason,
        created_by=user.id,
    )
    db.add(revision)
    detection.x = payload.x
    detection.y = payload.y
    detection.width = payload.width
    detection.height = payload.height
    color, layout, confidence, classification = classify_plate_details(corrected_crop, result.plate_final)
    result.classification_json = json.dumps(classification, ensure_ascii=False)
    result.plate_color = color
    result.plate_type = layout
    result.classifier_confidence = confidence
    result.review_status = "corrected"
    result.row_version += 1
    audit(
        db,
        "detection.bbox_revised",
        "detection",
        detection.id,
        user.id,
        {
            "before": {"x": revision.before_x, "y": revision.before_y, "width": revision.before_width, "height": revision.before_height},
            "after": {"x": payload.x, "y": payload.y, "width": payload.width, "height": payload.height},
            "reason": payload.reason,
        },
        result.job.correlation_id,
    )
    db.commit()
    db.refresh(result)
    return serialize_result(result)


@app.post("/api/v1/results/{result_id}/reviews")
def review_result(
    result_id: str,
    payload: ReviewRequest,
    user: Annotated[User, Depends(current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> dict:
    result = db.get(RecognitionResult, result_id)
    if result is None or (user.role != "admin" and result.job.created_by != user.id):
        raise HTTPException(status_code=404, detail="Result not found")
    if payload.status == "rejected" and len(payload.reason.strip()) < 3:
        raise HTTPException(status_code=422, detail="A rejection reason is required")
    result.review_status = payload.status
    result.row_version += 1
    audit(db, "result.reviewed", "recognition_result", result.id, user.id, {"status": payload.status, "reason": payload.reason}, result.job.correlation_id)
    db.commit()
    db.refresh(result)
    return serialize_result(result)


def accessible_results(db: Session, user: User, payload: BulkResultRequest) -> list[RecognitionResult]:
    statement = (
        select(RecognitionResult)
        .join(RecognitionJob)
        .where(RecognitionResult.review_status != "deleted")
    )
    if user.role != "admin":
        statement = statement.where(RecognitionJob.created_by == user.id)
    if payload.all_results:
        if payload.plate:
            term = f"%{normalize_plate(payload.plate)}%"
            statement = statement.where(or_(RecognitionResult.plate_final.like(term), RecognitionResult.plate_ai_normalized.like(term)))
        if payload.review_status:
            statement = statement.where(RecognitionResult.review_status == payload.review_status)
        return db.scalars(statement).all()
    unique_ids = list(dict.fromkeys(payload.result_ids))
    statement = statement.where(RecognitionResult.id.in_(unique_ids))
    results = db.scalars(statement).all()
    if len(results) != len(unique_ids):
        raise HTTPException(status_code=404, detail="One or more results were not found")
    return results


@app.post("/api/v1/results/bulk-review")
def bulk_review_results(
    payload: BulkResultRequest,
    user: Annotated[User, Depends(current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> dict:
    results = accessible_results(db, user, payload)
    reason = payload.reason.strip() or "Bulk confirmation"
    for result in results:
        result.review_status = "confirmed"
        result.row_version += 1
        audit(
            db,
            "result.reviewed",
            "recognition_result",
            result.id,
            user.id,
            {"status": "confirmed", "reason": reason, "bulk": True},
            result.job.correlation_id,
        )
    db.commit()
    return {"updated": len(results), "status": "confirmed"}


@app.post("/api/v1/results/bulk-delete")
def bulk_delete_results(
    payload: BulkResultRequest,
    user: Annotated[User, Depends(current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> dict:
    results = accessible_results(db, user, payload)
    reason = payload.reason.strip() or "Deleted from review list"
    for result in results:
        previous_status = result.review_status
        result.review_status = "deleted"
        result.row_version += 1
        audit(
            db,
            "result.deleted",
            "recognition_result",
            result.id,
            user.id,
            {"previous_status": previous_status, "reason": reason, "soft_delete": True},
            result.job.correlation_id,
        )
    db.commit()
    return {"deleted": len(results)}


@app.get("/api/v1/stats/summary")
def stats_summary(user: Annotated[User, Depends(current_user)], db: Annotated[Session, Depends(get_db)]) -> dict:
    statement = select(RecognitionResult).join(RecognitionJob).where(RecognitionResult.review_status != "deleted")
    if user.role != "admin":
        statement = statement.where(RecognitionJob.created_by == user.id)
    results = db.scalars(statement).all()
    statuses = Counter(item.review_status for item in results)
    ocr_scores = [item.ocr_confidence for item in results]
    return {
        "total_results": len(results),
        "status_counts": statuses,
        "average_ocr_confidence": sum(ocr_scores) / len(ocr_scores) if ocr_scores else 0,
        "average_processing_ms": sum(item.processing_ms for item in results) / len(results) if results else 0,
        "needs_review": sum(1 for item in results if item.review_status == "pending"),
    }


def export_rows(db: Session, user: User) -> list[list]:
    statement = (
        select(RecognitionResult)
        .join(RecognitionJob)
        .where(RecognitionResult.review_status != "deleted")
        .order_by(RecognitionResult.created_at.desc())
    )
    if user.role != "admin":
        statement = statement.where(RecognitionJob.created_by == user.id)
    results = db.scalars(statement).all()
    rows = [["id", "created_at", "plate_ai", "plate_final", "ocr_confidence", "status", "source", "detector_model", "ocr_model"]]
    rows.extend(
        [
            item.id,
            item.created_at.isoformat(),
            item.plate_ai_normalized,
            item.plate_final,
            item.ocr_confidence,
            item.review_status,
            item.job.source.media.original_name if item.job.source.media else "camera",
            item.detector_model,
            item.ocr_model,
        ]
        for item in results
    )
    return rows


@app.get("/api/v1/exports/results")
def export_results(
    format: str,
    user: Annotated[User, Depends(current_user)],
    db: Annotated[Session, Depends(get_db)],
):
    rows = export_rows(db, user)
    if format == "csv":
        text_buffer = io.StringIO()
        writer = csv.writer(text_buffer)
        for row in rows:
            writer.writerow([f"'{value}" if isinstance(value, str) and value[:1] in "=+-@" else value for value in row])
        return StreamingResponse(iter([text_buffer.getvalue()]), media_type="text/csv", headers={"Content-Disposition": "attachment; filename=plateai-results.csv"})
    if format == "json":
        payload = [dict(zip(rows[0], row)) for row in rows[1:]]
        return StreamingResponse(iter([json.dumps(payload, ensure_ascii=False)]), media_type="application/json", headers={"Content-Disposition": "attachment; filename=plateai-results.json"})
    if format == "xlsx":
        workbook = Workbook()
        sheet = workbook.active
        sheet.title = "Recognition results"
        for row in rows:
            sheet.append(row)
        stream = io.BytesIO()
        workbook.save(stream)
        stream.seek(0)
        return StreamingResponse(stream, media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", headers={"Content-Disposition": "attachment; filename=plateai-results.xlsx"})
    raise HTTPException(status_code=422, detail="Format must be csv, json or xlsx")


@app.get("/api/v1/configs/current")
def get_current_config(user: Annotated[User, Depends(current_user)], db: Annotated[Session, Depends(get_db)]) -> dict:
    config = active_config(db)
    return {
        "id": config.id,
        "name": config.name,
        "detector_threshold": config.detector_threshold,
        "ocr_threshold": config.ocr_threshold,
        "review_threshold": config.review_threshold,
        "sample_every_n_frames": config.sample_every_n_frames,
        "created_at": config.created_at.isoformat(),
    }


@app.post("/api/v1/configs")
def create_config(
    payload: ConfigUpdate,
    user: Annotated[User, Depends(require_admin)],
    db: Annotated[Session, Depends(get_db)],
) -> dict:
    for config in db.scalars(select(ModelConfig).where(ModelConfig.is_active.is_(True))).all():
        config.is_active = False
    config = ModelConfig(**payload.model_dump(), is_active=True, created_by=user.id)
    db.add(config)
    db.flush()
    audit(db, "config.activated", "model_config", config.id, user.id, payload.model_dump())
    db.commit()
    db.refresh(config)
    return {"id": config.id, **payload.model_dump(), "is_active": config.is_active}


@app.get("/api/v1/models")
def list_models(user: Annotated[User, Depends(current_user)], db: Annotated[Session, Depends(get_db)]) -> dict:
    items = db.scalars(select(AIModel).order_by(AIModel.created_at.desc())).all()
    return {"items": [{"id": item.id, "name": item.name, "kind": item.kind, "version": item.version, "provider": item.provider, "status": item.status} for item in items]}


@app.post("/api/v1/models")
def create_model(payload: ModelCreate, user: Annotated[User, Depends(require_admin)], db: Annotated[Session, Depends(get_db)]) -> dict:
    model = AIModel(**payload.model_dump(), status="draft")
    db.add(model)
    db.flush()
    audit(db, "model.registered", "ai_model", model.id, user.id, payload.model_dump())
    db.commit()
    db.refresh(model)
    return {"id": model.id, **payload.model_dump(), "status": model.status}


@app.get("/api/v1/training/status")
def get_training_status(user: Annotated[User, Depends(current_user)], db: Annotated[Session, Depends(get_db)]) -> dict:
    detector = detector_status()
    return {
        "runtime": detector,
        "runtimes": {"unified": detector, "classifier": classifier_status()},
        "dataset": training_dataset_summary(db),
        "is_admin": user.role == "admin",
    }


@app.get("/api/v1/training/unified-dataset")
def export_unified_training_dataset(
    user: Annotated[User, Depends(require_admin)],
    db: Annotated[Session, Depends(get_db)],
) -> StreamingResponse:
    payload, manifest = build_unified_yolo_dataset(db)
    audit(db, "training.unified_dataset_exported", "training_dataset", str(uuid4()), user.id, manifest)
    db.commit()
    headers = {"Content-Disposition": 'attachment; filename="plateai-yolo-unified.zip"'}
    return StreamingResponse(io.BytesIO(payload), media_type="application/zip", headers=headers)


@app.get("/api/v1/training/dataset")
def export_training_dataset(
    user: Annotated[User, Depends(require_admin)],
    db: Annotated[Session, Depends(get_db)],
    include_pending: bool = False,
) -> StreamingResponse:
    payload, manifest = build_yolo_dataset(db, include_pending=include_pending)
    audit(
        db,
        "training.dataset_exported",
        "training_dataset",
        str(uuid4()),
        user.id,
        {"sample_count": manifest["sample_count"], "box_count": manifest["box_count"], "include_pending": include_pending},
    )
    db.commit()
    headers = {"Content-Disposition": 'attachment; filename="plateai-yolo-dataset.zip"'}
    return StreamingResponse(io.BytesIO(payload), media_type="application/zip", headers=headers)


@app.get("/api/v1/training/recognition-dataset")
def export_recognition_training_dataset(
    user: Annotated[User, Depends(require_admin)],
    db: Annotated[Session, Depends(get_db)],
) -> StreamingResponse:
    payload, manifest = build_recognition_yolo_dataset(db)
    audit(db, "training.recognition_dataset_exported", "training_dataset", str(uuid4()), user.id, manifest)
    db.commit()
    headers = {"Content-Disposition": 'attachment; filename="plateai-yolo-ocr-classifier.zip"'}
    return StreamingResponse(io.BytesIO(payload), media_type="application/zip", headers=headers)


@app.post("/api/v1/models/detector")
def upload_detector_model(
    file: Annotated[UploadFile, File(description="Ultralytics YOLO ONNX detector")],
    user: Annotated[User, Depends(require_admin)],
    db: Annotated[Session, Depends(get_db)],
    metadata_file: Annotated[UploadFile | None, File(description="Training metadata JSON")] = None,
    name: str = "Vietnam license plate detector",
    version: str = "custom",
) -> dict:
    if Path(file.filename or "").suffix.lower() != ".onnx":
        raise HTTPException(status_code=422, detail="Detector model must be an .onnx file")
    target = settings.detector_model_path
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{uuid4().hex}.upload")
    digest = hashlib.sha256()
    size = 0
    try:
        with temporary.open("wb") as output:
            while chunk := file.file.read(1024 * 1024):
                size += len(chunk)
                if size > settings.max_upload_bytes:
                    raise ValueError(f"Model exceeds {settings.max_upload_mb} MB")
                digest.update(chunk)
                output.write(chunk)
        if size == 0:
            raise ValueError("Uploaded model is empty")
        model_runtime_name = validate_onnx_model(temporary)
        os.replace(temporary, target)
    except ValueError as exc:
        temporary.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail=f"Invalid ONNX detector: {exc}") from exc
    except Exception as exc:
        temporary.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail=f"Invalid ONNX detector: {exc}") from exc

    try:
        uploaded_metadata = json.loads(metadata_file.file.read().decode("utf-8")) if metadata_file is not None else {}
    except (UnicodeDecodeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="Detector metadata is not valid JSON") from exc
    metadata = {
        **uploaded_metadata,
        "name": name,
        "version": version,
        "runtime_name": model_runtime_name,
        "sha256": digest.hexdigest(),
        "size_bytes": size,
        "uploaded_at": utcnow().isoformat(),
        "input_size": int(uploaded_metadata.get("input_size") or uploaded_metadata.get("imgsz") or settings.detector_input_size),
    }
    target.with_suffix(".json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    for existing in db.scalars(select(AIModel).where(AIModel.kind == "detector", AIModel.status == "active")).all():
        existing.status = "archived"
    model = AIModel(name=name[:120], kind="detector", version=version[:80], provider="onnx-opencv-dnn", status="active", metadata_json=json.dumps(metadata))
    db.add(model)
    db.flush()
    audit(db, "model.detector_uploaded", "ai_model", model.id, user.id, metadata)
    db.commit()
    return {"id": model.id, "name": model.name, "version": model.version, "status": model.status, "runtime": detector_status()}


@app.post("/api/v1/models/unified")
def upload_unified_model(
    file: Annotated[UploadFile, File(description="Unified YOLO ONNX for plate, characters, color and type")],
    user: Annotated[User, Depends(require_admin)],
    db: Annotated[Session, Depends(get_db)],
    metadata_file: Annotated[UploadFile | None, File(description="Optional training metadata JSON")] = None,
    name: str = "Vietnam unified license plate YOLO",
    version: str = "custom",
) -> dict:
    if Path(file.filename or "").suffix.lower() != ".onnx":
        raise HTTPException(status_code=422, detail="Unified model must be an .onnx file")
    try:
        supplied_metadata = json.loads(metadata_file.file.read().decode("utf-8")) if metadata_file is not None else {}
    except (UnicodeDecodeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="Unified model metadata is not valid JSON") from exc
    class_names = supplied_metadata.get("class_names")
    if not isinstance(class_names, list) or not class_names:
        class_names = UNIFIED_CLASS_NAMES
    target = settings.detector_model_path
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{uuid4().hex}.upload")
    temporary_metadata = temporary.with_suffix(".json")
    digest = hashlib.sha256()
    size = 0
    try:
        with temporary.open("wb") as output:
            while chunk := file.file.read(1024 * 1024):
                size += len(chunk)
                if size > settings.max_upload_bytes:
                    raise ValueError(f"Model exceeds {settings.max_upload_mb} MB")
                digest.update(chunk)
                output.write(chunk)
        if size == 0:
            raise ValueError("Uploaded model is empty")
        validation_metadata = {
            **supplied_metadata,
            "name": name,
            "version": version,
            "task": "unified-license-plate-recognition",
            "class_names": class_names,
        }
        supplied_size = supplied_metadata.get("input_size") or supplied_metadata.get("imgsz")
        if supplied_size:
            validation_metadata["input_size"] = int(supplied_size)
        temporary_metadata.write_text(json.dumps(validation_metadata, ensure_ascii=False), encoding="utf-8")
        runtime_name = validate_unified_onnx_model(temporary)
        detected_input_size = infer_onnx_input_size(temporary, settings.detector_input_size)
        temporary_metadata.unlink(missing_ok=True)
        os.replace(temporary, target)
    except Exception as exc:
        temporary.unlink(missing_ok=True)
        temporary_metadata.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail=f"Invalid unified ONNX model: {exc}") from exc
    metadata = {
        **supplied_metadata,
        "name": name,
        "version": version,
        "task": "unified-license-plate-recognition",
        "capabilities": ["plate_detection", "character_ocr", "plate_color", "plate_type"],
        "class_names": class_names,
        "runtime_name": runtime_name,
        "sha256": digest.hexdigest(),
        "size_bytes": size,
        "uploaded_at": utcnow().isoformat(),
        "input_size": detected_input_size,
    }
    target.with_suffix(".json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    for existing in db.scalars(select(AIModel).where(AIModel.kind.in_(["detector", "ocr", "classifier", "pipeline"]), AIModel.status == "active")).all():
        existing.status = "archived"
    model = AIModel(name=name[:120], kind="pipeline", version=version[:80], provider="unified-yolo-onnx", status="active", metadata_json=json.dumps(metadata))
    db.add(model)
    db.flush()
    audit(db, "model.unified_uploaded", "ai_model", model.id, user.id, metadata)
    db.commit()
    return {"id": model.id, "name": model.name, "version": model.version, "status": model.status, "runtime": detector_status()}


def _upload_auxiliary_model(
    file: UploadFile,
    user: User,
    db: Session,
    *,
    name: str,
    version: str,
    kind: str,
    target: Path,
    validator,
    status_reader,
    class_names: list[str],
    input_size: int,
    uploaded_metadata: dict | None = None,
) -> dict:
    if Path(file.filename or "").suffix.lower() != ".onnx":
        raise HTTPException(status_code=422, detail=f"{kind} model must be an .onnx file")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{uuid4().hex}.upload")
    temporary_metadata = temporary.with_suffix(".json")
    digest = hashlib.sha256()
    size = 0
    try:
        with temporary.open("wb") as output:
            while chunk := file.file.read(1024 * 1024):
                size += len(chunk)
                if size > settings.max_upload_bytes:
                    raise ValueError(f"Model exceeds {settings.max_upload_mb} MB")
                digest.update(chunk)
                output.write(chunk)
        if size == 0:
            raise ValueError("Uploaded model is empty")
        if uploaded_metadata:
            temporary_metadata.write_text(json.dumps(uploaded_metadata, ensure_ascii=False), encoding="utf-8")
        runtime_name = validator(temporary)
        temporary_metadata.unlink(missing_ok=True)
        os.replace(temporary, target)
    except ValueError as exc:
        temporary.unlink(missing_ok=True)
        temporary_metadata.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail=f"Invalid ONNX {kind} model: {exc}") from exc
    except Exception as exc:
        temporary.unlink(missing_ok=True)
        temporary_metadata.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail=f"Invalid ONNX {kind} model: {exc}") from exc
    supplied_names = (uploaded_metadata or {}).get("class_names")
    if isinstance(supplied_names, list) and supplied_names:
        class_names = [str(value) for value in supplied_names]
    supplied_size = (uploaded_metadata or {}).get("input_size") or (uploaded_metadata or {}).get("imgsz")
    if supplied_size:
        input_size = int(supplied_size)
    metadata = {
        **(uploaded_metadata or {}),
        "name": name,
        "version": version,
        "runtime_name": runtime_name,
        "task": kind,
        "class_names": class_names,
        "sha256": digest.hexdigest(),
        "size_bytes": size,
        "uploaded_at": utcnow().isoformat(),
        "input_size": input_size,
    }
    target.with_suffix(".json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    for existing in db.scalars(select(AIModel).where(AIModel.kind == kind, AIModel.status == "active")).all():
        existing.status = "archived"
    provider = {
        "svtr26_tiny_ctc": "onnxruntime-svtr",
        "plate-appearance-cnn-v1": "onnxruntime-appearance-cnn",
        "plate-appearance-multitask-v2": "onnxruntime-appearance-multitask",
    }.get(metadata.get("architecture"), "yolo-onnx-opencv-dnn")
    model = AIModel(name=name[:120], kind=kind, version=version[:80], provider=provider, status="active", metadata_json=json.dumps(metadata))
    db.add(model)
    db.flush()
    audit(db, f"model.{kind}_uploaded", "ai_model", model.id, user.id, metadata)
    db.commit()
    return {"id": model.id, "name": model.name, "version": model.version, "status": model.status, "runtime": status_reader()}


@app.post("/api/v1/models/ocr")
def upload_character_model(
    file: Annotated[UploadFile, File(description="YOLO character detector or SVTR sequence OCR ONNX")],
    user: Annotated[User, Depends(require_admin)],
    db: Annotated[Session, Depends(get_db)],
    metadata_file: Annotated[UploadFile | None, File(description="Training metadata JSON")] = None,
    name: str = "Vietnam plate character YOLO",
    version: str = "custom",
) -> dict:
    try:
        uploaded_metadata = json.loads(metadata_file.file.read().decode("utf-8")) if metadata_file is not None else None
    except (UnicodeDecodeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="OCR metadata is not valid JSON") from exc
    return _upload_auxiliary_model(
        file, user, db, name=name, version=version, kind="ocr", target=settings.character_model_path,
        validator=validate_character_model, status_reader=character_status, class_names=CHARACTER_CLASSES,
        input_size=settings.character_input_size, uploaded_metadata=uploaded_metadata,
    )


@app.post("/api/v1/models/classifier")
def upload_classifier_model(
    file: Annotated[UploadFile, File(description="Ultralytics YOLO classification ONNX")],
    user: Annotated[User, Depends(require_admin)],
    db: Annotated[Session, Depends(get_db)],
    metadata_file: Annotated[UploadFile | None, File(description="Required training metadata JSON")] = None,
    name: str = "Vietnam plate classifier YOLO",
    version: str = "custom",
) -> dict:
    if metadata_file is None:
        raise HTTPException(status_code=422, detail="Classifier metadata .json is required to preserve class order")
    try:
        uploaded_metadata = json.loads(metadata_file.file.read().decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="Classifier metadata is not valid JSON") from exc
    return _upload_auxiliary_model(
        file, user, db, name=name, version=version, kind="classifier", target=settings.classifier_model_path,
        validator=validate_classifier_model, status_reader=classifier_status, class_names=CLASSIFIER_CLASSES,
        input_size=settings.classifier_input_size, uploaded_metadata=uploaded_metadata,
    )


@app.get("/api/v1/cameras")
def list_cameras(user: Annotated[User, Depends(current_user)], db: Annotated[Session, Depends(get_db)]) -> dict:
    cameras = db.scalars(select(Camera).order_by(Camera.created_at.desc())).all()
    return {"items": [{"id": item.id, "code": item.code, "name": item.name, "fps_limit": item.fps_limit, "status": item.status, "stream_url_masked": item.stream_url.split("://", 1)[0] + "://***"} for item in cameras]}


@app.post("/api/v1/cameras")
def create_camera(payload: CameraCreate, user: Annotated[User, Depends(require_admin)], db: Annotated[Session, Depends(get_db)]) -> dict:
    camera = Camera(**payload.model_dump(), status="draft", created_by=user.id)
    db.add(camera)
    try:
        db.flush()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(status_code=409, detail="Camera code already exists") from exc
    audit(db, "camera.created", "camera", camera.id, user.id, {"code": camera.code, "name": camera.name})
    db.commit()
    db.refresh(camera)
    return {"id": camera.id, "code": camera.code, "name": camera.name, "fps_limit": camera.fps_limit, "status": camera.status}


@app.post("/api/v1/cameras/{camera_id}/snapshot-job")
def camera_snapshot_job(
    camera_id: str,
    user: Annotated[User, Depends(current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> dict:
    camera = db.get(Camera, camera_id)
    if camera is None:
        raise HTTPException(status_code=404, detail="Camera not found")
    try:
        job, results = capture_camera_frame(db, camera, user.id)
    except Exception as exc:
        camera.status = "offline"
        db.commit()
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"job": job_json(job), "results": [serialize_result(item) for item in results]}


@app.post("/api/v1/evaluations")
def calculate_evaluation(
    payload: EvaluationRequest,
    user: Annotated[User, Depends(current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> dict:
    exact = 0
    total_chars = 0
    total_distance = 0
    by_condition: dict[str, dict[str, int]] = {}
    for pair in payload.pairs:
        expected = normalize_plate(pair.expected)
        predicted = normalize_plate(pair.predicted)
        is_exact = expected == predicted
        exact += int(is_exact)
        total_chars += max(1, len(expected))
        total_distance += levenshtein(expected, predicted)
        group = by_condition.setdefault(pair.condition, {"samples": 0, "exact": 0})
        group["samples"] += 1
        group["exact"] += int(is_exact)
    sample_count = len(payload.pairs)
    exact_rate = exact / sample_count
    char_accuracy = max(0.0, 1.0 - total_distance / total_chars)
    run = EvaluationRun(
        name=payload.name,
        sample_count=sample_count,
        exact_match_rate=exact_rate,
        character_accuracy=char_accuracy,
        details_json=json.dumps(by_condition, ensure_ascii=False),
        created_by=user.id,
    )
    db.add(run)
    db.flush()
    audit(db, "evaluation.completed", "evaluation_run", run.id, user.id, {"sample_count": sample_count})
    db.commit()
    return {"id": run.id, "name": run.name, "sample_count": sample_count, "exact_match_rate": exact_rate, "character_accuracy": char_accuracy, "by_condition": by_condition}


@app.get("/api/v1/audit-logs")
def list_audit_logs(
    user: Annotated[User, Depends(require_admin)],
    db: Annotated[Session, Depends(get_db)],
    limit: int = Query(100, ge=1, le=500),
) -> dict:
    items = db.scalars(select(AuditLog).order_by(AuditLog.created_at.desc()).limit(limit)).all()
    return {"items": [{"id": item.id, "action": item.action, "entity_type": item.entity_type, "entity_id": item.entity_id, "user_id": item.user_id, "correlation_id": item.correlation_id, "details": json.loads(item.details_json), "created_at": item.created_at.isoformat()} for item in items]}


app.mount("/storage", StaticFiles(directory=settings.storage_dir), name="storage")
app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")

