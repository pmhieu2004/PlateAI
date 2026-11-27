from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _tesseract_path() -> str:
    configured = os.getenv("TESSERACT_CMD", "")
    if configured:
        return configured
    candidates = (
        Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
        Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
        Path.home() / "AppData" / "Local" / "Programs" / "Tesseract-OCR" / "tesseract.exe",
    )
    return next((str(path) for path in candidates if path.exists()), "")


@dataclass(frozen=True)
class Settings:
    app_name: str = os.getenv("APP_NAME", "PlateAI")
    app_secret: str = os.getenv("APP_SECRET", "plateai-development-secret")
    database_url: str = os.getenv("DATABASE_URL", "sqlite:///./data/plateai.db")
    storage_dir: Path = Path(os.getenv("STORAGE_DIR", "./data/storage"))
    max_upload_mb: int = _int_env("MAX_UPLOAD_MB", 100)
    admin_username: str = os.getenv("ADMIN_USERNAME", "admin")
    admin_password: str = os.getenv("ADMIN_PASSWORD", "Admin@123")
    access_token_minutes: int = _int_env("ACCESS_TOKEN_MINUTES", 480)
    tesseract_cmd: str = _tesseract_path()
    detector_model_path: Path = Path(os.getenv("DETECTOR_MODEL_PATH", "./models/license_plate_detector.onnx"))
    detector_input_size: int = _int_env("DETECTOR_INPUT_SIZE", 640)
    character_model_path: Path = Path(os.getenv("CHARACTER_MODEL_PATH", "./models/license_plate_characters.onnx"))
    character_input_size: int = _int_env("CHARACTER_INPUT_SIZE", 640)
    classifier_model_path: Path = Path(os.getenv("CLASSIFIER_MODEL_PATH", "./models/license_plate_classifier.onnx"))
    classifier_input_size: int = _int_env("CLASSIFIER_INPUT_SIZE", 224)

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


settings = Settings()

