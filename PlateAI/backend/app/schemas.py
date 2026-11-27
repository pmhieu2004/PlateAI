from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=80)
    password: str = Field(min_length=8, max_length=200)


class UserCreate(BaseModel):
    username: str = Field(min_length=3, max_length=80, pattern=r"^[A-Za-z0-9_.-]+$")
    password: str = Field(min_length=8, max_length=200)
    full_name: str = Field(min_length=2, max_length=160)
    role: Literal["admin", "operator", "auditor"] = "operator"


class RevisionRequest(BaseModel):
    plate: str = Field(min_length=3, max_length=20)
    reason: str = Field(min_length=3, max_length=500)
    row_version: int = Field(ge=1)
    plate_color: Literal["white", "yellow", "blue", "red", "unknown"] | None = None
    plate_type: Literal["one_line", "two_line", "unknown"] | None = None


class ReviewRequest(BaseModel):
    status: Literal["confirmed", "rejected", "pending"]
    reason: str = Field(default="", max_length=500)


class BulkResultRequest(BaseModel):
    result_ids: list[str] = Field(default_factory=list, max_length=200)
    all_results: bool = False
    plate: str = Field(default="", max_length=60)
    review_status: str = Field(default="", max_length=30)
    reason: str = Field(default="", max_length=500)

    @model_validator(mode="after")
    def validate_scope(self):
        if not self.all_results and not self.result_ids:
            raise ValueError("Select at least one result")
        return self


class BBoxRevisionRequest(BaseModel):
    x: int = Field(ge=0)
    y: int = Field(ge=0)
    width: int = Field(ge=1)
    height: int = Field(ge=1)
    reason: str = Field(min_length=3, max_length=500)
    row_version: int = Field(ge=1)


class CameraCreate(BaseModel):
    code: str = Field(min_length=2, max_length=60, pattern=r"^[A-Za-z0-9_-]+$")
    name: str = Field(min_length=2, max_length=160)
    stream_url: str = Field(min_length=4, max_length=2000)
    fps_limit: int = Field(default=5, ge=1, le=30)

    @field_validator("stream_url")
    @classmethod
    def validate_stream_url(cls, value: str) -> str:
        if "@" in value and "://" in value:
            authority = value.split("://", 1)[1].split("/", 1)[0]
            if "@" in authority:
                raise ValueError("Do not embed camera credentials in the URL")
        return value


class ConfigUpdate(BaseModel):
    name: str = Field(min_length=2, max_length=120)
    detector_threshold: float = Field(ge=0, le=1)
    ocr_threshold: float = Field(ge=0, le=1)
    review_threshold: float = Field(ge=0, le=1)
    sample_every_n_frames: int = Field(default=10, ge=1, le=300)


class ModelCreate(BaseModel):
    name: str = Field(min_length=2, max_length=120)
    kind: Literal["detector", "ocr", "classifier", "pipeline"]
    version: str = Field(min_length=1, max_length=80)
    provider: str = Field(default="local", max_length=100)


class EvaluationPair(BaseModel):
    expected: str = Field(max_length=30)
    predicted: str = Field(max_length=30)
    condition: str = Field(default="unspecified", max_length=80)


class EvaluationRequest(BaseModel):
    name: str = Field(min_length=2, max_length=160)
    pairs: list[EvaluationPair] = Field(min_length=1, max_length=10000)

