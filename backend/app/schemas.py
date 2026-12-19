"""Pydantic v2 request and response schemas for Urgenly FastAPI backend."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from .config import DEFAULT_THRESHOLD, MAX_THRESHOLD, MIN_THRESHOLD
from .text_utils import clean_text


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    model_ready: bool
    embedding_model: str
    calibration_method: str
    department_classes: list[str]
    priority_classes: list[str]
    sla_mapping: dict[str, str]
    default_threshold: float
    max_batch_size: int


class QuickPresetTicket(BaseModel):
    id: str
    label: str
    description: str
    subject: str
    body: str


class BatchSampleTicket(BaseModel):
    subject: str
    body: str


class SamplesResponse(BaseModel):
    quick_presets: list[QuickPresetTicket]
    batch_sample_tickets: list[BatchSampleTicket]


class PredictRequest(BaseModel):
    subject: str = ""
    body: str = ""
    threshold: float = Field(
        default=DEFAULT_THRESHOLD,
        ge=MIN_THRESHOLD,
        le=MAX_THRESHOLD,
        description="Confidence Gate threshold (0.50 to 0.95) for auto-routing vs manual review.",
    )

    @model_validator(mode="after")
    def validate_non_empty_ticket(self) -> "PredictRequest":
        if not clean_text(self.subject) and not clean_text(self.body):
            raise ValueError(
                "At least one of 'subject' or 'body' must contain non-empty text."
            )
        return self


class ClassProbability(BaseModel):
    label: str
    probability: float


class SignalKeyword(BaseModel):
    term: str
    score: float
    source: Literal["department", "priority", "both"]
    matched_in_text: bool


class PredictResponse(BaseModel):
    department: str
    dept_confidence: float
    priority: str
    priority_confidence: float
    target_sla: str
    routing_status: Literal["auto_routed", "manual_review"]
    threshold_used: float
    department_probabilities: list[ClassProbability]
    priority_probabilities: list[ClassProbability]
    signal_keywords: list[SignalKeyword]
    cleaned_text: str
    latency_ms: float


class BatchTicketInput(BaseModel):
    subject: str = ""
    body: str = ""


class BatchPredictJsonRequest(BaseModel):
    tickets: list[BatchTicketInput]


class BatchTicketResult(BaseModel):
    row_index: int
    ticket_id: str
    subject: str
    body: str
    department: str
    dept_confidence: float
    priority: str
    priority_confidence: float
    target_sla: str
    department_probabilities: list[ClassProbability]
    priority_probabilities: list[ClassProbability]


class BatchPredictResponse(BaseModel):
    total_tickets: int
    latency_ms: float
    default_threshold: float
    results: list[BatchTicketResult]
