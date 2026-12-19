"""Urgenly FastAPI application entrypoint and REST API endpoints."""

from __future__ import annotations

import csv
import io
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import ValidationError

from .config import CORS_ORIGINS, MAX_BATCH_SIZE
from .ml_service import triage_service
from .schemas import (
    BatchPredictJsonRequest,
    BatchPredictResponse,
    HealthResponse,
    PredictRequest,
    PredictResponse,
    SamplesResponse,
)
from .text_utils import clean_text


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load ML artifacts and run startup warm-up once before serving traffic."""
    triage_service.load_artifacts()
    yield


app = FastAPI(
    title="Urgenly API — Smart Helpdesk Triage & SLA Predictor",
    description=(
        "FastAPI inference backend for automated English helpdesk ticket triage, "
        "calibrated SLA priority prediction, Confidence Gate routing, and lightweight "
        "TF-IDF keyword explainability."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _parse_csv_upload(filename: str | None, raw_bytes: bytes) -> list[tuple[str, str]]:
    """Validate and parse an uploaded UTF-8 CSV containing `subject` and `body` columns."""
    if not filename or not filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Uploaded file must have a '.csv' extension.",
        )

    if not raw_bytes or not raw_bytes.strip():
        raise HTTPException(
            status_code=400,
            detail="Uploaded CSV file is empty.",
        )

    try:
        decoded_text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=400,
            detail="Uploaded CSV file must be valid UTF-8 encoded text.",
        ) from exc

    reader = csv.DictReader(io.StringIO(decoded_text))
    if not reader.fieldnames:
        raise HTTPException(
            status_code=400,
            detail="CSV file is missing a header row.",
        )

    # Case-insensitive lookup for required `subject` and `body` columns
    header_map: dict[str, str] = {
        field.strip().lower(): field
        for field in reader.fieldnames
        if field is not None
    }
    if "subject" not in header_map or "body" not in header_map:
        raise HTTPException(
            status_code=400,
            detail="CSV file must include both 'subject' and 'body' columns.",
        )

    subject_col = header_map["subject"]
    body_col = header_map["body"]

    tickets: list[tuple[str, str]] = []
    for row_num, row in enumerate(reader, start=1):
        subj = row.get(subject_col) or ""
        body = row.get(body_col) or ""
        if not clean_text(subj) and not clean_text(body):
            raise HTTPException(
                status_code=400,
                detail=f"CSV row {row_num} has empty 'subject' and 'body'.",
            )
        tickets.append((str(subj), str(body)))
        if len(tickets) > MAX_BATCH_SIZE:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Batch limit exceeded: CSV contains more than "
                    f"{MAX_BATCH_SIZE} ticket rows."
                ),
            )

    if not tickets:
        raise HTTPException(
            status_code=400,
            detail="CSV file contains a header but no ticket rows.",
        )

    return tickets


@app.get("/api/health", response_model=HealthResponse, tags=["System"])
def get_health() -> HealthResponse:
    """Return service health status, loaded model metadata, and SLA configuration."""
    return HealthResponse(
        status="ok",
        model_ready=triage_service.is_ready,
        embedding_model=triage_service.embedding_model_name,
        calibration_method=triage_service.calibration_method,
        department_classes=triage_service.department_classes,
        priority_classes=triage_service.priority_classes,
        sla_mapping=triage_service.sla_mapping,
        default_threshold=triage_service.default_threshold,
        max_batch_size=MAX_BATCH_SIZE,
    )


@app.get("/api/samples", response_model=SamplesResponse, tags=["Samples"])
def get_samples() -> SamplesResponse:
    """Return 4 quick demo presets and 100 unseen test tickets for batch simulation."""
    return SamplesResponse(
        quick_presets=triage_service.get_quick_presets(),
        batch_sample_tickets=triage_service.get_sample_batch_tickets(),
    )


@app.post("/api/predict", response_model=PredictResponse, tags=["Inference"])
def predict_single_ticket(payload: PredictRequest) -> PredictResponse:
    """Predict department, SLA priority, Confidence Gate routing, and signal keywords."""
    return triage_service.predict_single(
        subject=payload.subject,
        body=payload.body,
        threshold=payload.threshold,
    )


@app.post(
    "/api/predict-batch",
    response_model=BatchPredictResponse,
    tags=["Inference"],
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "application/json": {
                    "schema": BatchPredictJsonRequest.model_json_schema(),
                },
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "properties": {
                            "file": {
                                "type": "string",
                                "format": "binary",
                                "description": "UTF-8 CSV file with `subject` and `body` columns (max 500 rows).",
                            }
                        },
                        "required": ["file"],
                    }
                },
            },
        }
    },
)
async def predict_batch_tickets(request: Request) -> BatchPredictResponse:
    """Predict a batch of up to 500 tickets via CSV upload or JSON payload."""
    content_type = (request.headers.get("content-type") or "").lower()

    if "multipart/form-data" in content_type:
        form = await request.form()
        upload = form.get("file")
        if upload is None:
            # Fallback to the first UploadFile field if named differently
            for value in form.values():
                if isinstance(value, UploadFile) or hasattr(value, "read"):
                    upload = value
                    break
        if upload is None or not hasattr(upload, "read"):
            raise HTTPException(
                status_code=400,
                detail="Multipart request must include a CSV file under the 'file' field.",
            )
        raw_bytes = await upload.read()
        tickets = _parse_csv_upload(getattr(upload, "filename", None), raw_bytes)

    elif "application/json" in content_type:
        try:
            raw_json = await request.json()
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail="Invalid JSON payload in request body.",
            ) from exc

        try:
            parsed = BatchPredictJsonRequest.model_validate(raw_json)
        except ValidationError as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid batch JSON format: {exc.errors()[0]['msg']}",
            ) from exc

        if len(parsed.tickets) == 0:
            raise HTTPException(
                status_code=400,
                detail="The 'tickets' list cannot be empty.",
            )
        if len(parsed.tickets) > MAX_BATCH_SIZE:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Batch limit exceeded: received {len(parsed.tickets)} tickets, "
                    f"maximum allowed is {MAX_BATCH_SIZE}."
                ),
            )

        tickets = []
        for idx, item in enumerate(parsed.tickets, start=1):
            if not clean_text(item.subject) and not clean_text(item.body):
                raise HTTPException(
                    status_code=400,
                    detail=f"Ticket at index {idx} has empty 'subject' and 'body'.",
                )
            tickets.append((item.subject, item.body))
    else:
        raise HTTPException(
            status_code=400,
            detail=(
                "Unsupported Content-Type. Use 'multipart/form-data' (CSV upload) "
                "or 'application/json'."
            ),
        )

    return triage_service.predict_batch(tickets)


@app.get("/api/benchmark", tags=["Benchmark"])
def get_benchmark() -> dict[str, Any]:
    """Return locked test-set evaluation metrics, confusion matrices, curve, and errors."""
    return triage_service.get_benchmark_metrics()
