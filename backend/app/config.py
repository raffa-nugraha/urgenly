"""Application configuration and artifact paths for Urgenly FastAPI backend."""

from __future__ import annotations

from pathlib import Path

# Absolute paths derived safely from this file's location (backend/app/config.py)
APP_DIR: Path = Path(__file__).resolve().parent
BACKEND_DIR: Path = APP_DIR.parent
ARTIFACTS_DIR: Path = BACKEND_DIR / "artifacts"

DEPT_MODEL_PATH: Path = ARTIFACTS_DIR / "dept_model.joblib"
PRIORITY_MODEL_PATH: Path = ARTIFACTS_DIR / "priority_model.joblib"
KEYWORD_EXPLAINER_PATH: Path = ARTIFACTS_DIR / "keyword_explainer.joblib"
MODEL_METADATA_PATH: Path = ARTIFACTS_DIR / "model_metadata.json"
BENCHMARK_METRICS_PATH: Path = ARTIFACTS_DIR / "benchmark_metrics.json"
SAMPLE_BATCH_PATH: Path = ARTIFACTS_DIR / "sample_batch_tickets.csv"

# Core system constants
MAX_BATCH_SIZE: int = 500
DEFAULT_THRESHOLD: float = 0.65
MIN_THRESHOLD: float = 0.50
MAX_THRESHOLD: float = 0.95
EMBEDDING_BATCH_SIZE: int = 64
MAX_SIGNAL_KEYWORDS: int = 6

# Allowed local frontend origins for CORS
CORS_ORIGINS: list[str] = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]
