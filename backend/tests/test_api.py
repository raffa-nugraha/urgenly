"""Automated pytest suite for Urgenly FastAPI backend (`backend/app/`).

Uses a module-scoped `TestClient(app)` context manager so FastAPI's `lifespan`
hook loads ML artifacts once and executes warm-up inference before tests run.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

# Ensure `backend/` is importable whether pytest is invoked from repo root or backend/
BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import MAX_BATCH_SIZE, SAMPLE_BATCH_PATH  # noqa: E402
from app.main import app  # noqa: E402

EXPECTED_DEPARTMENTS = {
    "Billing & Payments",
    "Customer Service & General",
    "IT & Infrastructure",
    "Product Support",
    "Technical Support",
}
EXPECTED_PRIORITIES = ["Low", "Medium", "High", "Critical"]
EXPECTED_SLA_MAPPING = {
    "Critical": "Under 15m",
    "High": "Under 1h",
    "Medium": "Under 4h",
    "Low": "Under 24h",
}


@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    """Yield a FastAPI TestClient with lifespan startup/shutdown enabled."""
    with TestClient(app) as test_client:
        yield test_client


# ---------------------------------------------------------------------------
# a. GET /api/health
# ---------------------------------------------------------------------------
def test_health_endpoint(client: TestClient) -> None:
    response = client.get(
        "/api/health",
        headers={"Origin": "http://localhost:5173"},
    )
    assert response.status_code == 200
    assert (
        response.headers.get("access-control-allow-origin")
        == "http://localhost:5173"
    )

    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["model_ready"] is True
    assert len(payload["department_classes"]) == 5
    assert set(payload["department_classes"]) == EXPECTED_DEPARTMENTS
    assert len(payload["priority_classes"]) == 4
    assert payload["priority_classes"] == EXPECTED_PRIORITIES
    assert payload["sla_mapping"] == EXPECTED_SLA_MAPPING
    assert payload["default_threshold"] == pytest.approx(0.65)
    assert payload["max_batch_size"] == MAX_BATCH_SIZE
    assert payload["calibration_method"] == "sigmoid"


# ---------------------------------------------------------------------------
# b. GET /api/samples
# ---------------------------------------------------------------------------
def test_samples_endpoint(client: TestClient) -> None:
    response = client.get("/api/samples")
    assert response.status_code == 200

    payload = response.json()
    presets = payload["quick_presets"]
    batch_samples = payload["batch_sample_tickets"]

    assert len(presets) == 4
    assert len(batch_samples) == 100
    for preset in presets:
        assert preset["id"]
        assert preset["label"]
        assert preset["subject"]
        assert preset["body"]


# ---------------------------------------------------------------------------
# c. POST /api/predict (valid tickets & Confidence Gate checks)
# ---------------------------------------------------------------------------
def test_predict_valid_ticket(client: TestClient) -> None:
    response = client.post(
        "/api/predict",
        json={
            "subject": "Critical Billing System Outage and Unauthorized Charges",
            "body": (
                "Our billing portal is experiencing a critical outage and customers "
                "are reporting unauthorized double charges on invoices. Payment "
                "processing is completely offline."
            ),
            "threshold": 0.65,
        },
    )
    assert response.status_code == 200

    data = response.json()
    assert data["department"] in EXPECTED_DEPARTMENTS
    assert data["priority"] in EXPECTED_PRIORITIES
    assert data["target_sla"] == EXPECTED_SLA_MAPPING[data["priority"]]
    assert data["routing_status"] in ("auto_routed", "manual_review")
    assert data["threshold_used"] == pytest.approx(0.65)

    dept_probs = data["department_probabilities"]
    prio_probs = data["priority_probabilities"]
    assert len(dept_probs) == 5
    assert len(prio_probs) == 4
    assert sum(p["probability"] for p in dept_probs) == pytest.approx(1.0, abs=0.01)
    assert sum(p["probability"] for p in prio_probs) == pytest.approx(1.0, abs=0.01)

    assert isinstance(data["signal_keywords"], list)
    assert len(data["signal_keywords"]) >= 1
    assert isinstance(data["latency_ms"], float)
    assert data["latency_ms"] > 0.0
    assert data["cleaned_text"]


def test_predict_quick_presets_and_ambiguous_gate(client: TestClient) -> None:
    samples = client.get("/api/samples").json()
    for preset in samples["quick_presets"]:
        response = client.post(
            "/api/predict",
            json={
                "subject": preset["subject"],
                "body": preset["body"],
                "threshold": 0.65,
            },
        )
        assert response.status_code == 200, f"Preset {preset['id']} failed"
        data = response.json()
        expected_gate = (
            "auto_routed"
            if (data["dept_confidence"] >= 0.65 and data["priority_confidence"] >= 0.65)
            else "manual_review"
        )
        assert data["routing_status"] == expected_gate

        if preset["id"] == "ambiguous-ticket":
            assert data["routing_status"] == "manual_review"


# ---------------------------------------------------------------------------
# d. POST /api/predict (edge cases -> HTTP 422)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("subject", "body"),
    [
        ("", ""),
        ("   ", "   \t\n  "),
        ("<br><br/>", "   <br>  \n "),
    ],
)
def test_predict_rejects_empty_or_whitespace_inputs(
    client: TestClient, subject: str, body: str
) -> None:
    response = client.post(
        "/api/predict",
        json={"subject": subject, "body": body},
    )
    assert response.status_code == 422


@pytest.mark.parametrize("bad_threshold", [0.20, 0.49, 0.96, 1.20])
def test_predict_rejects_out_of_range_threshold(
    client: TestClient, bad_threshold: float
) -> None:
    response = client.post(
        "/api/predict",
        json={
            "subject": "Invoice question",
            "body": "Please confirm our latest billing receipt.",
            "threshold": bad_threshold,
        },
    )
    assert response.status_code == 422


# ---------------------------------------------------------------------------
# e. POST /api/predict-batch (valid JSON 3 tickets)
# ---------------------------------------------------------------------------
def test_predict_batch_valid_json(client: TestClient) -> None:
    tickets = [
        {
            "subject": "Double charge on monthly invoice",
            "body": "Our card was charged twice for invoice #4421. Please refund.",
        },
        {
            "subject": "Production server outage",
            "body": "All EU API endpoints are returning HTTP 503 errors right now.",
        },
        {
            "subject": "Theme preference question",
            "body": "Where can I toggle dark mode in user profile settings?",
        },
    ]
    response = client.post("/api/predict-batch", json={"tickets": tickets})
    assert response.status_code == 200

    payload = response.json()
    assert payload["total_tickets"] == 3
    assert payload["default_threshold"] == pytest.approx(0.65)
    assert payload["latency_ms"] > 0.0
    assert len(payload["results"]) == 3
    assert [row["ticket_id"] for row in payload["results"]] == [
        "BATCH-001",
        "BATCH-002",
        "BATCH-003",
    ]
    assert [row["row_index"] for row in payload["results"]] == [1, 2, 3]

    for row in payload["results"]:
        assert row["department"] in EXPECTED_DEPARTMENTS
        assert row["priority"] in EXPECTED_PRIORITIES
        assert row["target_sla"] == EXPECTED_SLA_MAPPING[row["priority"]]
        assert len(row["department_probabilities"]) == 5
        assert len(row["priority_probabilities"]) == 4
        assert sum(p["probability"] for p in row["department_probabilities"]) == pytest.approx(
            1.0, abs=0.01
        )
        assert sum(p["probability"] for p in row["priority_probabilities"]) == pytest.approx(
            1.0, abs=0.01
        )


# ---------------------------------------------------------------------------
# f. POST /api/predict-batch (valid CSV via multipart/form-data)
# ---------------------------------------------------------------------------
def test_predict_batch_valid_csv_multipart(client: TestClient) -> None:
    csv_content = (
        "SUBJECT,BODY\n"
        '"Duplicate billing charge","We were charged twice on invoice 9012."\n'
        '"Server crash","Production database crashed with fatal error."\n'
    ).encode("utf-8")

    response = client.post(
        "/api/predict-batch",
        files={"file": ("tickets.csv", csv_content, "text/csv")},
    )
    assert response.status_code == 200

    payload = response.json()
    assert payload["total_tickets"] == 2
    assert [row["ticket_id"] for row in payload["results"]] == [
        "BATCH-001",
        "BATCH-002",
    ]


def test_predict_batch_sample_csv_matches_json_parity(client: TestClient) -> None:
    csv_bytes = SAMPLE_BATCH_PATH.read_bytes()
    csv_resp = client.post(
        "/api/predict-batch",
        files={"file": ("sample_batch_tickets.csv", csv_bytes, "text/csv")},
    )
    assert csv_resp.status_code == 200
    csv_data = csv_resp.json()
    assert csv_data["total_tickets"] == 100
    assert csv_data["results"][0]["ticket_id"] == "BATCH-001"
    assert csv_data["results"][-1]["ticket_id"] == "BATCH-100"


# ---------------------------------------------------------------------------
# g. POST /api/predict-batch (edge cases -> HTTP 400)
# ---------------------------------------------------------------------------
def test_predict_batch_rejects_non_csv_file(client: TestClient) -> None:
    response = client.post(
        "/api/predict-batch",
        files={"file": ("tickets.txt", b"subject,body\nHello,World\n", "text/plain")},
    )
    assert response.status_code == 400


def test_predict_batch_rejects_csv_missing_required_columns(
    client: TestClient,
) -> None:
    bad_csv = b"title,message\nServer issue,Cannot reach host\n"
    response = client.post(
        "/api/predict-batch",
        files={"file": ("missing_cols.csv", bad_csv, "text/csv")},
    )
    assert response.status_code == 400


@pytest.mark.parametrize(
    ("filename", "content"),
    [
        ("empty_file.csv", b""),
        ("header_only.csv", b"subject,body\n"),
        ("blank_row.csv", b"subject,body\nValid subject,Valid body\n   ,   \n"),
    ],
)
def test_predict_batch_rejects_empty_csv_or_blank_rows(
    client: TestClient, filename: str, content: bytes
) -> None:
    response = client.post(
        "/api/predict-batch",
        files={"file": (filename, content, "text/csv")},
    )
    assert response.status_code == 400


def test_predict_batch_rejects_csv_exceeding_500_rows(client: TestClient) -> None:
    rows = ["subject,body"] + [
        f"Ticket {i},Support message number {i}" for i in range(1, MAX_BATCH_SIZE + 2)
    ]
    csv_501 = ("\n".join(rows) + "\n").encode("utf-8")
    response = client.post(
        "/api/predict-batch",
        files={"file": ("too_many.csv", csv_501, "text/csv")},
    )
    assert response.status_code == 400


def test_predict_batch_rejects_json_empty_or_exceeding_500_rows(
    client: TestClient,
) -> None:
    empty_resp = client.post("/api/predict-batch", json={"tickets": []})
    assert empty_resp.status_code == 400

    tickets_501 = [
        {"subject": f"Ticket {i}", "body": f"Body {i}"}
        for i in range(MAX_BATCH_SIZE + 1)
    ]
    over_resp = client.post("/api/predict-batch", json={"tickets": tickets_501})
    assert over_resp.status_code == 400


# ---------------------------------------------------------------------------
# h. GET /api/benchmark
# ---------------------------------------------------------------------------
def test_benchmark_endpoint(client: TestClient) -> None:
    response = client.get("/api/benchmark")
    assert response.status_code == 200

    bench = response.json()
    assert bench["test_set_size"] == 1125
    assert "models" in bench and "comparison" in bench
    assert "baseline" in bench["models"] and "main" in bench["models"]

    for model_key in ("baseline", "main"):
        m = bench["models"][model_key]
        assert 0.0 < m["macro_f1_department"] < 1.0
        assert 0.0 < m["macro_f1_priority"] < 1.0
        assert 0.0 < m["macro_f1_overall"] < 1.0
        assert 0.0 < m["critical_recall"] <= 1.0
        assert m["avg_latency_ms"] > 0.0

    assert "calibration" in bench
    assert "department" in bench["calibration"]
    assert "priority" in bench["calibration"]

    cm = bench["confusion_matrices"]
    assert len(cm["department"]["labels"]) == 5
    assert len(cm["department"]["matrix"]) == 5
    assert all(len(row) == 5 for row in cm["department"]["matrix"])
    assert len(cm["priority"]["labels"]) == 4
    assert len(cm["priority"]["matrix"]) == 4
    assert all(len(row) == 4 for row in cm["priority"]["matrix"])

    curve = bench["threshold_tradeoff_curve"]
    assert len(curve) == 10
    assert bench["threshold_curve"] == curve

    spotlight = bench["error_spotlight"]
    assert len(spotlight) == 6
    for item in spotlight:
        assert item["ticket_id"]
        assert item["analysis"]
