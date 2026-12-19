# Urgenly — Smart Helpdesk Triage & SLA Predictor

Urgenly is an end-to-end Machine Learning web application that automates English helpdesk ticket routing, predicts SLA urgency tiers, and protects service quality with a calibrated human-in-the-loop **Confidence Gate**. Instead of blindly trusting raw classifier labels on ambiguous tickets, Urgenly pairs dense CPU embeddings (`all-MiniLM-L6-v2`) with Sigmoid-calibrated LightGBM classifiers to auto-route high-certainty tickets in under 40 ms while holding uncertain tickets for human review—lifting auto-routed accuracy from **56.2%** raw average to **91.7%** at the default 65% gate on the locked test set.

---

## Demo

https://github.com/user-attachments/assets/b7d73334-cf99-48c9-ae61-485348f69398

---

## Application Screenshots

### 1. Live Ticket Tester & Keyword Highlighter (`/`)
Single-ticket real-time triage with 4 quick presets, calibrated Department and Priority/SLA cards, Confidence Gate routing decision (`Auto-Routed` vs `Needs Manual Review`), inline TF-IDF signal keyword highlighting, and per-class probability breakdown bars.

![Urgenly Live Ticket Tester](docs/screenshots/01-live-tester.png)

### 2. Batch Queue & 0 ms Confidence Gate Simulator (`/batch`)
Drag-and-drop CSV upload (up to 500 tickets) or 100 unseen test tickets via **Load Sample Queue**, priority-sorted queue inspection, instant **0 ms client-side threshold simulation** across `50%–95%`, and filtered CSV export (`urgenly_triaged_tickets.csv`).

![Urgenly Batch Queue and Confidence Threshold Simulator](docs/screenshots/02-batch-queue.png)

### 3. Model Benchmark & Error Analysis (`/benchmark`)
Honest evaluation dashboard comparing the TF-IDF + Logistic Regression baseline against `all-MiniLM-L6-v2` + Calibrated LightGBM on the locked 15% test set (`n = 1,125`), including interactive Department/Priority Confusion Matrices, the Automation vs. Accuracy Trade-off curve, and 6 real misclassified test tickets in Error Spotlight.

![Urgenly Model Benchmark and Error Analysis](docs/screenshots/03-model-benchmark.png)

---

## Key Features

- **Live Ticket Tester + Keyword Highlighter (`/`)**: Submits a ticket subject and body to `POST /api/predict`, returns calibrated Department (5 classes), Priority & SLA target (`Under 15m` / `Under 1h` / `Under 4h` / `Under 24h`), Confidence Gate decision, and sub-millisecond TF-IDF signal highlights rendered safely in JSX. Dragging the threshold slider recalculates the routing gate locally in real time without extra server calls.
- **Batch Queue & 0 ms Confidence Gate Simulator (`/batch`)**: Accepts either `multipart/form-data` CSV uploads or JSON batches up to 500 tickets via `POST /api/predict-batch`, runs vectorized CPU batch inference, and returns full probability distributions per ticket so support leads can simulate automation rate vs. human review load at 0 ms latency before exporting triaged rows to CSV.
- **Model Benchmark & Error Spotlight (`/benchmark`)**: Loads serialized locked test-set evaluation metrics from `GET /api/benchmark` to expose exact Baseline vs. Main Model trade-offs, calibration log-loss/Brier gains, row-normalized confusion matrices, threshold curves, and 6 real test-set error cases showing which mistakes were caught vs. missed by the 65% gate.

---

## ML Pipeline & Honest Evaluation

### Dataset & Zero-Leakage Split
- **Source**: Real English helpdesk tickets from [`Tobi-Bueck/customer-support-tickets`](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets) (`aa_dataset-tickets-multi-lang-5-2-50-version.csv`, CC BY-NC 4.0) — `28,587` multilingual rows filtered to `16,338` clean English tickets, then stratified-subsampled (`random_state=42`) to **`7,500` tickets** for fast local CPU training.
- **Stratified Split (`department__priority`, `random_state=42`)**:
  - **Train**: `5,250` (`70.0%`)
  - **Validation** *(calibration only)*: `1,125` (`15.0%`)
  - **Test** *(locked final evaluation)*: `1,125` (`15.0%`)
  - Verified **`0` text overlap** across Train/Val/Test (`zero_data_leakage_verified: true`).
- **Targets**:
  - **5 Departments**: `Technical Support` (`2,174`), `Customer Service & General` (`1,986`), `Product Support` (`1,411`), `IT & Infrastructure` (`1,197`), `Billing & Payments` (`732`).
  - **4 SLA Priority Tiers**: `Critical — Under 15m` (`948`, deterministically promoted from source `high` rows matching outage, security breach, financial emergency, crash, or explicit critical keywords), `High — Under 1h` (`1,965`), `Medium — Under 4h` (`3,038`), `Low — Under 24h` (`1,549`).
- **Train-Serve Parity**: Identical NFKC normalization, `<br>`/whitespace cleanup, and subject+body concatenation live in both `ml/scripts/prepare_data.py` and `backend/app/text_utils.py`.

### Baseline vs. Main Model (Locked Test Set, `n = 1,125`)

Single-ticket CPU latency is averaged over 100 test tickets after 5 warm-up runs (including text vectorizing/embedding plus both Department and Priority `predict_proba` calls).

| Metric | Baseline (`TF-IDF + Balanced LogReg`) | Main Model (`all-MiniLM-L6-v2 + Calibrated LightGBM`) | Delta |
| :--- | :---: | :---: | :---: |
| **Macro F1 — Department (5 classes)** | `0.5397` (`53.97%`) | **`0.5780` (`57.80%`)** | `+3.83%` |
| **Macro F1 — Priority (4 classes)** | `0.5203` (`52.03%`) | **`0.5527` (`55.27%`)** | `+3.24%` |
| **Macro F1 — Overall (Mean)** | `0.5300` (`53.00%`) | **`0.5654` (`56.54%`)** | **`+3.54%`** |
| **Department Accuracy (Raw)** | `51.82%` | **`56.27%`** | `+4.45%` |
| **Priority Accuracy (Raw)** | `51.02%` | **`56.09%`** | `+5.07%` |
| **Critical Priority Recall** | **`90.91%`** | `67.83%` | `-23.08%` |
| **Critical Priority Precision** | `52.42%` | **`62.18%`** | `+9.76%` |
| **Avg CPU Inference Latency** | `0.77 ms` | **`36.56 ms`** *(target `< 100 ms`)* | `+35.79 ms` |
| **P95 CPU Inference Latency** | `0.81 ms` | **`46.27 ms`** | `+45.46 ms` |

> **Honest Trade-off Note on Critical Recall**: Because the `Critical` tier was derived from explicit emergency keywords on `high` tickets, the sparse lexical TF-IDF baseline fires aggressively on those tokens—achieving `90.91%` recall at the cost of `52.42%` precision (high false-alarm paging). The dense semantic MiniLM + Calibrated LightGBM model trades raw Critical recall (`67.83%`) for significantly higher Critical precision (`62.18%`) and stronger overall Macro F1 across all 9 department and priority classes (`+3.54%`).

### Probability Calibration (`val.csv` Sigmoid vs. Isotonic)

Calibration was evaluated via 5-fold out-of-fold StratifiedKFold on `val.csv` (`n = 1,125`) using `CalibratedClassifierCV(FrozenEstimator(...))`. **Sigmoid** outperformed Isotonic on both targets (Isotonic overfit OOF log-loss: `1.2847` vs `1.1160` for Department; `1.0747` vs `0.9601` for Priority) and consistently reduced error on the locked test set:

| Target | Test Log-Loss (Before → After) | Test Brier Score (Before → After) | Val Log-Loss (Before → After) |
| :--- | :---: | :---: | :---: |
| **Department** | `1.1461` → **`1.0871`** (`-0.0590`) | `0.5698` → **`0.5594`** (`-0.0104`) | `1.1934` → `1.1113` |
| **Priority** | `0.9979` → **`0.9818`** (`-0.0161`) | `0.5575` → **`0.5547`** (`-0.0028`) | `0.9758` → `0.9569` |

### Confidence Gate Trade-off & Error Spotlight

A ticket is `auto_routed` **if and only if** `dept_confidence >= threshold` **AND** `priority_confidence >= threshold`; otherwise it is routed to `manual_review`.

| Threshold | Auto-Routed Tickets | Automation Rate | Dept Acc (Auto) | Priority Acc (Auto) | Combined Acc (Auto) | Joint Exact Match |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `50%` | `373 / 1,125` | `33.16%` | `79.36%` | `74.26%` | `76.81%` | `62.73%` |
| **`65%` (Default)** | **`120 / 1,125`** | **`10.67%`** | **`91.67%`** | **`91.67%`** | **`91.67%`** | **`85.83%`** |
| `75%` | `49 / 1,125` | `4.36%` | `95.92%` | `100.00%` | `97.96%` | `95.92%` |
| `80%` | `27 / 1,125` | `2.40%` | `96.30%` | `100.00%` | `98.15%` | `96.30%` |
| `90%` | `1 / 1,125` | `0.09%` | `100.00%` | `100.00%` | `100.00%` | `100.00%` |
| `95%` | `0 / 1,125` | `0.00%` | `N/A` | `N/A` | `N/A` | `N/A` |

- **Error Spotlight Verification**: Out of **6 representative misclassified test tickets** inspected in `benchmark_metrics.json` (2 department mismatches, 2 priority mismatches, 2 low-confidence ambiguous tickets), **5 out of 6** were safely intercepted by the `65%` Confidence Gate (`manual_review`). Only **1 ticket** (`TKT-06646`, an outage overlapping `Technical Support` and `IT & Infrastructure`) passed the gate—documented transparently in the UI as a real queue-overlap blind spot.

---

## System Architecture & Tech Stack

```text
ml/scripts/prepare_data.py ──▶ ml/data/{train,val,test}.csv + dataset_summary.json
                                      │
ml/scripts/train_models.py ───────────┴──▶ backend/artifacts/
                                             ├── dept_model.joblib (Calibrated LightGBM)
                                             ├── priority_model.joblib (Calibrated LightGBM)
                                             ├── keyword_explainer.joblib (TF-IDF + Linear Weights)
                                             ├── model_metadata.json
                                             ├── benchmark_metrics.json
                                             └── sample_batch_tickets.csv (100 unseen test rows)
                                                      │
                                                      ▼  (Loaded once via FastAPI lifespan)
                                           backend/app/main.py (FastAPI REST API @ :8000)
                                                      │
                                                      ▼  (Typed Fetch JSON / Multipart CSV)
                                           frontend/src/ (React 19 + TypeScript + Tailwind v4 @ :5173)
```

| Layer | Technologies |
| :--- | :--- |
| **ML & NLP** | Python 3.12, `sentence-transformers` (`all-MiniLM-L6-v2`, CPU PyTorch), `lightgbm`, `scikit-learn` (`CalibratedClassifierCV` + `FrozenEstimator`, `TfidfVectorizer`, `LogisticRegression`), `pandas`, `numpy`, `joblib` |
| **Backend API** | FastAPI, Uvicorn, Pydantic v2, `python-multipart`, `pytest`, `httpx` |
| **Frontend UI** | React 19, TypeScript, Vite 8, Tailwind CSS v4, Recharts, PapaParse, GSAP (`@gsap/react`), Lucide React |

---

## API Reference

Interactive OpenAPI / Swagger documentation is available at `http://127.0.0.1:8000/docs` while the backend is running.

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Returns service readiness (`model_ready`), loaded embedding/calibration metadata, 5 departments, 4 priority tiers, SLA mapping, default threshold (`0.65`), and batch cap (`500`). |
| `GET` | `/api/samples` | Returns 4 English Quick Presets (including an ambiguous ticket designed to trigger `manual_review`) and 100 unseen test tickets for Batch Queue simulation. |
| `POST` | `/api/predict` | Runs single-ticket triage (`subject`, `body`, `threshold` in `[0.50, 0.95]`). Returns predictions, probabilities, SLA target, Confidence Gate status, TF-IDF `signal_keywords`, and `latency_ms`. Rejects empty inputs or out-of-range thresholds with HTTP `422`. |
| `POST` | `/api/predict-batch` | Accepts up to 500 tickets via `multipart/form-data` (UTF-8 `.csv` with case-insensitive `subject` & `body` columns) or `application/json` (`{"tickets": [...]}`). Returns raw per-ticket probability distributions for 0 ms frontend threshold simulation. Rejects invalid files/columns/empty batches/>500 rows with HTTP `400`. |
| `GET` | `/api/benchmark` | Serves locked test-set evaluation metrics (`baseline` vs `main`), calibration before/after scores, 5×5 & 4×4 confusion matrices, 10-point threshold trade-off curve, and 6 Error Spotlight items. |

---

## Local Setup & Quick Start

Pre-trained model artifacts (`backend/artifacts/`, ~6.7 MB total) are committed to the repository so the application runs immediately after installing dependencies without re-training.

### Prerequisites
- Python `3.11+` (tested on `3.12`)
- Node.js `20+` and `npm`

### 1. Set Up Shared Python Environment (CPU-Optimized)
From the repository root:

```bash
python -m venv .venv
```

Activate the virtual environment:
- **Windows (PowerShell)**: `.\.venv\Scripts\Activate.ps1`
- **macOS / Linux**: `source .venv/bin/activate`

Install CPU-only PyTorch first (avoids downloading ~2.5 GB of unused CUDA libraries), then install backend & test dependencies:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r backend/requirements.txt
```

### 2. Start Backend API (`http://127.0.0.1:8000`)
From the repository root (with `.venv` active):

```bash
uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

> On the very first startup, `sentence-transformers/all-MiniLM-L6-v2` (~90 MB) will download to the local Hugging Face cache automatically. Subsequent startups load offline from cache.

### 3. Install & Start Frontend (`http://localhost:5173`)
Open a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser and confirm the top-right badge shows **`API Online · Model Ready`**.

### 4. Run Automated Tests & Frontend Checks
Backend API test suite (22 tests covering all 5 endpoints + validation edge cases):

```bash
pytest backend/tests/test_api.py -v
```

Frontend typecheck, linter, and production build:

```bash
cd frontend
npx tsc --noEmit
npm run lint
npm run build
```

### 5. Optional: Reproduce Data Prep & Model Re-Training
To regenerate splits from Hugging Face and re-train all artifacts in `backend/artifacts/`:

```bash
pip install -r ml/requirements.txt
python ml/scripts/prepare_data.py
python ml/scripts/train_models.py
```

---

## Project Structure

```text
urgenly/
├── .gitignore
├── README.md
├── docs/
│   └── screenshots/
│       ├── 01-live-tester.png
│       ├── 02-batch-queue.png
│       └── 03-model-benchmark.png
├── ml/
│   ├── data/
│   │   ├── .gitkeep
│   │   └── dataset_summary.json        # Split counts, label mappings & leakage checks
│   ├── scripts/
│   │   ├── prepare_data.py             # English filtering, label mapping & 70/15/15 split
│   │   └── train_models.py             # Baseline + MiniLM/LightGBM + Sigmoid calibration
│   └── requirements.txt
├── backend/
│   ├── app/
│   │   ├── config.py                   # Paths, thresholds, batch cap & CORS origins
│   │   ├── text_utils.py               # Train-serve identical text cleaning
│   │   ├── schemas.py                  # Pydantic v2 request/response contracts
│   │   ├── ml_service.py               # Singleton inference & TF-IDF keyword explainer
│   │   └── main.py                     # FastAPI lifespan & 5 REST endpoints
│   ├── artifacts/
│   │   ├── dept_model.joblib
│   │   ├── priority_model.joblib
│   │   ├── keyword_explainer.joblib
│   │   ├── model_metadata.json
│   │   ├── benchmark_metrics.json
│   │   └── sample_batch_tickets.csv
│   ├── tests/
│   │   └── test_api.py                 # 22 automated pytest endpoint & edge-case tests
│   └── requirements.txt
└── frontend/
    ├── index.html
    ├── package.json
    └── src/
        ├── App.tsx                     # History API routing (/, /batch, /benchmark)
        ├── index.css                   # Playful Neo-Brutalist Sky Blue theme tokens
        ├── types/api.ts
        ├── lib/
        │   ├── api.ts                  # Typed Fetch client for all 5 endpoints
        │   └── constants.ts            # Semantic priority/gate colors & SLA labels
        └── components/
            ├── Navbar.tsx
            ├── LiveTesterPage.tsx
            ├── DecisionCards.tsx
            ├── KeywordHighlighter.tsx
            ├── ConfidenceBreakdown.tsx
            ├── BatchQueuePage.tsx
            ├── BatchKpiCards.tsx
            ├── BenchmarkPage.tsx
            ├── ConfusionMatrixCard.tsx
            └── ThresholdTradeoffChart.tsx
```
