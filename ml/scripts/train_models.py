"""Phase 3B: Model Training, Probability Calibration, Evaluation & Artifact Export.

Trains and benchmarks two ML pipelines on Phase 3A splits (train/val/test):
  1. Baseline   : TF-IDF (1-2 n-grams, 20k features) + Balanced Logistic Regression
  2. Main Model : all-MiniLM-L6-v2 (384-d normalized CPU embeddings) +
                  Balanced LightGBM + Validation-Set Probability Calibration

Exports all production artifacts to `backend/artifacts/`:
  - dept_model.joblib
  - priority_model.joblib
  - keyword_explainer.joblib
  - model_metadata.json
  - benchmark_metrics.json
  - sample_batch_tickets.csv (100 stratified unseen test tickets: subject, body)
"""

from __future__ import annotations

import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from lightgbm import LGBMClassifier
from sentence_transformers import SentenceTransformer
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split

# ---------------------------------------------------------------------------
# Deterministic Configuration & Business Constants
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_BATCH_SIZE = 64
DEFAULT_CONFIDENCE_THRESHOLD = 0.65
THRESHOLDS = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
LATENCY_WARMUP_COUNT = 5
LATENCY_BENCHMARK_COUNT = 100
SAMPLE_BATCH_SIZE = 100

# Explicit ordered target labels (indices match LightGBM / sklearn integer labels)
DEPARTMENT_CLASSES: list[str] = [
    "Billing & Payments",
    "Customer Service & General",
    "IT & Infrastructure",
    "Product Support",
    "Technical Support",
]

PRIORITY_CLASSES: list[str] = [
    "Low",
    "Medium",
    "High",
    "Critical",
]

SLA_MAPPING: dict[str, str] = {
    "Critical": "Under 15m",
    "High": "Under 1h",
    "Medium": "Under 4h",
    "Low": "Under 24h",
}

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "ml" / "data"
ARTIFACTS_DIR = ROOT_DIR / "backend" / "artifacts"

TRAIN_CSV = DATA_DIR / "train.csv"
VAL_CSV = DATA_DIR / "val.csv"
TEST_CSV = DATA_DIR / "test.csv"

DEPT_MODEL_PATH = ARTIFACTS_DIR / "dept_model.joblib"
PRIORITY_MODEL_PATH = ARTIFACTS_DIR / "priority_model.joblib"
KEYWORD_EXPLAINER_PATH = ARTIFACTS_DIR / "keyword_explainer.joblib"
MODEL_METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"
BENCHMARK_METRICS_PATH = ARTIFACTS_DIR / "benchmark_metrics.json"
SAMPLE_BATCH_PATH = ARTIFACTS_DIR / "sample_batch_tickets.csv"


# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------
def set_deterministic_seeds(seed: int = RANDOM_STATE) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def encode_labels(series: pd.Series, classes: list[str]) -> np.ndarray:
    label_to_idx = {label: idx for idx, label in enumerate(classes)}
    unknown = set(series.unique()) - set(label_to_idx.keys())
    if unknown:
        raise ValueError(f"Unknown class labels encountered: {sorted(unknown)}")
    return series.map(label_to_idx).to_numpy(dtype=np.int64)


def multiclass_brier_score(
    y_true: np.ndarray, y_proba: np.ndarray, n_classes: int
) -> float:
    """Compute standard multiclass Brier score: mean_i sum_k (p_ik - y_ik)^2."""
    y_onehot = np.eye(n_classes, dtype=np.float64)[y_true]
    return float(np.mean(np.sum((y_proba - y_onehot) ** 2, axis=1)))


def load_embedding_model() -> SentenceTransformer:
    """Load MiniLM on CPU; prefer local cache first to avoid unnecessary hub calls."""
    try:
        return SentenceTransformer(
            EMBEDDING_MODEL_NAME, device="cpu", local_files_only=True
        )
    except Exception:
        return SentenceTransformer(EMBEDDING_MODEL_NAME, device="cpu")


def evaluate_and_fit_calibration(
    base_model: LGBMClassifier,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_classes: int,
    target_name: str,
) -> tuple[CalibratedClassifierCV, str, dict[str, Any]]:
    """Compare sigmoid vs isotonic via 5-fold OOF CV on val, then fit winner on full val.

    Using out-of-fold evaluation on `val` prevents in-sample overfitting bias
    (isotonic regression can overfit small validation sets if scored in-sample)
    while strictly never peeking at `test.csv` for method selection.
    """
    all_labels = list(range(n_classes))

    # Uncalibrated baseline metrics on val & test
    val_uncal_proba = base_model.predict_proba(X_val)
    test_uncal_proba = base_model.predict_proba(X_test)

    val_uncal_ll = float(log_loss(y_val, val_uncal_proba, labels=all_labels))
    val_uncal_brier = multiclass_brier_score(y_val, val_uncal_proba, n_classes)
    test_uncal_ll = float(log_loss(y_test, test_uncal_proba, labels=all_labels))
    test_uncal_brier = multiclass_brier_score(y_test, test_uncal_proba, n_classes)

    # Fair out-of-fold comparison on val (5-fold StratifiedKFold)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    candidate_results: dict[str, dict[str, float]] = {}

    for method in ("sigmoid", "isotonic"):
        oof_proba = np.zeros((len(y_val), n_classes), dtype=np.float64)
        for fit_idx, eval_idx in skf.split(X_val, y_val):
            fold_cal = CalibratedClassifierCV(
                estimator=FrozenEstimator(base_model),
                method=method,
            )
            fold_cal.fit(X_val[fit_idx], y_val[fit_idx])
            oof_proba[eval_idx] = fold_cal.predict_proba(X_val[eval_idx])

        oof_ll = float(log_loss(y_val, oof_proba, labels=all_labels))
        oof_brier = multiclass_brier_score(y_val, oof_proba, n_classes)
        candidate_results[method] = {
            "val_oof_log_loss": round(oof_ll, 4),
            "val_oof_brier_score": round(oof_brier, 4),
        }

    # Choose method with strictly lower out-of-fold validation log-loss;
    # prefer `sigmoid` unless `isotonic` improves OOF log-loss meaningfully (> 0.005)
    # because sigmoid (Platt scaling) is smoother & less prone to overfitting on 1,125 rows.
    sig_ll = candidate_results["sigmoid"]["val_oof_log_loss"]
    iso_ll = candidate_results["isotonic"]["val_oof_log_loss"]
    chosen_method = "isotonic" if (iso_ll + 0.005 < sig_ll) else "sigmoid"

    # Fit final calibrated model on ALL of val.csv using FrozenEstimator
    final_cal_model = CalibratedClassifierCV(
        estimator=FrozenEstimator(base_model),
        method=chosen_method,
    )
    final_cal_model.fit(X_val, y_val)

    val_cal_proba = final_cal_model.predict_proba(X_val)
    test_cal_proba = final_cal_model.predict_proba(X_test)

    val_cal_ll = float(log_loss(y_val, val_cal_proba, labels=all_labels))
    val_cal_brier = multiclass_brier_score(y_val, val_cal_proba, n_classes)
    test_cal_ll = float(log_loss(y_test, test_cal_proba, labels=all_labels))
    test_cal_brier = multiclass_brier_score(y_test, test_cal_proba, n_classes)

    report = {
        "target": target_name,
        "chosen_method": chosen_method,
        "selection_criterion": (
            "5-fold out-of-fold StratifiedKFold on val.csv (prefer sigmoid unless "
            "isotonic lowers OOF log-loss by > 0.005 to avoid step-function overfitting)."
        ),
        "val_before_calibration": {
            "log_loss": round(val_uncal_ll, 4),
            "brier_score": round(val_uncal_brier, 4),
        },
        "val_oof_comparison": candidate_results,
        "val_after_final_calibration": {
            "log_loss": round(val_cal_ll, 4),
            "brier_score": round(val_cal_brier, 4),
        },
        "test_before_calibration": {
            "log_loss": round(test_uncal_ll, 4),
            "brier_score": round(test_uncal_brier, 4),
        },
        "test_after_calibration": {
            "log_loss": round(test_cal_ll, 4),
            "brier_score": round(test_cal_brier, 4),
        },
    }
    return final_cal_model, chosen_method, report


def compute_model_metrics(
    y_true_dept: np.ndarray,
    y_pred_dept: np.ndarray,
    y_true_prio: np.ndarray,
    y_pred_prio: np.ndarray,
    latency_stats: dict[str, float],
) -> dict[str, Any]:
    critical_idx = PRIORITY_CLASSES.index("Critical")

    macro_f1_dept = float(f1_score(y_true_dept, y_pred_dept, average="macro"))
    macro_f1_prio = float(f1_score(y_true_prio, y_pred_prio, average="macro"))
    macro_f1_overall = (macro_f1_dept + macro_f1_prio) / 2.0

    per_prio_recall = recall_score(
        y_true_prio,
        y_pred_prio,
        labels=list(range(len(PRIORITY_CLASSES))),
        average=None,
        zero_division=0,
    )
    critical_recall = float(per_prio_recall[critical_idx])

    dept_acc = float(accuracy_score(y_true_dept, y_pred_dept))
    prio_acc = float(accuracy_score(y_true_prio, y_pred_prio))

    dept_report = classification_report(
        y_true_dept,
        y_pred_dept,
        labels=list(range(len(DEPARTMENT_CLASSES))),
        target_names=DEPARTMENT_CLASSES,
        output_dict=True,
        zero_division=0,
    )
    prio_report = classification_report(
        y_true_prio,
        y_pred_prio,
        labels=list(range(len(PRIORITY_CLASSES))),
        target_names=PRIORITY_CLASSES,
        output_dict=True,
        zero_division=0,
    )

    return {
        "macro_f1_department": round(macro_f1_dept, 4),
        "macro_f1_priority": round(macro_f1_prio, 4),
        "macro_f1_overall": round(macro_f1_overall, 4),
        "critical_recall": round(critical_recall, 4),
        "department_accuracy": round(dept_acc, 4),
        "priority_accuracy": round(prio_acc, 4),
        "avg_latency_ms": latency_stats["avg_latency_ms"],
        "p50_latency_ms": latency_stats["p50_latency_ms"],
        "p95_latency_ms": latency_stats["p95_latency_ms"],
        "per_class_department": {
            cls: {
                "precision": round(float(dept_report[cls]["precision"]), 4),
                "recall": round(float(dept_report[cls]["recall"]), 4),
                "f1": round(float(dept_report[cls]["f1-score"]), 4),
                "support": int(dept_report[cls]["support"]),
            }
            for cls in DEPARTMENT_CLASSES
        },
        "per_class_priority": {
            cls: {
                "precision": round(float(prio_report[cls]["precision"]), 4),
                "recall": round(float(prio_report[cls]["recall"]), 4),
                "f1": round(float(prio_report[cls]["f1-score"]), 4),
                "support": int(prio_report[cls]["support"]),
            }
            for cls in PRIORITY_CLASSES
        },
    }


def measure_baseline_latency(
    texts: list[str],
    vectorizer: TfidfVectorizer,
    dept_model: LogisticRegression,
    prio_model: LogisticRegression,
) -> dict[str, float]:
    """Measure realistic single-ticket CPU latency (vectorize + both predictions)."""
    for text in texts[:LATENCY_WARMUP_COUNT]:
        vec = vectorizer.transform([text])
        _ = dept_model.predict_proba(vec)
        _ = prio_model.predict_proba(vec)

    timings_ms: list[float] = []
    bench_texts = texts[
        LATENCY_WARMUP_COUNT : LATENCY_WARMUP_COUNT + LATENCY_BENCHMARK_COUNT
    ]
    for text in bench_texts:
        t0 = time.perf_counter()
        vec = vectorizer.transform([text])
        _ = dept_model.predict_proba(vec)
        _ = prio_model.predict_proba(vec)
        timings_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(timings_ms, dtype=np.float64)
    return {
        "avg_latency_ms": round(float(np.mean(arr)), 2),
        "p50_latency_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_latency_ms": round(float(np.percentile(arr, 95)), 2),
        "sample_size": len(bench_texts),
    }


def measure_main_latency(
    texts: list[str],
    embedder: SentenceTransformer,
    dept_model: CalibratedClassifierCV,
    prio_model: CalibratedClassifierCV,
) -> dict[str, float]:
    """Measure realistic single-ticket CPU latency (MiniLM encode + both LightGBM models)."""
    for text in texts[:LATENCY_WARMUP_COUNT]:
        emb = embedder.encode(
            [text], normalize_embeddings=True, show_progress_bar=False
        )
        _ = dept_model.predict_proba(emb)
        _ = prio_model.predict_proba(emb)

    timings_ms: list[float] = []
    bench_texts = texts[
        LATENCY_WARMUP_COUNT : LATENCY_WARMUP_COUNT + LATENCY_BENCHMARK_COUNT
    ]
    for text in bench_texts:
        t0 = time.perf_counter()
        emb = embedder.encode(
            [text], normalize_embeddings=True, show_progress_bar=False
        )
        _ = dept_model.predict_proba(emb)
        _ = prio_model.predict_proba(emb)
        timings_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(timings_ms, dtype=np.float64)
    return {
        "avg_latency_ms": round(float(np.mean(arr)), 2),
        "p50_latency_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_latency_ms": round(float(np.percentile(arr, 95)), 2),
        "sample_size": len(bench_texts),
    }


def compute_threshold_tradeoff_curve(
    y_true_dept: np.ndarray,
    y_pred_dept: np.ndarray,
    dept_conf: np.ndarray,
    y_true_prio: np.ndarray,
    y_pred_prio: np.ndarray,
    prio_conf: np.ndarray,
) -> list[dict[str, Any]]:
    """Compute Automation vs Accuracy trade-off across confidence gate thresholds."""
    total = len(y_true_dept)
    dept_correct = y_pred_dept == y_true_dept
    prio_correct = y_pred_prio == y_true_prio
    both_correct = dept_correct & prio_correct

    curve: list[dict[str, Any]] = []
    for thr in THRESHOLDS:
        auto_mask = (dept_conf >= thr) & (prio_conf >= thr)
        auto_count = int(np.sum(auto_mask))
        manual_count = total - auto_count

        if auto_count > 0:
            dept_acc_auto = round(float(np.mean(dept_correct[auto_mask])), 4)
            prio_acc_auto = round(float(np.mean(prio_correct[auto_mask])), 4)
            combined_acc_auto = round((dept_acc_auto + prio_acc_auto) / 2.0, 4)
            joint_exact_auto = round(float(np.mean(both_correct[auto_mask])), 4)
        else:
            dept_acc_auto = None
            prio_acc_auto = None
            combined_acc_auto = None
            joint_exact_auto = None

        curve.append(
            {
                "threshold": round(thr, 2),
                "automation_rate": round(auto_count / total, 4),
                "manual_review_rate": round(manual_count / total, 4),
                "auto_routed_count": auto_count,
                "manual_review_count": manual_count,
                "dept_accuracy_on_auto": dept_acc_auto,
                "priority_accuracy_on_auto": prio_acc_auto,
                "combined_accuracy_on_auto": combined_acc_auto,
                "joint_exact_match_on_auto": joint_exact_auto,
            }
        )
    return curve


def build_error_analysis(
    row: pd.Series,
    true_dept: str,
    pred_dept: str,
    dept_conf: float,
    true_prio: str,
    pred_prio: str,
    prio_conf: float,
    category: str,
) -> str:
    """Create a concise, honest English failure diagnosis grounded in actual predictions."""
    dept_wrong = true_dept != pred_dept
    prio_wrong = true_prio != pred_prio
    caught_by_gate = (
        dept_conf < DEFAULT_CONFIDENCE_THRESHOLD
        or prio_conf < DEFAULT_CONFIDENCE_THRESHOLD
    )
    gate_note = (
        f"Safely caught by the {int(DEFAULT_CONFIDENCE_THRESHOLD * 100)}% confidence gate for manual review."
        if caught_by_gate
        else f"Passed the {int(DEFAULT_CONFIDENCE_THRESHOLD * 100)}% confidence gate, highlighting a genuine model blind spot."
    )

    if category == "department_mismatch":
        pair = {true_dept, pred_dept}
        if pair == {"Technical Support", "IT & Infrastructure"}:
            return (
                f"Queue overlap between '{true_dept}' and '{pred_dept}' "
                f"(predicted '{pred_dept}' at {dept_conf:.0%} confidence): outage and "
                f"infrastructure incidents appear across both technical queues in the source data. {gate_note}"
            )
        if pair == {"Billing & Payments", "Customer Service & General"}:
            return (
                f"Boundary overlap between '{true_dept}' and '{pred_dept}' "
                f"(predicted '{pred_dept}' at {dept_conf:.0%} confidence): pricing, pre-sales, "
                f"and subscription inquiries share strong billing terminology. {gate_note}"
            )
        return (
            f"Cross-queue vocabulary overlap between '{true_dept}' and '{pred_dept}' "
            f"(predicted '{pred_dept}' at {dept_conf:.0%} confidence) due to shared "
            f"product and troubleshooting terms. {gate_note}"
        )

    if category == "priority_mismatch":
        if pred_prio == "Critical" and true_prio in ("Low", "Medium"):
            return (
                f"Severe outage/disruption wording triggered a 'Critical' escalation "
                f"({prio_conf:.0%} confidence), whereas the source dataset labeled this ticket "
                f"as '{true_prio}' — reflecting real-world ground-truth label noise. {gate_note}"
            )
        if true_prio == "Critical" and pred_prio != "Critical":
            return (
                f"Missed 'Critical' escalation: model predicted '{pred_prio}' "
                f"({prio_conf:.0%} confidence) because the ticket's polite or descriptive framing "
                f"diluted its underlying critical severity signal in dense embeddings. {gate_note}"
            )
        return (
            f"Urgency boundary ambiguity between '{true_prio}' and '{pred_prio}' "
            f"(predicted '{pred_prio}' at {prio_conf:.0%} confidence), where business impact "
            f"sits near the border of adjacent SLA tiers. {gate_note}"
        )

    if dept_wrong and prio_wrong:
        return (
            f"Ambiguous multi-topic ticket yielding low confidence on both department "
            f"({dept_conf:.0%}) and priority ({prio_conf:.0%}), confusing '{true_dept}/{true_prio}' "
            f"with '{pred_dept}/{pred_prio}'. {gate_note}"
        )
    return (
        f"Borderline ticket with low calibrated confidence (dept {dept_conf:.0%}, "
        f"priority {prio_conf:.0%}) where generic phrasing makes automated routing uncertain. {gate_note}"
    )


def select_error_spotlight(
    test_df: pd.DataFrame,
    y_true_dept: np.ndarray,
    y_pred_dept: np.ndarray,
    dept_conf: np.ndarray,
    y_true_prio: np.ndarray,
    y_pred_prio: np.ndarray,
    prio_conf: np.ndarray,
) -> list[dict[str, Any]]:
    """Select 6 diverse, informative real mispredictions from test.csv."""
    records = test_df.copy()
    records["pred_dept_idx"] = y_pred_dept
    records["true_dept_idx"] = y_true_dept
    records["dept_conf"] = dept_conf
    records["pred_prio_idx"] = y_pred_prio
    records["true_prio_idx"] = y_true_prio
    records["prio_conf"] = prio_conf
    records["dept_wrong"] = y_pred_dept != y_true_dept
    records["prio_wrong"] = y_pred_prio != y_true_prio
    records["min_conf"] = np.minimum(dept_conf, prio_conf)
    records["has_subject"] = records["subject"].str.strip() != ""

    selected_indices: list[int] = []
    spotlight: list[dict[str, Any]] = []

    def add_candidate(df_subset: pd.DataFrame, category: str, count: int) -> None:
        nonlocal selected_indices
        filtered = df_subset[~df_subset.index.isin(selected_indices)]
        for idx, row in filtered.head(count).iterrows():
            selected_indices.append(int(idx))
            true_dept = DEPARTMENT_CLASSES[int(row["true_dept_idx"])]
            pred_dept = DEPARTMENT_CLASSES[int(row["pred_dept_idx"])]
            true_prio = PRIORITY_CLASSES[int(row["true_prio_idx"])]
            pred_prio = PRIORITY_CLASSES[int(row["pred_prio_idx"])]
            d_conf = round(float(row["dept_conf"]), 4)
            p_conf = round(float(row["prio_conf"]), 4)

            body_text = str(row["body"]).strip()
            body_snippet = (
                body_text[:217].rstrip() + "..."
                if len(body_text) > 220
                else body_text
            )
            spotlight.append(
                {
                    "ticket_id": str(row["ticket_id"]),
                    "error_type": category,
                    "subject": str(row["subject"]) or "(No subject)",
                    "body_snippet": body_snippet,
                    "true_department": true_dept,
                    "predicted_department": pred_dept,
                    "dept_confidence": d_conf,
                    "true_priority": true_prio,
                    "predicted_priority": pred_prio,
                    "priority_confidence": p_conf,
                    "routing_at_default_gate": (
                        "auto_routed"
                        if (
                            d_conf >= DEFAULT_CONFIDENCE_THRESHOLD
                            and p_conf >= DEFAULT_CONFIDENCE_THRESHOLD
                        )
                        else "manual_review"
                    ),
                    "analysis": build_error_analysis(
                        row,
                        true_dept,
                        pred_dept,
                        d_conf,
                        true_prio,
                        pred_prio,
                        p_conf,
                        category,
                    ),
                }
            )

    # 1) 2 department-only errors (confident mistakes with clear subjects first)
    dept_only = records[records["dept_wrong"] & (~records["prio_wrong"])].sort_values(
        by=["has_subject", "dept_conf"], ascending=[False, False]
    )
    add_candidate(dept_only, "department_mismatch", 2)

    # 2) 2 priority-only errors: 1 over-escalation / label-noise + 1 missed Critical
    crit_idx = PRIORITY_CLASSES.index("Critical")
    prio_only = records[(~records["dept_wrong"]) & records["prio_wrong"]].copy()

    over_escalated = prio_only[
        (prio_only["pred_prio_idx"] == crit_idx)
        & (prio_only["true_prio_idx"] != crit_idx)
    ].sort_values(by=["has_subject", "prio_conf"], ascending=[False, False])
    add_candidate(over_escalated, "priority_mismatch", 1)

    missed_critical = prio_only[
        (prio_only["true_prio_idx"] == crit_idx)
        & (prio_only["pred_prio_idx"] != crit_idx)
    ].sort_values(by=["has_subject", "prio_conf"], ascending=[False, False])
    add_candidate(missed_critical, "priority_mismatch", 1)

    # Top up priority_mismatch if either sub-bucket was empty
    prio_collected = sum(1 for item in spotlight if item["error_type"] == "priority_mismatch")
    if prio_collected < 2:
        add_candidate(
            prio_only.sort_values(by=["has_subject", "prio_conf"], ascending=[False, False]),
            "priority_mismatch",
            2 - prio_collected,
        )

    # 3) 2 low-confidence / ambiguous errors (both wrong or very low min_conf)
    ambiguous = records[
        (records["dept_wrong"] | records["prio_wrong"])
        & (records["min_conf"] < DEFAULT_CONFIDENCE_THRESHOLD)
    ].sort_values(
        by=["dept_wrong", "prio_wrong", "has_subject", "min_conf"],
        ascending=[False, False, False, True],
    )
    add_candidate(ambiguous, "low_confidence_ambiguous", 2)

    # Fallback if fewer than 6 collected
    if len(spotlight) < 6:
        any_error = records[records["dept_wrong"] | records["prio_wrong"]].sort_values(
            by=["has_subject", "min_conf"], ascending=[False, True]
        )
        add_candidate(any_error, "general_error", 6 - len(spotlight))

    return spotlight[:6]


def export_sample_batch_csv(test_df: pd.DataFrame) -> None:
    """Save 100 stratified unseen tickets from test.csv with ONLY `subject` and `body`."""
    strata = test_df["department"] + "__" + test_df["priority"]
    counts = strata.value_counts()
    rare = counts[counts < 2].index
    safe_strata = strata.where(~strata.isin(rare), test_df["priority"])

    sample_df, _ = train_test_split(
        test_df,
        train_size=SAMPLE_BATCH_SIZE,
        stratify=safe_strata,
        random_state=RANDOM_STATE,
    )
    sample_df = sample_df[["subject", "body"]].reset_index(drop=True)
    sample_df.to_csv(SAMPLE_BATCH_PATH, index=False, encoding="utf-8")


# ---------------------------------------------------------------------------
# Main Execution Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    t_start = time.perf_counter()
    set_deterministic_seeds(RANDOM_STATE)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("URGENLY PHASE 3B — MODEL TRAINING, CALIBRATION, EVALUATION & EXPORT")
    print("=" * 78)

    # 1. Load clean Phase 3A splits
    train_df = pd.read_csv(TRAIN_CSV, keep_default_na=False)
    val_df = pd.read_csv(VAL_CSV, keep_default_na=False)
    test_df = pd.read_csv(TEST_CSV, keep_default_na=False)

    print(
        f"[1/6] Loaded splits: train={len(train_df):,}, val={len(val_df):,}, test={len(test_df):,}"
    )

    X_train_text = train_df["full_text"].tolist()
    X_val_text = val_df["full_text"].tolist()
    X_test_text = test_df["full_text"].tolist()

    y_train_dept = encode_labels(train_df["department"], DEPARTMENT_CLASSES)
    y_val_dept = encode_labels(val_df["department"], DEPARTMENT_CLASSES)
    y_test_dept = encode_labels(test_df["department"], DEPARTMENT_CLASSES)

    y_train_prio = encode_labels(train_df["priority"], PRIORITY_CLASSES)
    y_val_prio = encode_labels(val_df["priority"], PRIORITY_CLASSES)
    y_test_prio = encode_labels(test_df["priority"], PRIORITY_CLASSES)

    # 2. Train Baseline Model: TF-IDF + Balanced Logistic Regression
    print("[2/6] Training Baseline (TF-IDF 1-2 ngrams + Balanced Logistic Regression)...")
    t_base = time.perf_counter()
    tfidf = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=20000,
        sublinear_tf=True,
        stop_words="english",
    )
    X_train_tfidf = tfidf.fit_transform(X_train_text)
    X_test_tfidf = tfidf.transform(X_test_text)

    baseline_dept_model = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=RANDOM_STATE,
    )
    baseline_dept_model.fit(X_train_tfidf, y_train_dept)

    baseline_priority_model = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=RANDOM_STATE,
    )
    baseline_priority_model.fit(X_train_tfidf, y_train_prio)
    print(
        f"      Baseline trained in {time.perf_counter() - t_base:.2f}s "
        f"(vocab size={len(tfidf.vocabulary_):,})"
    )

    # Save keyword_explainer.joblib for Phase 4 Keyword Highlighter
    keyword_explainer_bundle = {
        "vectorizer": tfidf,
        "feature_names": tfidf.get_feature_names_out().tolist(),
        "department_model": baseline_dept_model,
        "department_classes": DEPARTMENT_CLASSES,
        "department_coef": baseline_dept_model.coef_.astype(np.float32),
        "department_intercept": baseline_dept_model.intercept_.astype(np.float32),
        "priority_model": baseline_priority_model,
        "priority_classes": PRIORITY_CLASSES,
        "priority_coef": baseline_priority_model.coef_.astype(np.float32),
        "priority_intercept": baseline_priority_model.intercept_.astype(np.float32),
    }
    joblib.dump(keyword_explainer_bundle, KEYWORD_EXPLAINER_PATH, compress=3)

    # Baseline evaluation on test.csv
    base_test_dept_pred = baseline_dept_model.predict(X_test_tfidf)
    base_test_prio_pred = baseline_priority_model.predict(X_test_tfidf)
    base_latency = measure_baseline_latency(
        X_test_text, tfidf, baseline_dept_model, baseline_priority_model
    )
    baseline_metrics = compute_model_metrics(
        y_test_dept,
        base_test_dept_pred,
        y_test_prio,
        base_test_prio_pred,
        base_latency,
    )

    # 3. Generate MiniLM CPU Embeddings (384-d, normalized)
    print(f"[3/6] Generating 384-d embeddings with {EMBEDDING_MODEL_NAME} on CPU...")
    t_emb = time.perf_counter()
    embedder = load_embedding_model()
    X_train_emb = np.asarray(
        embedder.encode(
            X_train_text,
            batch_size=EMBEDDING_BATCH_SIZE,
            normalize_embeddings=True,
            show_progress_bar=False,
        ),
        dtype=np.float32,
    )
    X_val_emb = np.asarray(
        embedder.encode(
            X_val_text,
            batch_size=EMBEDDING_BATCH_SIZE,
            normalize_embeddings=True,
            show_progress_bar=False,
        ),
        dtype=np.float32,
    )
    X_test_emb = np.asarray(
        embedder.encode(
            X_test_text,
            batch_size=EMBEDDING_BATCH_SIZE,
            normalize_embeddings=True,
            show_progress_bar=False,
        ),
        dtype=np.float32,
    )
    embedding_dim = int(X_train_emb.shape[1])
    print(
        f"      Embeddings generated in {time.perf_counter() - t_emb:.2f}s "
        f"(shape: train={X_train_emb.shape}, val={X_val_emb.shape}, test={X_test_emb.shape})"
    )

    # 4. Train Main LightGBM Models & Calibrate on val.csv
    print("[4/6] Training LightGBM base models & calibrating probabilities on val.csv...")
    t_lgbm = time.perf_counter()
    dept_base_model = LGBMClassifier(
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        n_jobs=-1,
        verbose=-1,
    )
    dept_base_model.fit(X_train_emb, y_train_dept)

    priority_base_model = LGBMClassifier(
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        n_jobs=-1,
        verbose=-1,
    )
    priority_base_model.fit(X_train_emb, y_train_prio)
    print(f"      LightGBM base models trained in {time.perf_counter() - t_lgbm:.2f}s")

    dept_cal_model, dept_cal_method, dept_cal_report = evaluate_and_fit_calibration(
        dept_base_model,
        X_val_emb,
        y_val_dept,
        X_test_emb,
        y_test_dept,
        len(DEPARTMENT_CLASSES),
        "department",
    )
    prio_cal_model, prio_cal_method, prio_cal_report = evaluate_and_fit_calibration(
        priority_base_model,
        X_val_emb,
        y_val_prio,
        X_test_emb,
        y_test_prio,
        len(PRIORITY_CLASSES),
        "priority",
    )

    # Export calibrated models
    joblib.dump(dept_cal_model, DEPT_MODEL_PATH, compress=3)
    joblib.dump(prio_cal_model, PRIORITY_MODEL_PATH, compress=3)

    # 5. Evaluate Main Model on Locked Test Set (1,125 rows)
    print("[5/6] Evaluating Main Model on locked test.csv & measuring CPU latency...")
    main_test_dept_proba = dept_cal_model.predict_proba(X_test_emb)
    main_test_prio_proba = prio_cal_model.predict_proba(X_test_emb)

    main_test_dept_pred = np.argmax(main_test_dept_proba, axis=1)
    main_test_prio_pred = np.argmax(main_test_prio_proba, axis=1)
    main_test_dept_conf = np.max(main_test_dept_proba, axis=1)
    main_test_prio_conf = np.max(main_test_prio_proba, axis=1)

    main_latency = measure_main_latency(
        X_test_text, embedder, dept_cal_model, prio_cal_model
    )
    main_metrics = compute_model_metrics(
        y_test_dept,
        main_test_dept_pred,
        y_test_prio,
        main_test_prio_pred,
        main_latency,
    )

    # Confusion matrices (Main Model on test.csv)
    dept_cm = confusion_matrix(
        y_test_dept,
        main_test_dept_pred,
        labels=list(range(len(DEPARTMENT_CLASSES))),
    ).tolist()
    prio_cm = confusion_matrix(
        y_test_prio,
        main_test_prio_pred,
        labels=list(range(len(PRIORITY_CLASSES))),
    ).tolist()

    # Automation vs Accuracy threshold trade-off curve
    tradeoff_curve = compute_threshold_tradeoff_curve(
        y_test_dept,
        main_test_dept_pred,
        main_test_dept_conf,
        y_test_prio,
        main_test_prio_pred,
        main_test_prio_conf,
    )

    # Error Spotlight (6 real mispredicted tickets from test.csv)
    error_spotlight = select_error_spotlight(
        test_df,
        y_test_dept,
        main_test_dept_pred,
        main_test_dept_conf,
        y_test_prio,
        main_test_prio_pred,
        main_test_prio_conf,
    )

    # 6. Export Metadata, Benchmark Metrics & 100 Unseen Sample Batch Tickets
    print("[6/6] Exporting model_metadata.json, benchmark_metrics.json & sample CSV...")
    trained_at_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    unified_cal_method = (
        dept_cal_method
        if dept_cal_method == prio_cal_method
        else f"department:{dept_cal_method},priority:{prio_cal_method}"
    )

    model_metadata = {
        "project": "Urgenly — Smart Helpdesk Triage & SLA Predictor",
        "trained_at_utc": trained_at_utc,
        "random_state": RANDOM_STATE,
        "embedding_model": EMBEDDING_MODEL_NAME,
        "embedding_dim": embedding_dim,
        "normalize_embeddings": True,
        "department_classes": DEPARTMENT_CLASSES,
        "priority_classes": PRIORITY_CLASSES,
        "sla_mapping": SLA_MAPPING,
        "default_confidence_threshold": DEFAULT_CONFIDENCE_THRESHOLD,
        "calibration_method": unified_cal_method,
        "calibration_methods_by_target": {
            "department": dept_cal_method,
            "priority": prio_cal_method,
        },
        "dataset_splits": {
            "train": len(train_df),
            "val": len(val_df),
            "test": len(test_df),
        },
        "artifacts": {
            "dept_model": DEPT_MODEL_PATH.name,
            "priority_model": PRIORITY_MODEL_PATH.name,
            "keyword_explainer": KEYWORD_EXPLAINER_PATH.name,
            "benchmark_metrics": BENCHMARK_METRICS_PATH.name,
            "sample_batch_tickets": SAMPLE_BATCH_PATH.name,
        },
    }
    MODEL_METADATA_PATH.write_text(
        json.dumps(model_metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    benchmark_metrics = {
        "generated_at_utc": trained_at_utc,
        "evaluation_split": "test",
        "test_set_size": len(test_df),
        "default_confidence_threshold": DEFAULT_CONFIDENCE_THRESHOLD,
        "latency_measurement_protocol": (
            f"Single-ticket CPU inference averaged over {LATENCY_BENCHMARK_COUNT} test tickets "
            f"after {LATENCY_WARMUP_COUNT} warmup tickets (includes vectorizing/embedding + "
            "both department and priority predict_proba calls)."
        ),
        "models": {
            "baseline": {
                "name": "TF-IDF + Logistic Regression",
                "description": (
                    "TfidfVectorizer(1-2 ngrams, 20k features, sublinear_tf) + "
                    "Balanced LogisticRegression"
                ),
                **baseline_metrics,
            },
            "main": {
                "name": "all-MiniLM-L6-v2 + Calibrated LightGBM",
                "description": (
                    f"{EMBEDDING_MODEL_NAME} (384-d CPU embeddings) + "
                    f"Balanced LightGBM + Validation Calibration ({unified_cal_method})"
                ),
                **main_metrics,
            },
        },
        "calibration": {
            "department": dept_cal_report,
            "priority": prio_cal_report,
        },
        "confusion_matrices": {
            "department": {
                "labels": DEPARTMENT_CLASSES,
                "matrix": dept_cm,
            },
            "priority": {
                "labels": PRIORITY_CLASSES,
                "matrix": prio_cm,
            },
        },
        "threshold_tradeoff_definition": {
            "confidence_gate_rule": (
                "auto_routed iff dept_confidence >= threshold AND priority_confidence >= threshold; "
                "otherwise manual_review."
            ),
            "combined_accuracy_on_auto": (
                "Mean of dept_accuracy_on_auto and priority_accuracy_on_auto on auto-routed tickets."
            ),
            "joint_exact_match_on_auto": (
                "Fraction of auto-routed tickets where BOTH department AND priority are simultaneously correct."
            ),
        },
        "threshold_tradeoff_curve": tradeoff_curve,
        "error_spotlight": error_spotlight,
    }
    BENCHMARK_METRICS_PATH.write_text(
        json.dumps(benchmark_metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    export_sample_batch_csv(test_df)

    # -----------------------------------------------------------------------
    # Detailed Console Evaluation Report
    # -----------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("BENCHMARK COMPARISON ON LOCKED TEST SET (n = 1,125)")
    print("=" * 78)
    comp_df = pd.DataFrame(
        [
            {
                "Model": "Baseline (TF-IDF + LogReg)",
                "Macro F1 Dept": baseline_metrics["macro_f1_department"],
                "Macro F1 Prio": baseline_metrics["macro_f1_priority"],
                "Macro F1 Overall": baseline_metrics["macro_f1_overall"],
                "Critical Recall": baseline_metrics["critical_recall"],
                "Avg Latency (ms)": baseline_metrics["avg_latency_ms"],
            },
            {
                "Model": "Main (MiniLM + Cal-LGBM)",
                "Macro F1 Dept": main_metrics["macro_f1_department"],
                "Macro F1 Prio": main_metrics["macro_f1_priority"],
                "Macro F1 Overall": main_metrics["macro_f1_overall"],
                "Critical Recall": main_metrics["critical_recall"],
                "Avg Latency (ms)": main_metrics["avg_latency_ms"],
            },
        ]
    )
    print(comp_df.to_string(index=False))

    print("\n--- CALIBRATION REPORT (BEFORE vs AFTER) ---")
    for rep in (dept_cal_report, prio_cal_report):
        print(
            f"\n[{rep['target'].upper()}] Chosen method: {rep['chosen_method']}\n"
            f"  Val Before Cal : LogLoss={rep['val_before_calibration']['log_loss']} | Brier={rep['val_before_calibration']['brier_score']}\n"
            f"  Val OOF Sigmoid: LogLoss={rep['val_oof_comparison']['sigmoid']['val_oof_log_loss']} | Brier={rep['val_oof_comparison']['sigmoid']['val_oof_brier_score']}\n"
            f"  Val OOF Isoton.: LogLoss={rep['val_oof_comparison']['isotonic']['val_oof_log_loss']} | Brier={rep['val_oof_comparison']['isotonic']['val_oof_brier_score']}\n"
            f"  Val After Cal  : LogLoss={rep['val_after_final_calibration']['log_loss']} | Brier={rep['val_after_final_calibration']['brier_score']}\n"
            f"  Test Before Cal: LogLoss={rep['test_before_calibration']['log_loss']} | Brier={rep['test_before_calibration']['brier_score']}\n"
            f"  Test After Cal : LogLoss={rep['test_after_calibration']['log_loss']} | Brier={rep['test_after_calibration']['brier_score']}"
        )

    print("\n--- CONFUSION MATRIX: DEPARTMENT (MAIN MODEL, TEST SET) ---")
    print(
        pd.DataFrame(
            dept_cm,
            index=[f"True:{c}" for c in DEPARTMENT_CLASSES],
            columns=[f"Pred:{c[:10]}" for c in DEPARTMENT_CLASSES],
        ).to_string()
    )

    print("\n--- CONFUSION MATRIX: PRIORITY (MAIN MODEL, TEST SET) ---")
    print(
        pd.DataFrame(
            prio_cm,
            index=[f"True:{c}" for c in PRIORITY_CLASSES],
            columns=[f"Pred:{c}" for c in PRIORITY_CLASSES],
        ).to_string()
    )

    print("\n--- THRESHOLD TRADE-OFF CURVE (MAIN MODEL, TEST SET) ---")
    print(pd.DataFrame(tradeoff_curve).to_string(index=False))

    print("\n--- ERROR SPOTLIGHT (6 REAL TEST MISPREDICTIONS) ---")
    for i, err in enumerate(error_spotlight, start=1):
        print(
            f"\n{i}. [{err['error_type']}] {err['ticket_id']} | Gate@0.65={err['routing_at_default_gate']}\n"
            f"   Subject : {err['subject']}\n"
            f"   Snippet : {err['body_snippet']}\n"
            f"   Dept    : True={err['true_department']} -> Pred={err['predicted_department']} ({err['dept_confidence']:.2%})\n"
            f"   Priority: True={err['true_priority']} -> Pred={err['predicted_priority']} ({err['priority_confidence']:.2%})\n"
            f"   Analysis: {err['analysis']}"
        )

    print("\n--- EXPORTED ARTIFACTS ---")
    for p in (
        DEPT_MODEL_PATH,
        PRIORITY_MODEL_PATH,
        KEYWORD_EXPLAINER_PATH,
        MODEL_METADATA_PATH,
        BENCHMARK_METRICS_PATH,
        SAMPLE_BATCH_PATH,
    ):
        print(f"  - {p.relative_to(ROOT_DIR)} ({p.stat().st_size:,} bytes)")

    print(f"\nTotal pipeline time: {time.perf_counter() - t_start:.2f}s")


if __name__ == "__main__":
    main()
