"""Singleton ML inference & explainability service for Urgenly backend."""

from __future__ import annotations

import json
import re
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from .config import (
    BENCHMARK_METRICS_PATH,
    DEFAULT_THRESHOLD,
    DEPT_MODEL_PATH,
    EMBEDDING_BATCH_SIZE,
    KEYWORD_EXPLAINER_PATH,
    MAX_SIGNAL_KEYWORDS,
    MODEL_METADATA_PATH,
    PRIORITY_MODEL_PATH,
    SAMPLE_BATCH_PATH,
)
from .schemas import (
    BatchPredictResponse,
    BatchSampleTicket,
    BatchTicketResult,
    ClassProbability,
    PredictResponse,
    QuickPresetTicket,
    SignalKeyword,
)
from .text_utils import prepare_ticket_text

QUICK_PRESET_TICKETS: list[QuickPresetTicket] = [
    QuickPresetTicket(
        id="critical-billing",
        label="Critical Billing Issue",
        description="Billing portal outage with unauthorized double charges on invoices.",
        subject="Critical Billing System Outage and Unauthorized Charges",
        body=(
            "Our billing portal is experiencing a critical outage and customers are "
            "reporting unauthorized double charges and corrupted invoice statements. "
            "Please escalate immediately as payment processing is completely offline."
        ),
    ),
    QuickPresetTicket(
        id="high-technical-outage",
        label="High Technical Outage",
        description="Production service outage and system crash blocking operations.",
        subject="System Outage and Crash Affecting Production Platform",
        body=(
            "Our team is experiencing a complete system outage and repeated server "
            "crashes on the SaaS analytics platform after the latest update. Multiple "
            "critical workflows are offline due to a fatal network error and restarting "
            "affected services did not resolve the disruption."
        ),
    ),
    QuickPresetTicket(
        id="low-account-inquiry",
        label="Low Account Inquiry",
        description="Low-urgency feature inquiry about customizing user profile settings.",
        subject="Suggestion for New Account Dashboard Themes",
        body=(
            "I would like to suggest adding optional color themes and custom profile "
            "avatars to the user settings page to improve everyday usability for our team."
        ),
    ),
    QuickPresetTicket(
        id="ambiguous-ticket",
        label="Ambiguous Ticket",
        description="Mixed cross-department message designed to trigger Manual Review.",
        subject="Need assistance with recent updates",
        body=(
            "Hi team, a few things look different across our dashboard and account "
            "records since last week. I am not sure whether this relates to our "
            "subscription tier, user access settings, or a minor software change—"
            "could someone please review and advise?"
        ),
    ),
]


class TriageService:
    """Singleton service holding all loaded ML artifacts in memory."""

    def __init__(self) -> None:
        self._loaded: bool = False
        self.metadata: dict[str, Any] = {}
        self.benchmark_metrics: dict[str, Any] = {}
        self.sample_batch_tickets: list[BatchSampleTicket] = []

        self.department_classes: list[str] = []
        self.priority_classes: list[str] = []
        self.sla_mapping: dict[str, str] = {}
        self.default_threshold: float = DEFAULT_THRESHOLD
        self.embedding_model_name: str = ""
        self.calibration_method: str = ""

        self.embedder: SentenceTransformer | None = None
        self.dept_model: Any = None
        self.priority_model: Any = None

        self.tfidf_vectorizer: Any = None
        self.tfidf_feature_names: list[str] = []
        self.dept_coef: np.ndarray | None = None
        self.priority_coef: np.ndarray | None = None

    @property
    def is_ready(self) -> bool:
        return self._loaded

    def load_artifacts(self) -> None:
        """Load all serialized models, metadata, benchmarks, and warm up CPU inference."""
        if self._loaded:
            return

        # 1. Metadata & benchmark JSONs
        self.metadata = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
        raw_benchmark = json.loads(BENCHMARK_METRICS_PATH.read_text(encoding="utf-8"))

        # Preserve every original key while also exposing canonical PRD aliases
        # (`comparison` alongside `models`, `threshold_curve` alongside `threshold_tradeoff_curve`)
        self.benchmark_metrics = {
            **raw_benchmark,
            "comparison": raw_benchmark.get("models", {}),
            "threshold_curve": raw_benchmark.get("threshold_tradeoff_curve", []),
        }

        self.department_classes = list(self.metadata["department_classes"])
        self.priority_classes = list(self.metadata["priority_classes"])
        self.sla_mapping = dict(self.metadata["sla_mapping"])
        self.default_threshold = float(
            self.metadata.get("default_confidence_threshold", DEFAULT_THRESHOLD)
        )
        self.embedding_model_name = str(self.metadata["embedding_model"])
        self.calibration_method = str(self.metadata.get("calibration_method", "sigmoid"))

        # 2. Sample unseen batch tickets (100 rows: subject, body)
        sample_df = pd.read_csv(SAMPLE_BATCH_PATH, keep_default_na=False)
        self.sample_batch_tickets = [
            BatchSampleTicket(subject=str(row["subject"]), body=str(row["body"]))
            for _, row in sample_df.iterrows()
        ]

        # 3. Calibrated LightGBM classifiers + TF-IDF keyword explainer
        self.dept_model = joblib.load(DEPT_MODEL_PATH)
        self.priority_model = joblib.load(PRIORITY_MODEL_PATH)

        explainer_bundle = joblib.load(KEYWORD_EXPLAINER_PATH)
        self.tfidf_vectorizer = explainer_bundle["vectorizer"]
        self.tfidf_feature_names = list(explainer_bundle["feature_names"])
        self.dept_coef = np.asarray(explainer_bundle["department_coef"], dtype=np.float32)
        self.priority_coef = np.asarray(
            explainer_bundle["priority_coef"], dtype=np.float32
        )

        # 4. SentenceTransformer embedding model (offline-first, online fallback)
        try:
            self.embedder = SentenceTransformer(
                self.embedding_model_name,
                device="cpu",
                local_files_only=True,
            )
        except Exception:
            self.embedder = SentenceTransformer(
                self.embedding_model_name,
                device="cpu",
                local_files_only=False,
            )

        self._loaded = True

        # 5. Single warm-up inference so the first real request stays fast (< 100 ms)
        _ = self.predict_single(
            subject="Startup warmup check",
            body="Verifying embedding and calibrated LightGBM inference pipeline.",
            threshold=self.default_threshold,
        )

    def _ensure_ready(self) -> None:
        if not self._loaded or self.embedder is None:
            raise RuntimeError("TriageService artifacts are not loaded yet.")

    def _format_probabilities(
        self, classes: list[str], probs: np.ndarray
    ) -> list[ClassProbability]:
        return [
            ClassProbability(label=label, probability=round(float(prob), 4))
            for label, prob in zip(classes, probs)
        ]

    def _extract_signal_keywords(
        self,
        cleaned_text: str,
        dept_idx: int,
        prio_idx: int,
        top_k: int = MAX_SIGNAL_KEYWORDS,
    ) -> list[SignalKeyword]:
        """Extract top positive contributing keywords/bigrams in < 1 ms using sparse TF-IDF."""
        assert self.tfidf_vectorizer is not None
        assert self.dept_coef is not None
        assert self.priority_coef is not None

        vec = self.tfidf_vectorizer.transform([cleaned_text])
        if vec.nnz == 0:
            return []

        dept_weights = self.dept_coef[dept_idx]
        prio_weights = self.priority_coef[prio_idx]

        candidates: list[dict[str, Any]] = []
        for col_idx, tfidf_val in zip(vec.indices, vec.data):
            d_score = float(tfidf_val * dept_weights[col_idx])
            p_score = float(tfidf_val * prio_weights[col_idx])

            if d_score <= 0.0 and p_score <= 0.0:
                continue

            term = self.tfidf_feature_names[int(col_idx)]
            if d_score > 0.0 and p_score > 0.0:
                source = "both"
                combined_score = d_score + p_score
            elif d_score > 0.0:
                source = "department"
                combined_score = d_score
            else:
                source = "priority"
                combined_score = p_score

            matched = (
                re.search(rf"\b{re.escape(term)}\b", cleaned_text, flags=re.IGNORECASE)
                is not None
            )
            candidates.append(
                {
                    "term": term,
                    "score": combined_score,
                    "dept_score": max(d_score, 0.0),
                    "prio_score": max(p_score, 0.0),
                    "source": source,
                    "matched_in_text": matched,
                }
            )

        if not candidates:
            return []

        # Prioritize terms directly matched in text, ensuring both department & priority
        # signals are represented when available.
        dept_ranked = sorted(
            [c for c in candidates if c["dept_score"] > 0.0],
            key=lambda item: (item["matched_in_text"], item["dept_score"]),
            reverse=True,
        )
        prio_ranked = sorted(
            [c for c in candidates if c["prio_score"] > 0.0],
            key=lambda item: (item["matched_in_text"], item["prio_score"]),
            reverse=True,
        )
        overall_ranked = sorted(
            candidates,
            key=lambda item: (item["matched_in_text"], item["score"]),
            reverse=True,
        )

        selected_by_term: dict[str, dict[str, Any]] = {}
        for bucket in (dept_ranked[:3], prio_ranked[:3], overall_ranked):
            for item in bucket:
                if len(selected_by_term) >= top_k:
                    break
                if item["term"] not in selected_by_term:
                    selected_by_term[item["term"]] = item
            if len(selected_by_term) >= top_k:
                break

        final_items = sorted(
            selected_by_term.values(),
            key=lambda item: (item["matched_in_text"], item["score"]),
            reverse=True,
        )[:top_k]

        return [
            SignalKeyword(
                term=item["term"],
                score=round(float(item["score"]), 4),
                source=item["source"],
                matched_in_text=bool(item["matched_in_text"]),
            )
            for item in final_items
        ]

    def predict_single(
        self,
        subject: str,
        body: str,
        threshold: float = DEFAULT_THRESHOLD,
    ) -> PredictResponse:
        """Run full single-ticket triage + SLA prediction + keyword explainability."""
        self._ensure_ready()
        assert self.embedder is not None

        t0 = time.perf_counter()
        _, _, cleaned_text = prepare_ticket_text(subject, body)
        if not cleaned_text:
            raise ValueError("Cleaned ticket text cannot be empty.")

        emb = np.asarray(
            self.embedder.encode(
                [cleaned_text],
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )

        dept_proba = self.dept_model.predict_proba(emb)[0]
        prio_proba = self.priority_model.predict_proba(emb)[0]

        dept_idx = int(np.argmax(dept_proba))
        prio_idx = int(np.argmax(prio_proba))

        department = self.department_classes[dept_idx]
        priority = self.priority_classes[prio_idx]
        dept_conf = round(float(dept_proba[dept_idx]), 4)
        prio_conf = round(float(prio_proba[prio_idx]), 4)

        routing_status = (
            "auto_routed"
            if (dept_conf >= threshold and prio_conf >= threshold)
            else "manual_review"
        )
        target_sla = self.sla_mapping[priority]

        signal_keywords = self._extract_signal_keywords(cleaned_text, dept_idx, prio_idx)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return PredictResponse(
            department=department,
            dept_confidence=dept_conf,
            priority=priority,
            priority_confidence=prio_conf,
            target_sla=target_sla,
            routing_status=routing_status,
            threshold_used=round(float(threshold), 4),
            department_probabilities=self._format_probabilities(
                self.department_classes, dept_proba
            ),
            priority_probabilities=self._format_probabilities(
                self.priority_classes, prio_proba
            ),
            signal_keywords=signal_keywords,
            cleaned_text=cleaned_text,
            latency_ms=latency_ms,
        )

    def predict_batch(
        self, tickets: list[tuple[str, str]]
    ) -> BatchPredictResponse:
        """Run vectorized batch embedding + LightGBM inference returning raw probabilities."""
        self._ensure_ready()
        assert self.embedder is not None

        t0 = time.perf_counter()

        cleaned_rows: list[tuple[int, str, str, str]] = []
        for idx, (raw_subject, raw_body) in enumerate(tickets, start=1):
            c_subj, c_body, full_text = prepare_ticket_text(raw_subject, raw_body)
            if not full_text:
                raise ValueError(
                    f"Row {idx} has empty 'subject' and 'body' after text cleaning."
                )
            cleaned_rows.append((idx, c_subj, c_body, full_text))

        full_texts = [row[3] for row in cleaned_rows]
        embs = np.asarray(
            self.embedder.encode(
                full_texts,
                batch_size=EMBEDDING_BATCH_SIZE,
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )

        dept_probas = self.dept_model.predict_proba(embs)
        prio_probas = self.priority_model.predict_proba(embs)

        results: list[BatchTicketResult] = []
        for (row_idx, c_subj, c_body, _), d_proba, p_proba in zip(
            cleaned_rows, dept_probas, prio_probas
        ):
            d_idx = int(np.argmax(d_proba))
            p_idx = int(np.argmax(p_proba))
            dept_label = self.department_classes[d_idx]
            prio_label = self.priority_classes[p_idx]

            results.append(
                BatchTicketResult(
                    row_index=row_idx,
                    ticket_id=f"BATCH-{row_idx:03d}",
                    subject=c_subj,
                    body=c_body,
                    department=dept_label,
                    dept_confidence=round(float(d_proba[d_idx]), 4),
                    priority=prio_label,
                    priority_confidence=round(float(p_proba[p_idx]), 4),
                    target_sla=self.sla_mapping[prio_label],
                    department_probabilities=self._format_probabilities(
                        self.department_classes, d_proba
                    ),
                    priority_probabilities=self._format_probabilities(
                        self.priority_classes, p_proba
                    ),
                )
            )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return BatchPredictResponse(
            total_tickets=len(results),
            latency_ms=latency_ms,
            default_threshold=self.default_threshold,
            results=results,
        )

    def get_quick_presets(self) -> list[QuickPresetTicket]:
        return list(QUICK_PRESET_TICKETS)

    def get_sample_batch_tickets(self) -> list[BatchSampleTicket]:
        self._ensure_ready()
        return list(self.sample_batch_tickets)

    def get_benchmark_metrics(self) -> dict[str, Any]:
        self._ensure_ready()
        return self.benchmark_metrics


# Global singleton instance shared across FastAPI endpoints
triage_service = TriageService()
