"""Phase 3A: Data Preparation & Stratified Splitting for Urgenly.

Reads the real multilingual customer support ticket dataset from Hugging Face
(`Tobi-Bueck/customer-support-tickets`, file `aa_dataset-tickets-multi-lang-5-2-50-version.csv`),
filters English tickets, cleans text noise, maps original queues/priorities to
standardized Urgenly targets (`department` and `priority`), applies stratified
subsampling for fast CPU training, performs a leakage-free 70/15/15 stratified
split, and writes:
  - ml/data/train.csv
  - ml/data/val.csv
  - ml/data/test.csv
  - ml/data/dataset_summary.json
"""

from __future__ import annotations

import json
import re
import shutil
import unicodedata
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# Configuration & Deterministic Constants
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
MAX_ROWS_FOR_CPU = 8000
TARGET_SUBSAMPLE_SIZE = 7500  # Optimal range: 6,000 - 8,000 rows for CPU laptop

HF_DATASET_REPO = "Tobi-Bueck/customer-support-tickets"
HF_DATASET_FILE = "aa_dataset-tickets-multi-lang-5-2-50-version.csv"

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "ml" / "data"
RAW_CSV_PATH = DATA_DIR / "raw_tickets.csv"
TRAIN_CSV_PATH = DATA_DIR / "train.csv"
VAL_CSV_PATH = DATA_DIR / "val.csv"
TEST_CSV_PATH = DATA_DIR / "test.csv"
SUMMARY_JSON_PATH = DATA_DIR / "dataset_summary.json"

# Target 1: 10 original queues -> 5 clean, non-overlapping English departments
DEPARTMENT_MAPPING: dict[str, str] = {
    "Technical Support": "Technical Support",
    "Product Support": "Product Support",
    "IT Support": "IT & Infrastructure",
    "Service Outages and Maintenance": "IT & Infrastructure",
    "Billing and Payments": "Billing & Payments",
    "Customer Service": "Customer Service & General",
    "Returns and Exchanges": "Customer Service & General",
    "Sales and Pre-Sales": "Customer Service & General",
    "Human Resources": "Customer Service & General",
    "General Inquiry": "Customer Service & General",
}

DEPARTMENT_ORDER: list[str] = [
    "Technical Support",
    "Customer Service & General",
    "Product Support",
    "IT & Infrastructure",
    "Billing & Payments",
]

PRIORITY_ORDER: list[str] = ["Low", "Medium", "High", "Critical"]

# Target 2: Deterministic keywords used to promote severe `high` tickets -> `Critical`.
# Rules are evaluated purely on cleaned ticket text (`full_text`) so they stay
# 100% consistent with live inference inputs (no leakage from queue/type/tags).
CRITICAL_KEYWORD_GROUPS: dict[str, list[str]] = {
    "outage_and_downtime": [
        "outage",
        "outages",
        "system down",
        "service down",
        "server down",
        "offline",
        "downtime",
        "service disruption",
        "service interruption",
        "complete disruption",
    ],
    "security_and_financial_emergency": [
        "data breach",
        "security breach",
        "unauthorized access",
        "unauthorized charge",
        "unauthorized charges",
        "unauthorized transaction",
        "unauthorized billing",
        "unauthorized payment",
        "compromised",
        "ransomware",
        "malware",
        "cyberattack",
        "intrusion",
        "phishing",
        "data leak",
        "security incident",
        "fraud",
        "fraudulent",
        "charged twice",
        "double charge",
        "double-charged",
        "duplicate charge",
        "overcharged",
        "overcharging",
    ],
    "crash_and_data_loss": [
        "crash",
        "crashes",
        "crashing",
        "crashed",
        "data loss",
        "corrupted",
        "corruption",
        "system failure",
        "fatal error",
        "complete failure",
        "total failure",
    ],
    "explicit_critical_escalation": [
        "critical",
        "emergency",
        "catastrophic",
        "mission-critical",
    ],
}

ALL_CRITICAL_KEYWORDS: list[str] = [
    kw for group in CRITICAL_KEYWORD_GROUPS.values() for kw in group
]
CRITICAL_REGEX = re.compile(
    r"\b(?:" + "|".join(re.escape(kw) for kw in ALL_CRITICAL_KEYWORDS) + r")\b",
    flags=re.IGNORECASE,
)

# PII placeholders present in the raw dataset normalized to clean bracket tokens
PII_PLACEHOLDER_MAP: dict[str, str] = {
    "<tel_num>": "[PHONE]",
    "<acc_num>": "[ACCOUNT]",
    "<name>": "[NAME]",
    "<email>": "[EMAIL]",
}

HTML_BREAK_REGEX = re.compile(r"<br\s*/?>", flags=re.IGNORECASE)
CONTROL_CHAR_REGEX = re.compile(r"[\x00-\x1f\x7f\u200b-\u200d\ufeff]")
MULTISPACE_REGEX = re.compile(r"\s+")


# ---------------------------------------------------------------------------
# Data Loading & Text Cleaning Helpers
# ---------------------------------------------------------------------------
def ensure_raw_dataset() -> Path:
    """Return local raw CSV path, downloading from Hugging Face only if absent."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if RAW_CSV_PATH.exists():
        return RAW_CSV_PATH

    from huggingface_hub import hf_hub_download

    cached_path = hf_hub_download(
        repo_id=HF_DATASET_REPO,
        filename=HF_DATASET_FILE,
        repo_type="dataset",
    )
    shutil.copy2(cached_path, RAW_CSV_PATH)
    return RAW_CSV_PATH


def clean_text(value: object) -> str:
    """Normalize unicode, strip escaped newlines/HTML breaks/control chars, tidy whitespace."""
    if value is None or pd.isna(value):
        return ""

    text = str(value)
    text = unicodedata.normalize("NFKC", text)

    # Replace literal escape sequences (e.g., '\\n' stored as two chars in CSV)
    text = (
        text.replace("\\r\\n", " ")
        .replace("\\n", " ")
        .replace("\\r", " ")
        .replace("\\t", " ")
    )

    # Replace HTML line breaks with spaces
    text = HTML_BREAK_REGEX.sub(" ", text)

    # Normalize dataset PII placeholders cleanly so they remain readable tokens
    for raw_token, clean_token in PII_PLACEHOLDER_MAP.items():
        text = re.sub(re.escape(raw_token), clean_token, text, flags=re.IGNORECASE)

    # Remove invisible / ASCII control characters (including actual newlines & tabs)
    text = CONTROL_CHAR_REGEX.sub(" ", text)

    # Collapse repeated whitespace and trim edges
    text = MULTISPACE_REGEX.sub(" ", text).strip()
    return text


def combine_subject_and_body(subject: str, body: str) -> str:
    """Build a natural, clean `full_text` string from subject and body."""
    if subject and body:
        if subject[-1] in ".!?:":
            return f"{subject} {body}"
        return f"{subject}. {body}"
    return subject or body


def assign_priority(raw_priority: str, full_text: str) -> str:
    """Map raw priority (low/medium/high) into 4 standardized levels."""
    normalized = str(raw_priority).strip().lower()
    if normalized == "low":
        return "Low"
    if normalized == "medium":
        return "Medium"
    if normalized == "high":
        if CRITICAL_REGEX.search(full_text):
            return "Critical"
        return "High"
    if normalized == "critical":
        return "Critical"
    raise ValueError(f"Unexpected raw priority value: {raw_priority!r}")


def build_safe_strata(
    df: pd.DataFrame, min_count: int = 3
) -> tuple[pd.Series, list[str]]:
    """Create combined `department__priority` strata and handle rare groups (< min_count)."""
    combined = df["department"] + "__" + df["priority"]
    counts = combined.value_counts()
    rare_strata = sorted(counts[counts < min_count].index.tolist())

    if not rare_strata:
        return combined, []

    # Fallback: collapse only rare (department, priority) pairs into their priority bucket
    safe_strata = combined.where(~combined.isin(rare_strata), df["priority"])
    return safe_strata, rare_strata


def stratified_70_15_15_split(
    df: pd.DataFrame, random_state: int = RANDOM_STATE
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    """Split dataframe into 70% train, 15% val, 15% test without data leakage."""
    strata, rare_strata = build_safe_strata(df, min_count=3)

    # Step 1: 70% Train vs 30% Temp (Val + Test)
    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        stratify=strata,
        random_state=random_state,
    )

    # Step 2: Split 30% Temp equally into 15% Val and 15% Test
    temp_strata, rare_temp = build_safe_strata(temp_df, min_count=2)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_strata,
        random_state=random_state,
    )

    all_rare = sorted(set(rare_strata + rare_temp))
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
        all_rare,
    )


def distribution_dict(series: pd.Series, order: list[str]) -> dict[str, int]:
    """Return ordered counts dictionary for JSON serialization."""
    counts = series.value_counts()
    return {label: int(counts.get(label, 0)) for label in order}


def crosstab_dict(df: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Return nested department -> priority counts dictionary."""
    ct = pd.crosstab(df["department"], df["priority"])
    result: dict[str, dict[str, int]] = {}
    for dept in DEPARTMENT_ORDER:
        result[dept] = {
            prio: int(ct.loc[dept, prio])
            if (dept in ct.index and prio in ct.columns)
            else 0
            for prio in PRIORITY_ORDER
        }
    return result


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    raw_path = ensure_raw_dataset()
    raw_df = pd.read_csv(raw_path)
    total_raw_rows = len(raw_df)

    # 1. Language filtering (English only)
    lang_counts_raw = {
        str(k): int(v)
        for k, v in raw_df["language"].fillna("missing").value_counts().items()
    }
    en_df = raw_df[raw_df["language"].fillna("").str.strip().str.lower() == "en"].copy()
    total_en_rows = len(en_df)

    # Record original English queue and priority counts before mapping
    orig_queue_counts = {
        str(k): int(v) for k, v in en_df["queue"].value_counts().items()
    }
    orig_priority_counts = {
        str(k): int(v) for k, v in en_df["priority"].value_counts().items()
    }
    missing_subject_before_clean = int(en_df["subject"].isna().sum())
    missing_body_before_clean = int(en_df["body"].isna().sum())

    # 2. Clean text columns
    en_df["subject"] = en_df["subject"].map(clean_text)
    en_df["body"] = en_df["body"].map(clean_text)

    # Drop rows where BOTH subject and body are empty
    both_empty_mask = (en_df["subject"] == "") & (en_df["body"] == "")
    dropped_both_empty = int(both_empty_mask.sum())
    en_df = en_df[~both_empty_mask].copy()

    # Combine cleaned subject + body into `full_text`
    en_df["full_text"] = [
        combine_subject_and_body(s, b)
        for s, b in zip(en_df["subject"], en_df["body"])
    ]

    # Deduplicate based on case-insensitive normalized `full_text`
    en_df["_dedup_key"] = en_df["full_text"].str.lower()
    before_dedup = len(en_df)
    en_df = en_df.drop_duplicates(subset=["_dedup_key"], keep="first").copy()
    dropped_duplicates = before_dedup - len(en_df)
    en_df = en_df.drop(columns=["_dedup_key"])

    # 3. Standardize Target 1 (`department`)
    unmapped_queues = set(en_df["queue"].dropna().unique()) - set(
        DEPARTMENT_MAPPING.keys()
    )
    if unmapped_queues:
        raise ValueError(f"Unmapped queue labels detected: {sorted(unmapped_queues)}")
    en_df["original_queue"] = en_df["queue"].astype(str).str.strip()
    en_df["department"] = en_df["original_queue"].map(DEPARTMENT_MAPPING)

    # 4. Standardize Target 2 (`priority`) into Low / Medium / High / Critical
    en_df["original_priority"] = en_df["priority"].astype(str).str.strip().str.lower()
    en_df["priority"] = [
        assign_priority(raw_p, text)
        for raw_p, text in zip(en_df["original_priority"], en_df["full_text"])
    ]

    total_clean_en_rows = len(en_df)
    clean_dept_dist_before_subsample = distribution_dict(
        en_df["department"], DEPARTMENT_ORDER
    )
    clean_prio_dist_before_subsample = distribution_dict(
        en_df["priority"], PRIORITY_ORDER
    )

    # Keep only clean, well-defined columns + deterministic ticket ID
    en_df = en_df.reset_index(drop=True)
    en_df.insert(0, "ticket_id", [f"TKT-{i + 1:05d}" for i in range(len(en_df))])
    output_columns = [
        "ticket_id",
        "subject",
        "body",
        "full_text",
        "department",
        "priority",
        "original_queue",
        "original_priority",
    ]
    clean_df = en_df[output_columns].copy()

    # 5. Stratified subsampling for CPU efficiency if clean English rows > 8,000
    subsampling_applied = False
    if len(clean_df) > MAX_ROWS_FOR_CPU:
        subsampling_applied = True
        sub_strata, _ = build_safe_strata(clean_df, min_count=2)
        working_df, _ = train_test_split(
            clean_df,
            train_size=TARGET_SUBSAMPLE_SIZE,
            stratify=sub_strata,
            random_state=RANDOM_STATE,
        )
        working_df = working_df.reset_index(drop=True)
    else:
        working_df = clean_df.copy()

    # 6. Stratified 70/15/15 Split
    train_df, val_df, test_df, rare_strata_handled = stratified_70_15_15_split(
        working_df, random_state=RANDOM_STATE
    )

    # 7. Leakage & integrity assertions
    train_texts = set(train_df["full_text"].str.lower())
    val_texts = set(val_df["full_text"].str.lower())
    test_texts = set(test_df["full_text"].str.lower())
    overlap_train_val = len(train_texts & val_texts)
    overlap_train_test = len(train_texts & test_texts)
    overlap_val_test = len(val_texts & test_texts)
    assert overlap_train_val == 0, f"Leakage between train and val: {overlap_train_val}"
    assert overlap_train_test == 0, f"Leakage between train and test: {overlap_train_test}"
    assert overlap_val_test == 0, f"Leakage between val and test: {overlap_val_test}"
    assert len(train_df) + len(val_df) + len(test_df) == len(working_df)

    # 8. Save split CSVs
    train_df.to_csv(TRAIN_CSV_PATH, index=False, encoding="utf-8")
    val_df.to_csv(VAL_CSV_PATH, index=False, encoding="utf-8")
    test_df.to_csv(TEST_CSV_PATH, index=False, encoding="utf-8")

    # 9. Save dataset_summary.json
    summary = {
        "dataset_source": {
            "platform": "Hugging Face",
            "repo_id": HF_DATASET_REPO,
            "original_filename": HF_DATASET_FILE,
            "local_raw_file": str(RAW_CSV_PATH.relative_to(ROOT_DIR)).replace("\\", "/"),
            "license": "cc-by-nc-4.0",
        },
        "row_counts": {
            "raw_total_multilingual": total_raw_rows,
            "raw_language_breakdown": lang_counts_raw,
            "english_raw": total_en_rows,
            "english_missing_subject_filled_empty": missing_subject_before_clean,
            "english_missing_body_filled_empty": missing_body_before_clean,
            "dropped_both_subject_and_body_empty": dropped_both_empty,
            "dropped_exact_text_duplicates": dropped_duplicates,
            "english_clean_total": total_clean_en_rows,
            "subsampling_applied": subsampling_applied,
            "final_working_dataset_total": len(working_df),
            "splits": {
                "train": len(train_df),
                "val": len(val_df),
                "test": len(test_df),
                "train_pct": round(len(train_df) / len(working_df) * 100, 2),
                "val_pct": round(len(val_df) / len(working_df) * 100, 2),
                "test_pct": round(len(test_df) / len(working_df) * 100, 2),
            },
        },
        "label_mappings": {
            "department_mapping": DEPARTMENT_MAPPING,
            "original_english_queue_counts": orig_queue_counts,
            "priority_mapping": {
                "original_english_priority_counts": orig_priority_counts,
                "rules": {
                    "low": "Low",
                    "medium": "Medium",
                    "high_without_critical_signal": "High",
                    "high_with_critical_signal": "Critical",
                },
                "critical_promotion_logic": (
                    "Rows with original_priority == 'high' whose cleaned full_text "
                    "matches any word-boundary keyword/phrase in critical_keyword_groups "
                    "(case-insensitive) are promoted to 'Critical'; remaining 'high' rows "
                    "stay 'High'."
                ),
                "critical_keyword_groups": CRITICAL_KEYWORD_GROUPS,
            },
        },
        "distributions": {
            "before_subsampling_clean_en": {
                "department": clean_dept_dist_before_subsample,
                "priority": clean_prio_dist_before_subsample,
            },
            "final_working_dataset": {
                "department": distribution_dict(
                    working_df["department"], DEPARTMENT_ORDER
                ),
                "priority": distribution_dict(working_df["priority"], PRIORITY_ORDER),
                "department_x_priority": crosstab_dict(working_df),
            },
            "train": {
                "department": distribution_dict(
                    train_df["department"], DEPARTMENT_ORDER
                ),
                "priority": distribution_dict(train_df["priority"], PRIORITY_ORDER),
                "department_x_priority": crosstab_dict(train_df),
            },
            "val": {
                "department": distribution_dict(val_df["department"], DEPARTMENT_ORDER),
                "priority": distribution_dict(val_df["priority"], PRIORITY_ORDER),
                "department_x_priority": crosstab_dict(val_df),
            },
            "test": {
                "department": distribution_dict(
                    test_df["department"], DEPARTMENT_ORDER
                ),
                "priority": distribution_dict(test_df["priority"], PRIORITY_ORDER),
                "department_x_priority": crosstab_dict(test_df),
            },
        },
        "split_integrity": {
            "random_state": RANDOM_STATE,
            "stratification_key": "department__priority",
            "rare_strata_fallback_triggered": rare_strata_handled,
            "overlap_train_val": overlap_train_val,
            "overlap_train_test": overlap_train_test,
            "overlap_val_test": overlap_val_test,
            "zero_data_leakage_verified": True,
        },
        "text_length_stats_chars": {
            "min": int(working_df["full_text"].str.len().min()),
            "median": int(working_df["full_text"].str.len().median()),
            "mean": round(float(working_df["full_text"].str.len().mean()), 1),
            "max": int(working_df["full_text"].str.len().max()),
        },
    }

    SUMMARY_JSON_PATH.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # -----------------------------------------------------------------------
    # Console Report Output
    # -----------------------------------------------------------------------
    print("=" * 76)
    print("URGENLY PHASE 3A — DATA PREPARATION & STRATIFIED SPLITTING REPORT")
    print("=" * 76)
    print(f"Source Dataset       : {HF_DATASET_REPO} ({HF_DATASET_FILE})")
    print(f"Raw Multilingual Rows: {total_raw_rows:,} {lang_counts_raw}")
    print(f"English Raw Rows     : {total_en_rows:,}")
    print(f"Missing Subject Fill : {missing_subject_before_clean:,} (filled with '')")
    print(f"Dropped Both Empty   : {dropped_both_empty:,}")
    print(f"Dropped Duplicates   : {dropped_duplicates:,}")
    print(f"Clean English Rows   : {total_clean_en_rows:,}")
    print(
        f"Subsampling Applied  : {subsampling_applied} -> Final Working Rows: {len(working_df):,}"
    )
    print(
        f"Splits (70/15/15)    : Train={len(train_df):,} | Val={len(val_df):,} | Test={len(test_df):,}"
    )
    print(
        f"Leakage Check        : train∩val={overlap_train_val}, train∩test={overlap_train_test}, val∩test={overlap_val_test} (PASS)"
    )
    print(f"Rare Strata Fallback : {rare_strata_handled or 'None needed'}")

    print("\n--- DEPARTMENT DISTRIBUTION (TRAIN / VAL / TEST) ---")
    dept_table = pd.DataFrame(
        {
            "Train": [distribution_dict(train_df["department"], DEPARTMENT_ORDER)[d] for d in DEPARTMENT_ORDER],
            "Train %": [round(distribution_dict(train_df["department"], DEPARTMENT_ORDER)[d] / len(train_df) * 100, 2) for d in DEPARTMENT_ORDER],
            "Val": [distribution_dict(val_df["department"], DEPARTMENT_ORDER)[d] for d in DEPARTMENT_ORDER],
            "Val %": [round(distribution_dict(val_df["department"], DEPARTMENT_ORDER)[d] / len(val_df) * 100, 2) for d in DEPARTMENT_ORDER],
            "Test": [distribution_dict(test_df["department"], DEPARTMENT_ORDER)[d] for d in DEPARTMENT_ORDER],
            "Test %": [round(distribution_dict(test_df["department"], DEPARTMENT_ORDER)[d] / len(test_df) * 100, 2) for d in DEPARTMENT_ORDER],
            "Total": [distribution_dict(working_df["department"], DEPARTMENT_ORDER)[d] for d in DEPARTMENT_ORDER],
        },
        index=DEPARTMENT_ORDER,
    )
    print(dept_table.to_string())

    print("\n--- PRIORITY DISTRIBUTION (TRAIN / VAL / TEST) ---")
    prio_table = pd.DataFrame(
        {
            "Train": [distribution_dict(train_df["priority"], PRIORITY_ORDER)[p] for p in PRIORITY_ORDER],
            "Train %": [round(distribution_dict(train_df["priority"], PRIORITY_ORDER)[p] / len(train_df) * 100, 2) for p in PRIORITY_ORDER],
            "Val": [distribution_dict(val_df["priority"], PRIORITY_ORDER)[p] for p in PRIORITY_ORDER],
            "Val %": [round(distribution_dict(val_df["priority"], PRIORITY_ORDER)[p] / len(val_df) * 100, 2) for p in PRIORITY_ORDER],
            "Test": [distribution_dict(test_df["priority"], PRIORITY_ORDER)[p] for p in PRIORITY_ORDER],
            "Test %": [round(distribution_dict(test_df["priority"], PRIORITY_ORDER)[p] / len(test_df) * 100, 2) for p in PRIORITY_ORDER],
            "Total": [distribution_dict(working_df["priority"], PRIORITY_ORDER)[p] for p in PRIORITY_ORDER],
        },
        index=PRIORITY_ORDER,
    )
    print(prio_table.to_string())

    print("\n--- 4 REAL EXAMPLES FROM train.csv (1 PER PRIORITY LEVEL) ---")
    for prio in PRIORITY_ORDER:
        # Prefer a row with a non-empty subject for clearest visual inspection
        candidates = train_df[
            (train_df["priority"] == prio) & (train_df["subject"] != "")
        ]
        row = candidates.iloc[0] if len(candidates) > 0 else train_df[train_df["priority"] == prio].iloc[0]
        preview_text = (
            row["full_text"][:260] + "..."
            if len(row["full_text"]) > 260
            else row["full_text"]
        )
        print(f"\n[{prio.upper()}] {row['ticket_id']} | Dept: {row['department']} (orig queue: {row['original_queue']} | orig prio: {row['original_priority']})")
        print(f"  Subject  : {row['subject']}")
        print(f"  Full Text: {preview_text}")

    print("\nOutputs written:")
    for path in (TRAIN_CSV_PATH, VAL_CSV_PATH, TEST_CSV_PATH, SUMMARY_JSON_PATH):
        print(f"  - {path.relative_to(ROOT_DIR)} ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
