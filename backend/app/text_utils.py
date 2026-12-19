"""Text normalization utilities aligned 1:1 with `ml/scripts/prepare_data.py`.

Keeping identical text cleaning logic between training and inference eliminates
train-serve skew when encoding live helpdesk tickets with MiniLM and TF-IDF.
"""

from __future__ import annotations

import math
import re
import unicodedata

# PII placeholders present in the training dataset normalized to clean bracket tokens
PII_PLACEHOLDER_MAP: dict[str, str] = {
    "<tel_num>": "[PHONE]",
    "<acc_num>": "[ACCOUNT]",
    "<name>": "[NAME]",
    "<email>": "[EMAIL]",
}

HTML_BREAK_REGEX = re.compile(r"<br\s*/?>", flags=re.IGNORECASE)
CONTROL_CHAR_REGEX = re.compile(r"[\x00-\x1f\x7f\u200b-\u200d\ufeff]")
MULTISPACE_REGEX = re.compile(r"\s+")


def clean_text(value: object) -> str:
    """Normalize unicode, strip escaped newlines/HTML breaks/control chars, tidy whitespace."""
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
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
    """Build a natural, clean `full_text` string from already-cleaned subject and body."""
    if subject and body:
        if subject[-1] in ".!?:":
            return f"{subject} {body}"
        return f"{subject}. {body}"
    return subject or body


def prepare_ticket_text(subject: object, body: object) -> tuple[str, str, str]:
    """Clean subject & body individually and return `(clean_subject, clean_body, full_text)`."""
    cleaned_subject = clean_text(subject)
    cleaned_body = clean_text(body)
    full_text = combine_subject_and_body(cleaned_subject, cleaned_body)
    return cleaned_subject, cleaned_body, full_text
