"""Small shared utilities with no chemistry dependencies."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def stable_id(prefix: str, *parts: object, length: int = 16) -> str:
    text = "|".join("<NA>" if pd.isna(part) else str(part) for part in parts)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:length]
    return f"{prefix}_{digest}"


def empty_value() -> object:
    return pd.NA


def as_number(value: object) -> float | None:
    number = pd.to_numeric(value, errors="coerce")
    return None if pd.isna(number) else float(number)
