from __future__ import annotations

import re

import pandas as pd


_EXPERIENCE_PATTERN = re.compile(
    r"Опыт работы.*?\b(\d+)\s*(?:years?|год(?:а|ов)?|лет)"
    r"(?:\s*(\d+)\s*(?:months?|месяц(?:а|ев)?))?",
    re.IGNORECASE | re.DOTALL,
)


def parse_salary_number(value) -> float | None:
    """
    Extract numeric salary from strings like:
    - '100 000 руб.'
    - '150000'
    - '1 500 USD'
    """
    if pd.isna(value):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip()
    if not s:
        return None
    num_str = re.sub(r"[^0-9,.\-]", "", s).replace(",", ".")
    if not num_str:
        return None
    try:
        return float(num_str)
    except ValueError:
        return None


def parse_age(value) -> float | None:
    if pd.isna(value):
        return None
    s = str(value)
    m = re.search(r"(\d+)", s)
    return float(m.group(1)) if m else None


def parse_gender(value) -> str | None:
    if pd.isna(value):
        return None
    s = str(value)
    # Usually "Мужской, 25 лет" or similar
    head = s.split(",")[0].strip().lower()
    if "муж" in head:
        return "male"
    if "жен" in head:
        return "female"
    return None


def parse_experience_months(value) -> float | None:
    if not isinstance(value, str):
        return 0.0
    m = _EXPERIENCE_PATTERN.search(value.strip())
    if not m:
        return 0.0
    years_str, months_str = m.groups()
    total = int(years_str) * 12
    if months_str:
        total += int(months_str)
    return float(total)


def parse_skills_list(value) -> list[str]:
    if pd.isna(value):
        return []
    s = str(value).strip()
    if not s:
        return []
    # common delimiters in hh exports
    parts = re.split(r"[;,/|]+", s)
    out: list[str] = []
    for p in parts:
        t = p.strip().lower()
        if not t:
            continue
        out.append(t)
    return out

