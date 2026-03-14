from __future__ import annotations

import re


IT_TITLE_PATTERN = re.compile(
    r"(разработчик|developer|программист|software|backend|frontend|fullstack|python|java|golang|go\b|c\\+\\+|c#|js\\b|javascript|php|ios|android|qa|тестировщик)",
    re.IGNORECASE,
)

JUNIOR_PATTERN = re.compile(r"(junior|intern|стажер|стажёр|trainee)", re.IGNORECASE)
SENIOR_PATTERN = re.compile(r"(senior|lead|team lead|тимлид|архитектор|главн)", re.IGNORECASE)
MIDDLE_PATTERN = re.compile(r"(middle)", re.IGNORECASE)


def is_it_resume(title: str | None) -> bool:
    if not title:
        return False
    return bool(IT_TITLE_PATTERN.search(title))


def infer_level_from_title(title: str | None) -> str | None:
    if not title:
        return None
    if JUNIOR_PATTERN.search(title):
        return "junior"
    if SENIOR_PATTERN.search(title):
        return "senior"
    if MIDDLE_PATTERN.search(title):
        return "middle"
    return None


def infer_level_from_experience_months(months: float | None) -> str | None:
    if months is None:
        return None
    try:
        m = float(months)
    except (TypeError, ValueError):
        return None
    if m <= 0:
        return None
    if m < 24:
        return "junior"
    if m <= 60:
        return "middle"
    return "senior"


def infer_level(title: str | None, exp_months: float | None) -> str | None:
    """
    Heuristic label:
    - title wins if it explicitly indicates level
    - else fallback to experience buckets
    """
    by_title = infer_level_from_title(title)
    if by_title:
        return by_title
    return infer_level_from_experience_months(exp_months)

