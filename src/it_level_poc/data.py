from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd


PREFERRED_ENCODINGS: tuple[str, ...] = ("utf-8", "utf-8-sig", "cp1251")


@dataclass(frozen=True)
class RawColumns:
    salary: str = "ЗП"
    gender_age: str = "Пол, возраст"
    experience: str = "Опыт (двойное нажатие для полной версии)"
    city: str = "Город"
    desired_position: str = "Ищет работу на должность:"
    last_position: str = "Последеняя/нынешняя должность"
    skills: str = "Ключевые навыки"
    education: str = "Образование и ВУЗ"


def read_hh_csv(path: Path, required_any: Iterable[str] = ()) -> pd.DataFrame:
    """
    Read hh.csv trying common Cyrillic encodings.

    Note: console may show mojibake; internal strings still work.
    """
    last_err: Exception | None = None
    for enc in PREFERRED_ENCODINGS:
        try:
            df = pd.read_csv(path, encoding=enc)
            if required_any:
                if any(col in df.columns for col in required_any):
                    return df
                continue
            return df
        except (UnicodeDecodeError, UnicodeError, ValueError) as e:
            last_err = e
            continue
    if last_err:
        raise last_err
    return pd.read_csv(path)


def drop_unnamed(df: pd.DataFrame) -> pd.DataFrame:
    return df.loc[:, ~df.columns.str.startswith("Unnamed")].copy()


def basic_clean(df: pd.DataFrame) -> pd.DataFrame:
    out = df.drop_duplicates().dropna(how="all").reset_index(drop=True)
    for col in out.select_dtypes(include=["object"]).columns:
        out[col] = out[col].astype(str).str.strip()
    return out

