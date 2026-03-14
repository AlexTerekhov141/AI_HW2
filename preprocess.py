"""
Preprocess hh.ru dataset for IT level classification (junior/middle/senior).

Usage:
    python it_level_poc/preprocess.py AI_Hw/hh.csv -o it_level_poc/data

Outputs:
    - <out>/processed/X.csv
    - <out>/processed/y.csv
    - <out>/processed/meta.txt
    - <out>/processed/plots/class_balance.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

_PKG_ROOT = Path(__file__).resolve().parent / "src"
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from it_level_poc.data import RawColumns, basic_clean, drop_unnamed, read_hh_csv
from it_level_poc.labeling import infer_level, is_it_resume
from it_level_poc.parsing import (
    parse_age,
    parse_experience_months,
    parse_gender,
    parse_salary_number,
    parse_skills_list,
)
from it_level_poc.features import bucket_city
from it_level_poc.viz import plot_class_balance


def build_dataset(df: pd.DataFrame, cols: RawColumns) -> tuple[pd.DataFrame, pd.Series]:
    # Choose a title column: desired_position preferred, fallback to last_position
    title = None
    if cols.desired_position in df.columns:
        title = df[cols.desired_position].astype(str)
    elif cols.last_position in df.columns:
        title = df[cols.last_position].astype(str)
    else:
        raise ValueError("No title column found in CSV for IT filtering.")

    exp = df[cols.experience] if cols.experience in df.columns else pd.Series([None] * len(df))

    exp_months = exp.apply(parse_experience_months)
    level = [infer_level(t, e) for t, e in zip(title.tolist(), exp_months.tolist())]

    mask_it = title.apply(lambda t: is_it_resume(t))
    out = df.loc[mask_it].copy()
    out = out.reset_index(drop=True)

    # recompute level/exp after filtering for consistent indices
    title_f = title.loc[mask_it].reset_index(drop=True)
    exp_f = exp.loc[mask_it].reset_index(drop=True)
    exp_months_f = exp_f.apply(parse_experience_months)
    y = pd.Series(
        [infer_level(t, e) for t, e in zip(title_f.tolist(), exp_months_f.tolist())],
        name="level",
    )

    # drop unlabeled
    keep = y.notna()
    out = out.loc[keep].reset_index(drop=True)
    y = y.loc[keep].reset_index(drop=True)
    title_f = title_f.loc[keep].reset_index(drop=True)
    exp_months_f = exp_months_f.loc[keep].reset_index(drop=True)

    # Features
    X = pd.DataFrame(index=out.index)
    if cols.salary in out.columns:
        X["salary"] = out[cols.salary].apply(parse_salary_number)
    else:
        X["salary"] = None

    if cols.gender_age in out.columns:
        X["age"] = out[cols.gender_age].apply(parse_age)
        X["gender"] = out[cols.gender_age].apply(parse_gender)
    else:
        X["age"] = None
        X["gender"] = None

    X["experience_months"] = exp_months_f
    X["title"] = title_f

    if cols.city in out.columns:
        X["city"] = bucket_city(out[cols.city], max_categories=30)
    else:
        X["city"] = "other"

    if cols.skills in out.columns:
        X["skills"] = out[cols.skills].apply(parse_skills_list)
    else:
        X["skills"] = [[] for _ in range(len(out))]

    return X, y


def main() -> int:
    parser = argparse.ArgumentParser(description="Preprocess hh.csv for IT level classification.")
    parser.add_argument("input_file", type=str, help="Path to hh.csv")
    parser.add_argument("-o", "--output-dir", type=str, default="it_level_poc/data")
    args = parser.parse_args()

    inp = Path(args.input_file)
    if not inp.exists():
        print(f"Input file not found: {inp}", file=sys.stderr)
        return 2

    cols = RawColumns()
    df = read_hh_csv(inp, required_any=(cols.salary, cols.gender_age, cols.experience))
    df = drop_unnamed(df)
    df = basic_clean(df)

    X, y = build_dataset(df, cols)
    if y.nunique() < 2:
        raise ValueError("Not enough class diversity after labeling. Check labeling rules or input data.")

    out_root = Path(args.output_dir) / "processed"
    out_root.mkdir(parents=True, exist_ok=True)
    X.to_csv(out_root / "X.csv", index=False)
    y.to_csv(out_root / "y.csv", index=False)
    with open(out_root / "meta.txt", "w", encoding="utf-8") as f:
        f.write(f"n_samples={len(X)}\n")
        f.write(f"classes={sorted(y.unique().tolist())}\n")
        f.write(f"class_counts={y.value_counts().to_dict()}\n")

    plot_class_balance(y, out_root / "plots" / "class_balance.png")
    print(f"Saved: {out_root / 'X.csv'}")
    print(f"Saved: {out_root / 'y.csv'}")
    print("Class counts:", y.value_counts().to_dict())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

