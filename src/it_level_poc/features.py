from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer


@dataclass(frozen=True)
class FeatureConfig:
    max_city_categories: int = 30
    max_title_features: int = 5000


class SkillsBinarizer(BaseEstimator, TransformerMixin):
    """
    Convert list-of-skills column into a sparse binary matrix using a fitted vocabulary
    of top-K frequent skills.
    """

    def __init__(self, max_features: int = 3000) -> None:
        self.max_features = max_features
        self.vocab_: dict[str, int] | None = None

    def fit(self, X, y=None):
        # X is expected to be 1d iterable of lists
        freq: dict[str, int] = {}
        for skills in X:
            for s in skills or []:
                freq[s] = freq.get(s, 0) + 1
        top = sorted(freq.items(), key=lambda kv: kv[1], reverse=True)[: self.max_features]
        self.vocab_ = {s: i for i, (s, _) in enumerate(top)}
        return self

    def transform(self, X):
        if self.vocab_ is None:
            raise RuntimeError("SkillsBinarizer is not fitted")
        n = len(X)
        m = len(self.vocab_)
        mat = np.zeros((n, m), dtype=np.float32)
        for i, skills in enumerate(X):
            for s in skills or []:
                j = self.vocab_.get(s)
                if j is not None:
                    mat[i, j] = 1.0
        return mat


def bucket_city(series: pd.Series, max_categories: int) -> pd.Series:
    """
    Keep top-N cities, bucket the rest to 'other'.
    """
    s = series.fillna("").astype(str).str.strip()
    top = s.value_counts().head(max_categories).index
    return s.where(s.isin(top), other="other")


def build_title_vectorizer(max_features: int) -> TfidfVectorizer:
    return TfidfVectorizer(
        lowercase=True,
        max_features=max_features,
        ngram_range=(1, 2),
        token_pattern=r"(?u)\\b\\w+\\b",
        min_df=2,
    )

