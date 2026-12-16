"""Resume-category classifier trained on the Kaggle resume dataset."""
from __future__ import annotations

import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

_URL = re.compile(r"https?://\S+|www\.\S+|\S+@\S+")
_NON = re.compile(r"[^a-z0-9+#.\s]")


def clean_text(text: str) -> str:
    t = _URL.sub(" ", str(text).lower())
    t = _NON.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip()


class ResumeClassifier:
    """TF-IDF + Random Forest by default.

    Random Forest was chosen in ``notebooks/02_model_comparison.ipynb``: on a held-out test set it beat the
    Logistic Regression used before by about 10 accuracy points (paired-bootstrap 95% CI excludes 0).
    Pass ``algorithm="logistic_regression"`` for the lighter linear model.
    """

    def __init__(self, algorithm: str = "random_forest") -> None:
        if algorithm not in ("random_forest", "logistic_regression"):
            raise ValueError("algorithm must be 'random_forest' or 'logistic_regression'")
        self.algorithm = algorithm
        self.vec: TfidfVectorizer | None = None
        self.clf = None

    @property
    def classes(self) -> list[str]:
        return list(self.clf.classes_) if self.clf is not None else []

    def _new(self):
        vec = TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2), min_df=2, max_features=30000,
                              sublinear_tf=True, stop_words="english")
        if self.algorithm == "logistic_regression":
            return vec, LogisticRegression(max_iter=600, C=8.0)
        # max_features=0.05: each split looks at 5% of the 30,000 text features (tuned in the notebook)
        return vec, RandomForestClassifier(n_estimators=150, max_features=0.05, random_state=42, n_jobs=-1)

    def fit(self, resumes: pd.DataFrame, evaluate: bool = True) -> dict:
        metrics: dict = {"algorithm": self.algorithm, "n_resumes": int(len(resumes)), "n_categories": int(resumes["category"].nunique())}
        if evaluate:
            try:
                tr, te = train_test_split(resumes, test_size=0.2, random_state=42, stratify=resumes["category"])
            except ValueError:
                tr, te = train_test_split(resumes, test_size=0.2, random_state=42)
            vec, clf = self._new()
            clf.fit(vec.fit_transform(tr["text"]), tr["category"])
            pred = clf.predict(vec.transform(te["text"]))
            proba = clf.predict_proba(vec.transform(te["text"]))
            top3 = np.argsort(-proba, axis=1)[:, :3]
            cls = np.array(clf.classes_)
            metrics.update(
                accuracy=round(float(accuracy_score(te["category"], pred)), 4),
                macro_f1=round(float(f1_score(te["category"], pred, average="macro")), 4),
                top3_accuracy=round(float(np.mean([y in cls[t] for y, t in zip(te["category"], top3)])), 4),
                test_size=int(len(te)))
        self.vec, self.clf = self._new()
        self.clf.fit(self.vec.fit_transform(resumes["text"]), resumes["category"])
        return metrics

    def predict_proba(self, text: str) -> np.ndarray:
        return self.clf.predict_proba(self.vec.transform([text]))[0]

    def save(self, path: str | Path) -> None:
        joblib.dump({"vec": self.vec, "clf": self.clf, "algorithm": self.algorithm}, path, compress=3)

    @classmethod
    def load(cls, path: str | Path) -> "ResumeClassifier":
        d = joblib.load(path)
        obj = cls(d.get("algorithm", "logistic_regression"))
        obj.vec, obj.clf = d["vec"], d["clf"]
        return obj
