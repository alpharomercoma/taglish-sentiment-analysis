"""Sanity-floor baselines: majority class and TF-IDF + Logistic Regression.

If the fine-tuned transformer doesn't clearly beat these, something is wrong
with the setup. Model selection never uses the test numbers here; they are
recorded for the final report only.
"""

import json
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline, make_union

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"


def scores(y_true, y_pred):
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "macro_f1": round(f1_score(y_true, y_pred, average="macro"), 4),
        "weighted_f1": round(f1_score(y_true, y_pred, average="weighted"), 4),
    }


def main():
    train = pd.read_parquet(DATA / "train.parquet")
    val = pd.read_parquet(DATA / "val.parquet")
    test = pd.read_parquet(DATA / "test.parquet")
    results = {}

    dummy = DummyClassifier(strategy="most_frequent").fit(train.text, train.label)
    results["majority"] = {
        "val": scores(val.label, dummy.predict(val.text)),
        "test": scores(test.label, dummy.predict(test.text)),
    }

    features = make_union(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2,
                        sublinear_tf=True, max_features=300_000),
    )
    best = None
    for c in (0.25, 1.0, 4.0):
        clf = make_pipeline(features, LogisticRegression(
            C=c, class_weight="balanced", max_iter=3000, n_jobs=-1))
        clf.fit(train.text, train.label)
        v = scores(val.label, clf.predict(val.text))
        print(f"[baseline] tfidf+logreg C={c}: val {v}")
        if best is None or v["macro_f1"] > best[1]["macro_f1"]:
            best = (c, v, clf)
    c, v, clf = best
    results["tfidf_logreg"] = {
        "C": c, "val": v, "test": scores(test.label, clf.predict(test.text)),
    }

    out = ROOT / "reports" / "baselines.json"
    out.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    print(f"[baseline] written to {out}")


if __name__ == "__main__":
    main()
