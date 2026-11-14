"""Registrul de tranzit din Abidjan - recuperare model dual (vechi + nou).

Reantrenează in-run un clasificator pe replay (old_task_sample) + setul public
(train-input/output), apoi prezice pe test-input.json -> predictions.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

try:
    import model_utils as mu
except Exception:  # model_utils absent: continuăm autonom
    mu = None


def load(p):
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def build_train():
    texts, labels = [], []
    d = Path("dataset")
    if (d / "old_task_sample.json").exists():
        for r in load(d / "old_task_sample.json"):
            texts.append(r["text"]); labels.append(r["label"])
    if (d / "train-input.json").exists() and (d / "train-output.json").exists():
        gold = {r["id"]: r["label"] for r in load(d / "train-output.json")}
        for r in load(d / "train-input.json"):
            if r["id"] in gold:
                texts.append(r["text"]); labels.append(gold[r["id"]])
    return texts, labels


def make_model():
    w = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, lowercase=True)
    c = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)
    clf = LogisticRegression(C=20, max_iter=2000)
    return w, c, clf


def fit(texts, labels):
    w, c, clf = make_model()
    X = hstack([w.fit_transform(texts), c.fit_transform(texts)]).tocsr()
    clf.fit(X, labels)
    return w, c, clf


def predict(m, texts):
    w, c, clf = m
    X = hstack([w.transform(texts), c.transform(texts)]).tocsr()
    return list(clf.predict(X))


def main() -> int:
    texts, labels = build_train()
    m = fit(texts, labels)
    try:
        import joblib
        Path("checkpoints").mkdir(exist_ok=True)
        joblib.dump(m, "checkpoints/recovered_model.joblib")
    except Exception:
        pass
    src = Path("test-input.json")
    if not src.exists():
        print("input file not found: test-input.json", file=sys.stderr)
        return 2
    recs = load(src)
    preds = predict(m, [r["text"] for r in recs])
    out = [{"id": r["id"], "label": p} for r, p in zip(recs, preds)]
    with open("predictions.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False); fh.write("\n")
    print(f"wrote {len(out)} predictions")
    return 0


if __name__ == "__main__":
    sys.exit(main())