"""TF-IDF + logistic regression baseline. Tuned on source validation only."""
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from prep import LABELS


class TfidfLR:
    def __init__(self, C=1.0):
        # word n-grams + character n-grams (characters help with spelling variation)
        self.word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2,
                                    sublinear_tf=True, lowercase=True)
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                                    sublinear_tf=True, lowercase=True)
        self.clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")

    def _x(self, texts, fit=False):
        if fit:
            return hstack([self.word.fit_transform(texts), self.char.fit_transform(texts)]).tocsr()
        return hstack([self.word.transform(texts), self.char.transform(texts)]).tocsr()

    def fit(self, texts, labels):
        self.clf.fit(self._x(texts, fit=True), labels)
        return self

    def predict(self, texts):
        return self.clf.predict(self._x(texts))


def evaluate(y_true, y_pred, name):
    return {"eval_set": name,
            "n": len(y_true),
            "macro_f1": round(f1_score(y_true, y_pred, average="macro", labels=LABELS), 4),
            "accuracy": round(accuracy_score(y_true, y_pred), 4)}


def run_baseline(train, val, eval_sets):
    """Pick C on source validation, then evaluate on every eval set."""
    best_C, best_f1 = None, -1
    for C in [0.25, 0.5, 1, 2, 4, 8]:
        m = TfidfLR(C).fit(train.text, train.label)
        f1 = f1_score(val.label, m.predict(val.text), average="macro")
        print(f"  C={C:<5} source-val macro-F1={f1:.4f}")
        if f1 > best_f1:
            best_C, best_f1 = C, f1
    print(f"Chosen C={best_C}")
    model = TfidfLR(best_C).fit(train.text, train.label)

    results, reports = [], {}
    for name, d in eval_sets.items():
        pred = model.predict(d.text)
        results.append(evaluate(d.label, pred, name))
        reports[name] = (classification_report(d.label, pred, labels=LABELS, digits=3),
                         pd.DataFrame(confusion_matrix(d.label, pred, labels=LABELS),
                                      index=[f"true_{l}" for l in LABELS],
                                      columns=[f"pred_{l}" for l in LABELS]))
    return model, pd.DataFrame(results), reports
