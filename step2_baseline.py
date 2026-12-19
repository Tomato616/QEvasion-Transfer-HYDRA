# -*- coding: utf-8 -*-
"""阶段2a：多数类基线 + TF-IDF+LR（两组特征）。不依赖 torch。"""
import os, json, re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
RES = os.path.join(BASE, "results")
os.makedirs(RES, exist_ok=True)

train = pd.read_parquet(os.path.join(DATA, "train.parquet"))
test = pd.read_parquet(os.path.join(DATA, "test.parquet"))

Q, A, CL = "question", "interview_answer", "clarity_label"
LABELS = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]

def make_text(df):
    return (df[Q].fillna("") + " [SEP] " + df[A].fillna("")).tolist()

Xtr_raw, Xte_raw = make_text(train), make_text(test)
ytr, yte = train[CL].tolist(), test[CL].tolist()

def metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, zero_division=0)
    return {
        "accuracy": round(acc, 4),
        "macro_p": round(float(p.mean()), 4),
        "macro_r": round(float(r.mean()), 4),
        "macro_f1": round(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0), 4),
        "per_class": {lab: {"precision": round(float(p[i]),4), "recall": round(float(r[i]),4),
                             "f1": round(float(f[i]),4), "support": int(sum(1 for y in y_true if y==lab))}
                      for i, lab in enumerate(LABELS)},
        "confusion": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
    }

results = {}
preds_store = {}

# 1) 多数类基线
major = train[CL].value_counts().idxmax()
y_pred_major = [major] * len(yte)
results["majority"] = metrics(yte, y_pred_major)
preds_store["majority"] = y_pred_major

# 2) TF-IDF + LR（两组特征）
for name, ngram, max_features in [("tfidf_unigram", (1,1), 20000),
                                  ("tfidf_uni_bigram", (1,2), 30000)]:
    vec = TfidfVectorizer(ngram_range=ngram, max_features=max_features, sublinear_tf=True,
                          min_df=2, strip_accents="unicode")
    Xtr = vec.fit_transform(Xtr_raw)
    Xte = vec.transform(Xte_raw)
    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=42, solver="liblinear")
    clf.fit(Xtr, ytr)
    y_pred = clf.predict(Xte)
    results[name] = metrics(yte, y_pred)
    results[name]["vec_dim"] = int(Xtr.shape[1])
    preds_store[name] = y_pred

with open(os.path.join(RES, "baseline_results.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

# 保存预测（供后面合并）
out = test[["question", "interview_answer", CL]].copy()
out.insert(0, "id", test.index.astype(str))
out["gold"] = yte
for name, yp in preds_store.items():
    out["pred_" + name] = yp
out.to_csv(os.path.join(RES, "predictions_baseline.csv"), index=False, encoding="utf-8-sig")

print(json.dumps(results, ensure_ascii=False, indent=2))
