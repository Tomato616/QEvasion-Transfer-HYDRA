# -*- coding: utf-8 -*-
"""阶段2b：Sentence-Transformer 编码 + Logistic Regression（CPU）。
模型从 hf-mirror 镜像下载。输出与 baseline 相同格式的指标和预测。
"""
import os, json, sys
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix
from sentence_transformers import SentenceTransformer

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
RES = os.path.join(BASE, "results")
os.makedirs(RES, exist_ok=True)
CACHE = os.path.join(BASE, "model_cache")
os.makedirs(CACHE, exist_ok=True)

train = pd.read_parquet(os.path.join(DATA, "train.parquet"))
test = pd.read_parquet(os.path.join(DATA, "test.parquet"))
Q, A, CL = "question", "interview_answer", "clarity_label"
LABELS = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]

def make_text(df):
    return (df[Q].fillna("") + " [SEP] " + df[A].fillna("")).tolist()

Xtr_raw, Xte_raw = make_text(train), make_text(test)
ytr, yte = train[CL].tolist(), test[CL].tolist()

# 用 paraphrase-multilingual-MiniLM-L12-v2：中文/英文都支持，CPU 上 3448 条可接受
MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
print("LOADING MODEL:", MODEL, flush=True)
model = SentenceTransformer(MODEL, cache_folder=CACHE)
print("ENCODING TRAIN...", flush=True)
Xtr = model.encode(Xtr_raw, batch_size=64, show_progress_bar=True, convert_to_numpy=True)
print("ENCODING TEST...", flush=True)
Xte = model.encode(Xte_raw, batch_size=64, show_progress_bar=True, convert_to_numpy=True)

clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=42, solver="liblinear")
clf.fit(Xtr, ytr)
y_pred = clf.predict(Xte)

p, r, f, _ = precision_recall_fscore_support(yte, y_pred, labels=LABELS, zero_division=0)
res = {
    "accuracy": round(accuracy_score(yte, y_pred), 4),
    "macro_p": round(float(p.mean()), 4),
    "macro_r": round(float(r.mean()), 4),
    "macro_f1": round(f1_score(yte, y_pred, labels=LABELS, average="macro", zero_division=0), 4),
    "vec_dim": int(Xtr.shape[1]),
    "per_class": {lab: {"precision": round(float(p[i]),4), "recall": round(float(r[i]),4),
                         "f1": round(float(f[i]),4), "support": int(sum(1 for y in yte if y==lab))}
                  for i, lab in enumerate(LABELS)},
    "confusion": confusion_matrix(yte, y_pred, labels=LABELS).tolist(),
    "model_name": MODEL,
    "max_seq_length": model.max_seq_length,
}
with open(os.path.join(RES, "transformer_results.json"), "w", encoding="utf-8") as fo:
    json.dump(res, fo, ensure_ascii=False, indent=2)

out = pd.DataFrame({"id": test.index.astype(str), "gold": yte, "pred_transformer": y_pred})
out.to_csv(os.path.join(RES, "predictions_transformer.csv"), index=False, encoding="utf-8-sig")

# 保存编码供迁移实验复用
np.save(os.path.join(RES, "emb_train.npy"), Xtr)
np.save(os.path.join(RES, "emb_test.npy"), Xte)

print(json.dumps(res, ensure_ascii=False, indent=2))
