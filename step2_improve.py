# -*- coding: utf-8 -*-
"""预训练模型+改进：在 ST 编码基础上拼接回答长度特征，并调类别权重。
复用 step2_transformer 保存的编码，秒级完成。"""
import os, json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix

BASE = os.path.dirname(os.path.abspath(__file__))
DATA, RES = os.path.join(BASE, "data"), os.path.join(BASE, "results")
LABELS = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]
ZH = {"Clear Reply": "明确回答", "Ambivalent": "模糊/矛盾回答", "Clear Non-Reply": "明确不回答"}

train = pd.read_parquet(os.path.join(DATA, "train.parquet"))
test = pd.read_parquet(os.path.join(DATA, "test.parquet"))
Xtr = np.load(os.path.join(RES, "emb_train.npy"))
Xte = np.load(os.path.join(RES, "emb_test.npy"))

# 改进：拼接归一化的回答长度特征
def len_feat(df):
    l = df["interview_answer"].fillna("").str.len().values.astype(float)
    l = np.log1p(l)
    l = (l - l.mean()) / (l.std() + 1e-8)
    return l.reshape(-1, 1)

Xtr2 = np.hstack([Xtr, len_feat(train)])
Xte2 = np.hstack([Xte, len_feat(test)])

# 更强的类别权重：按反频率加权
counts = train["clarity_label"].value_counts()
w = {lab: len(train) / (3.0 * counts[lab]) for lab in LABELS}
ytr = train["clarity_label"].tolist()
yte = test["clarity_label"].tolist()
clf = LogisticRegression(C=0.5, class_weight=w, max_iter=3000, random_state=42, solver="lbfgs", multi_class="multinomial")
clf.fit(Xtr2, ytr)
pred = clf.predict(Xte2)

p, r, f, _ = precision_recall_fscore_support(yte, pred, labels=LABELS, zero_division=0)
res = {
    "accuracy": round(accuracy_score(yte, pred), 4),
    "macro_p": round(float(p.mean()), 4),
    "macro_r": round(float(r.mean()), 4),
    "macro_f1": round(f1_score(yte, pred, labels=LABELS, average="macro", zero_division=0), 4),
    "vec_dim": int(Xtr2.shape[1]),
    "per_class": {lab: {"precision": round(float(p[i]),4), "recall": round(float(r[i]),4),
                         "f1": round(float(f[i]),4), "support": int(sum(1 for y in yte if y==lab))}
                  for i, lab in enumerate(LABELS)},
    "confusion": confusion_matrix(yte, pred, labels=LABELS).tolist(),
    "note": "ST编码 + 回答长度特征 + 反频率类别权重",
}
json.dump(res, open(os.path.join(RES, "improve_results.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(json.dumps(res, ensure_ascii=False, indent=2))
