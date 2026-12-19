# -*- coding: utf-8 -*-
"""阶段4：跨场景迁移。数据集 QNLI。
字段适配器把两个数据集统一到 {text_a, text_b, label, group}。
三组设置：直接复用 / 迁移集基线 / 适配后联合训练。
"""
import os, json
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
RES = os.path.join(BASE, "results")
os.makedirs(RES, exist_ok=True)

# ---------- 字段适配器 ----------
def adapt_qevasion(df):
    """QEvasion: text_a=question, text_b=interview_answer, 三分类 clarity。
       二值映射：Clear Reply -> 1(正面回应), 其余 -> 0(未正面回应)。"""
    out = pd.DataFrame({
        "text_a": df["question"].fillna(""),
        "text_b": df["interview_answer"].fillna(""),
        "label3": df["clarity_label"],
        "label2": df["clarity_label"].map(lambda x: 1 if x == "Clear Reply" else 0),
        "group": df["president"].fillna("unknown"),
    })
    return out

def adapt_qnli(df):
    """QNLI: text_a=question, text_b=sentence。
       label=0(entailment,包含答案) -> 1(正面回应); label=1 -> 0。"""
    lab = pd.to_numeric(df["label"], errors="coerce").fillna(1).astype(int)
    out = pd.DataFrame({
        "text_a": df["question"].fillna(""),
        "text_b": df["sentence"].fillna(""),
        "label2": (lab == 0).astype(int),
        "group": "qnli",
    })
    return out

def text_of(df):
    return (df["text_a"] + " [SEP] " + df["text_b"]).tolist()

qe = pd.read_parquet(os.path.join(DATA, "train.parquet"))
qe_ada = adapt_qevasion(qe)
qnli_tr = adapt_qnli(pd.read_parquet(os.path.join(DATA, "qnli_train.parquet")))
qnli_va = adapt_qnli(pd.read_parquet(os.path.join(DATA, "qnli_valid.parquet")))

# CPU 上采样：QEvasion 用全量 3448；QNLI 采样 4000 训练 / 800 测试
rng = np.random.RandomState(42)
qnli_tr = qnli_tr.sample(n=4000, random_state=42).reset_index(drop=True)
qnli_va = qnli_va.sample(n=800, random_state=42).reset_index(drop=True)

X_qe, y_qe3 = text_of(qe_ada), qe_ada["label3"].tolist()
y_qe2 = qe_ada["label2"].tolist()
X_qn_tr, y_qn_tr = text_of(qnli_tr), qnli_tr["label2"].tolist()
X_qn_va, y_qn_va = text_of(qnli_va), qnli_va["label2"].tolist()

def score(y, p):
    pc, rc, fc, _ = precision_recall_fscore_support(y, p, average="binary", zero_division=0)
    return {"accuracy": round(accuracy_score(y, p), 4),
            "macro_f1": round(f1_score(y, p, average="macro", zero_division=0), 4),
            "precision": round(float(pc), 4), "recall": round(float(rc), 4),
            "f1": round(float(fc), 4)}

results = {}

# 设置1：原方法直接迁移。QEvasion 三分类模型直接预测 QNLI（标签空间不同，看是否可用）
vec1 = TfidfVectorizer(ngram_range=(1, 2), max_features=30000, min_df=2,
                       sublinear_tf=True, strip_accents="unicode")
Xq1 = vec1.fit_transform(X_qe)
Xn1 = vec1.transform(X_qn_va)
clf1 = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000,
                          random_state=42, solver="liblinear").fit(Xq1, y_qe3)
pred3 = clf1.predict(Xn1)
# 三分类 -> 二值：Clear Reply=1，其余=0
pred_bin = [1 if p == "Clear Reply" else 0 for p in pred3]
results["direct_transfer"] = score(y_qn_va, pred_bin)
results["direct_transfer"]["note"] = "QEvasion三分类模型直接预测QNLI；Clear Reply映射为正面回应，其余为非正面"
results["direct_transfer"]["pred_dist"] = {str(k): int(v) for k, v in pd.Series(pred3).value_counts().items()}

# 设置2：迁移集基线。只用 QNLI 自己训练测试
vec2 = TfidfVectorizer(ngram_range=(1, 2), max_features=30000, min_df=2,
                       sublinear_tf=True, strip_accents="unicode")
Xn2tr = vec2.fit_transform(X_qn_tr)
Xn2va = vec2.transform(X_qn_va)
clf2 = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000,
                          random_state=42, solver="liblinear").fit(Xn2tr, y_qn_tr)
pred2 = clf2.predict(Xn2va)
results["target_baseline"] = score(y_qn_va, pred2)
results["target_baseline"]["note"] = "QNLI自训练自测试，作为迁移效果上限参照"

# 设置3：适配后训练。QEvasion(二值) + QNLI 联合训练，QNLI 测试
vec3 = TfidfVectorizer(ngram_range=(1, 2), max_features=30000, min_df=2,
                       sublinear_tf=True, strip_accents="unicode")
Xcomb = vec3.fit_transform(X_qe + X_qn_tr)
ycomb = y_qe2 + y_qn_tr
Xn3va = vec3.transform(X_qn_va)
clf3 = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000,
                          random_state=42, solver="liblinear").fit(Xcomb, ycomb)
pred3b = clf3.predict(Xn3va)
results["adapted"] = score(y_qn_va, pred3b)
results["adapted"]["note"] = "QEvasion二值标签与QNLI联合训练后，在QNLI测试"

# 配置：字段映射
config = {
    "source_dataset": "QEvasion (ailsntua/QEvasion)",
    "target_dataset": "QNLI (GLUE, nyu-mll/glue)",
    "unified_schema": ["text_a", "text_b", "label", "group"],
    "source_adapter": {
        "text_a": "question", "text_b": "interview_answer",
        "label_3class": "clarity_label", "group": "president",
        "label_to_binary": {"Clear Reply": 1, "Ambivalent": 0, "Clear Non-Reply": 0},
    },
    "target_adapter": {
        "text_a": "question", "text_b": "sentence",
        "label_original": {"0": "entailment", "1": "not_entailment"},
        "label_to_binary": {"0": 1, "1": 0}, "group": "constant_qnli",
    },
    "sample_sizes": {"qe_train": len(X_qe), "qnli_train": len(X_qn_tr), "qnli_test": len(X_qn_va)},
    "reusable_components": ["字段适配器结构", "TF-IDF向量化流程", "LR分类器", "指标计算函数"],
    "modified_assumptions": [
        "标签空间：源为三分类，目标为二分类，需显式标签映射",
        "文本长度：QNLI句子远短于访谈回答，max_features需重新评估",
        "类别语义：QEvasion的'正面回应'与QNLI的'entailment'仅近似对应，非严格等价",
    ],
}
json.dump({"results": results, "config": config},
          open(os.path.join(RES, "transfer_results.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
print(json.dumps(results, ensure_ascii=False, indent=2))
