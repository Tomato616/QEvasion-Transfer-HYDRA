# -*- coding: utf-8 -*-
"""阶段1：数据理解与 EDA。输出表1统计 + 两张图 + 段落文字。"""
import os, json, re
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
FIG = os.path.join(BASE, "figures")
RES = os.path.join(BASE, "results")
os.makedirs(FIG, exist_ok=True)
os.makedirs(RES, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

train = pd.read_parquet(os.path.join(DATA, "train.parquet"))
test = pd.read_parquet(os.path.join(DATA, "test.parquet"))

Q = "question"
A = "interview_answer"
CL = "clarity_label"
EV = "evasion_label"

def char_len(s):
    return 0 if pd.isna(s) else len(str(s))

def stats(df):
    return {
        "n": len(df),
        "missing_q": int(df[Q].isna().sum()),
        "missing_a": int(df[A].isna().sum()),
        "missing_clarity": int(df[CL].isna().sum()),
        "missing_evasion": int(df[EV].isna().sum()),
        "avg_q": round(df[Q].fillna("").map(char_len).mean(), 1),
        "avg_a": round(df[A].fillna("").map(char_len).mean(), 1),
    }

st = {"train": stats(train), "test": stats(test)}

# 类别分布
clarity_order = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]
evasion_order = ["Explicit", "Implicit", "Dodging", "General", "Deflection",
                 "Partial/half-answer", "Declining to answer", "Claims ignorance", "Clarification"]

cl_counts = train[CL].value_counts().reindex(clarity_order).fillna(0).astype(int)
ev_counts = train[EV].value_counts().reindex(evasion_order).fillna(0).astype(int)

st["clarity_counts"] = cl_counts.to_dict()
st["evasion_counts"] = ev_counts.to_dict()
st["clarity_ratio"] = {k: round(v / len(train) * 100, 1) for k, v in cl_counts.items()}

# 长度按 clarity 分组
train["_qlen"] = train[Q].fillna("").map(char_len)
train["_alen"] = train[A].fillna("").map(char_len)

st["len_by_clarity"] = {}
for c in clarity_order:
    sub = train[train[CL] == c]
    st["len_by_clarity"][c] = {
        "n": len(sub),
        "avg_q": round(sub["_qlen"].mean(), 1),
        "avg_a": round(sub["_alen"].mean(), 1),
        "median_a": round(sub["_alen"].median(), 1),
    }

# 来源分布与泄漏风险
st["n_president"] = int(train["president"].nunique())
st["n_title"] = int(train["title"].nunique())
st["top_presidents"] = train["president"].value_counts().head(5).to_dict()
# 同一 interview_question 是否跨 train/test 重复
trq = set(train["interview_question"].dropna().astype(str))
teq = set(test["interview_question"].dropna().astype(str))
st["overlap_interview_question"] = len(trq & teq)
trqa = set(zip(train[Q].dropna().astype(str), train[A].dropna().astype(str)))
teqa = set(zip(test[Q].dropna().astype(str), test[A].dropna().astype(str)))
st["overlap_qa_pair"] = len(trqa & teqa)

# ---------------- 图1：类别分布 ----------------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
colors = ["#4C78A8", "#F58518", "#54A24B"]
axes[0].bar(range(len(cl_counts)), cl_counts.values, color=colors)
axes[0].set_xticks(range(len(cl_counts)))
axes[0].set_xticklabels(["Clear\nReply", "Ambivalent\nReply", "Clear\nNon-Reply"], fontsize=10)
axes[0].set_ylabel("样本数")
axes[0].set_title("clarity_label 类别分布（训练集）")
for i, v in enumerate(cl_counts.values):
    axes[0].text(i, v + 30, str(v), ha="center", fontsize=10)

axes[1].barh(range(len(ev_counts)), ev_counts.values, color="#4C78A8")
axes[1].set_yticks(range(len(ev_counts)))
axes[1].set_yticklabels(evasion_order, fontsize=9)
axes[1].invert_yaxis()
axes[1].set_xlabel("样本数")
axes[1].set_title("evasion_label 细粒度分布（训练集）")
for i, v in enumerate(ev_counts.values):
    axes[1].text(v + 10, i, str(v), va="center", fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(FIG, "fig1_label_distribution.png"), dpi=160)
plt.close()

# ---------------- 图2：长度分布 ----------------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
for c, color in zip(clarity_order, colors):
    sub = train[train[CL] == c]
    axes[0].hist(sub["_qlen"].clip(upper=200), bins=40, alpha=0.55, label=c, color=color)
axes[0].set_xlabel("问题字符数（截断到200）")
axes[0].set_ylabel("频数")
axes[0].set_title("问题长度分布（按 clarity 分组）")
axes[0].legend(fontsize=8)

for c, color in zip(clarity_order, colors):
    sub = train[train[CL] == c]
    axes[1].hist(sub["_alen"].clip(upper=1500), bins=50, alpha=0.55, label=c, color=color)
axes[1].set_xlabel("回答字符数（截断到1500）")
axes[1].set_ylabel("频数")
axes[1].set_title("回答长度分布（按 clarity 分组）")
axes[1].legend(fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(FIG, "fig2_length_distribution.png"), dpi=160)
plt.close()

with open(os.path.join(RES, "eda_stats.json"), "w", encoding="utf-8") as f:
    json.dump(st, f, ensure_ascii=False, indent=2)

print(json.dumps(st, ensure_ascii=False, indent=2))
print("FIGURES:", os.listdir(FIG))
