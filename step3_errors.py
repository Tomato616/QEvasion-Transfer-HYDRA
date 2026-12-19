# -*- coding: utf-8 -*-
"""阶段3：错误分析。混淆矩阵图 + 5条典型误判样本表。"""
import os, json
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

BASE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(BASE, "results")
FIG = os.path.join(BASE, "figures")
LABELS = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]
ZH = {"Clear Reply": "明确回答", "Ambivalent": "模糊/矛盾回答", "Clear Non-Reply": "明确不回答"}

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

baseline = json.load(open(os.path.join(RES, "baseline_results.json"), encoding="utf-8"))
pred = pd.read_csv(os.path.join(RES, "predictions_baseline.csv"))

# 用效果最好的 tfidf_uni_bigram 做混淆矩阵
cm = baseline["tfidf_uni_bigram"]["confusion"]
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=[ZH[l] for l in LABELS],
            yticklabels=[ZH[l] for l in LABELS], ax=ax)
ax.set_xlabel("预测类别")
ax.set_ylabel("真实类别")
ax.set_title("TF-IDF+LR（uni+bi）混淆矩阵（测试集）")
plt.tight_layout()
plt.savefig(os.path.join(FIG, "fig3_confusion_matrix.png"), dpi=160)
plt.close()

# 挑选 5 个典型误判：覆盖不同错误方向
yp = "pred_tfidf_uni_bigram"
wrong = pred[pred["gold"] != pred[yp]].copy()
wrong["pair"] = wrong["gold"] + " → " + wrong[yp]

selected = []
# 按错误方向分组，各取代表性的样本
for pair in wrong["pair"].value_counts().index:
    sub = wrong[wrong["pair"] == pair]
    # 取回答长度适中的，便于展示
    sub = sub.assign(alen=sub["interview_answer"].fillna("").str.len())
    sub = sub[(sub["alen"] > 100) & (sub["alen"] < 1200)]
    if len(sub):
        selected.append(sub.iloc[0])
    if len(selected) >= 5:
        break
# 不够则补齐
if len(selected) < 5:
    for _, row in wrong.iterrows():
        if row["id"] not in [s["id"] for s in selected]:
            selected.append(row)
        if len(selected) >= 5:
            break

def clip(s, n):
    s = str(s)
    return s if len(s) <= n else s[:n] + "…"

cases = []
err_type = {
    "Clear Reply → Ambivalent": "部分回答被判为模糊：回答含实质性信息但措辞保留",
    "Clear Non-Reply → Ambivalent": "明确拒答被判为模糊：长篇回避言论干扰判断",
    "Ambivalent → Clear Reply": "模糊回答被判为明确：回答含肯定词但回避核心问题",
    "Ambivalent → Clear Non-Reply": "模糊回答被判为拒答：出现否定表述但未完全拒答",
    "Clear Reply → Clear Non-Reply": "明确回答被判为拒答",
    "Clear Non-Reply → Clear Reply": "拒答被判为明确回答",
}
for s in selected:
    cases.append({
        "id": str(s["id"]),
        "question": clip(s["question"], 80),
        "answer": clip(s["interview_answer"], 120),
        "gold": s["gold"],
        "pred": s[yp],
        "error": err_type.get(s["pair"], "其他误判类型"),
    })

json.dump({"confusion": cm, "cases": cases}, open(os.path.join(RES, "error_analysis.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
print(json.dumps(cases, ensure_ascii=False, indent=2))
