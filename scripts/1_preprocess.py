# -*- coding: utf-8 -*-
"""BRFSS 2015 数据探索、特征工程与预处理。"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA, FIG = os.path.join(BASE, "data"), os.path.join(BASE, "figures")
os.makedirs(FIG, exist_ok=True)
RAW = os.path.join(DATA, "diabetes_binary_health_indicators_BRFSS2015.csv")
df = pd.read_csv(RAW)
print("原始数据形状:", df.shape)
print("缺失值总数:", int(df.isnull().sum().sum()))
print("完全重复行数:", int(df.duplicated().sum()))
print("目标变量分布:\n", df["Diabetes_binary"].value_counts())
print("正类占比: {:.2f}%".format(df["Diabetes_binary"].mean() * 100))

counts = df["Diabetes_binary"].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(["标签0", "标签1"], counts.values)
for i, value in enumerate(counts.values):
    ax.text(i, value, f"{value:,}\n({value/len(df)*100:.1f}%)", ha="center", va="bottom")
ax.set_ylabel("样本数")
ax.set_title("目标变量类别分布")
plt.tight_layout()
plt.savefig(os.path.join(FIG, "class_distribution.png"), dpi=150)
plt.close()

corr = df.corr(numeric_only=True)
fig, ax = plt.subplots(figsize=(14, 12))
sns.heatmap(corr, cmap="RdBu_r", center=0, ax=ax)
ax.set_title("特征相关性热力图")
plt.tight_layout()
plt.savefig(os.path.join(FIG, "correlation_heatmap.png"), dpi=150)
plt.close()
print("与目标变量的相关性排序：\n",
      corr["Diabetes_binary"].drop("Diabetes_binary").sort_values(ascending=False))

# 保留原始记录；完全重复问卷响应不必然代表错误样本，不在缺少抽样标识时擅自去重
# pd.cut 默认 right=True，区间边界为 (0,18.5]、(18.5,25]、(25,30]、(30,100]
df["BMI_cat"] = pd.cut(df["BMI"], bins=[0, 18.5, 25, 30, 100],
                       labels=[0, 1, 2, 3]).astype(int)
risk_cols = ["HighBP", "HighChol", "Smoker", "Stroke", "HeartDiseaseorAttack"]
df["RiskCount"] = df[risk_cols].sum(axis=1)
out = os.path.join(DATA, "processed_data.csv")
df.to_csv(out, index=False)
print("处理后数据形状:", df.shape)
print("已保存:", out)
