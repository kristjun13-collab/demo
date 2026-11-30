# -*- coding: utf-8 -*-
"""训练并比较四种分类器；统一数据划分与 SMOTENC 训练集重采样。"""
import os
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from imblearn.over_sampling import SMOTENC
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix, roc_curve)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA, FIG, MODEL_DIR = (os.path.join(BASE, x) for x in ("data", "figures", "models"))
os.makedirs(FIG, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

df = pd.read_csv(os.path.join(DATA, "processed_data.csv"))
TARGET = "Diabetes_binary"
if TARGET not in df.columns:
    raise ValueError(f"数据中缺少目标列: {TARGET}")
FEATURES = [c for c in df.columns if c != TARGET]
X, y = df[FEATURES], df[TARGET].astype(int)
if set(y.unique()) != {0, 1}:
    raise ValueError(f"目标列应只包含0/1，实际为: {sorted(y.unique())}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("原始数据:", X.shape, "训练集:", X_train.shape, "测试集:", X_test.shape)

# 只在训练集上进行 SMOTENC，测试集保持原始类别比例
continuous_cols = {"BMI", "MentHlth", "PhysHlth"}
categorical_indices = [i for i, col in enumerate(FEATURES) if col not in continuous_cols]
sampler = SMOTENC(categorical_features=categorical_indices, random_state=42)
X_res, y_res = sampler.fit_resample(X_train, y_train)
print("SMOTENC 后训练集:", X_res.shape, "正类占比:", round(float(np.mean(y_res)), 4))

# 逻辑回归需要标准化；三种树模型使用同一份未标准化重采样数据
scaler = StandardScaler()
X_res_scaled = scaler.fit_transform(X_res)
X_test_scaled = scaler.transform(X_test)

models = {
    "逻辑回归": LogisticRegression(max_iter=1500, random_state=42),
    "决策树": DecisionTreeClassifier(max_depth=12, min_samples_leaf=5, random_state=42),
    "随机森林": RandomForestClassifier(n_estimators=200, max_depth=15,
                                  min_samples_leaf=2, random_state=42, n_jobs=-1),
    "XGBoost": XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                             random_state=42, eval_metric="logloss", n_jobs=-1),
}
results, roc_data, fitted_models = [], {}, {}

for name, clf in models.items():
    start = time.perf_counter()
    if name == "逻辑回归":
        clf.fit(X_res_scaled, y_res)
        model_test_input = X_test_scaled
    else:
        clf.fit(X_res, y_res)
        model_test_input = X_test
    train_seconds = time.perf_counter() - start

    pred = clf.predict(model_test_input)
    prob = clf.predict_proba(model_test_input)[:, 1]
    fitted_models[name] = clf
    metrics = {
        "模型": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred, zero_division=0),
        "F1": f1_score(y_test, pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y_test, prob),
        "训练时间_秒": train_seconds,
    }
    results.append({k: (v if k == "模型" else round(float(v), 4)) for k, v in metrics.items()})
    roc_data[name] = prob
    print(name, results[-1])

metrics_df = pd.DataFrame(results).sort_values("ROC_AUC", ascending=False)
metrics_df.to_csv(os.path.join(MODEL_DIR, "metrics.csv"), index=False)
best_name = metrics_df.iloc[0]["模型"]
best_model = fitted_models[best_name]
joblib.dump(best_model, os.path.join(MODEL_DIR, "best_model.pkl"))
with open(os.path.join(MODEL_DIR, "best_model_name.txt"), "w", encoding="utf-8") as f:
    f.write(best_name)
# 仅逻辑回归使用标准化输入；树模型推理使用原始特征
if best_name == "逻辑回归":
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
elif os.path.exists(os.path.join(MODEL_DIR, "scaler.pkl")):
    os.remove(os.path.join(MODEL_DIR, "scaler.pkl"))

fig, ax = plt.subplots(figsize=(8, 7))
for name, prob in roc_data.items():
    fpr, tpr, _ = roc_curve(y_test, prob)
    auc = roc_auc_score(y_test, prob)
    ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
ax.plot([0, 1], [0, 1], "k--", label="随机基线")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC 曲线对比")
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(FIG, "roc_curve.png"), dpi=150)
plt.close()

best_test_input = X_test_scaled if best_name == "逻辑回归" else X_test
best_pred = best_model.predict(best_test_input)
cm = confusion_matrix(y_test, best_pred)
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=["标签0", "标签1"], yticklabels=["标签0", "标签1"])
ax.set_xlabel("预测标签")
ax.set_ylabel("真实标签")
ax.set_title(f"{best_name} 混淆矩阵")
plt.tight_layout()
plt.savefig(os.path.join(FIG, "confusion_matrix.png"), dpi=150)
plt.close()

if best_name in ("决策树", "随机森林", "XGBoost"):
    importance = pd.DataFrame({"特征": FEATURES, "重要性": best_model.feature_importances_})
    importance.sort_values("重要性", ascending=False).to_csv(
        os.path.join(MODEL_DIR, "feature_importance.csv"), index=False
    )
print("最优模型:", best_name)
print("指标表:", os.path.join(MODEL_DIR, "metrics.csv"))
print("训练完成。四种模型使用相同训练/测试划分及同一份 SMOTENC 重采样训练集；测试集未参与重采样。")
