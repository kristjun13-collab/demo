# -*- coding: utf-8 -*-
"""推理冒烟测试：检查模型加载、特征顺序及预测输出有效性。"""
import os
import joblib
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, "..", "models")
FEATURES = ["HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke",
            "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
            "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "GenHlth",
            "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Education",
            "Income", "BMI_cat", "RiskCount"]

df = pd.read_csv(os.path.join(BASE, "..", "data", "processed_data.csv"), nrows=5)
train_features = [c for c in df.columns if c != "Diabetes_binary"]
assert FEATURES == train_features, f"特征顺序不一致!\napp: {FEATURES}\ntrain: {train_features}"
print("[1] 特征顺序一致 (23列) OK")

model = joblib.load(os.path.join(MODEL_DIR, "best_model.pkl"))
with open(os.path.join(MODEL_DIR, "best_model_name.txt"), encoding="utf-8") as f:
    model_name = f.read().strip()
scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")
scaler = joblib.load(scaler_path) if model_name == "逻辑回归" and os.path.exists(scaler_path) else None
assert model_name in ("逻辑回归", "决策树", "随机森林", "XGBoost"), f"未知模型: {model_name}"
print(f"[2] 模型加载 OK: {model_name}, scaler={'使用' if scaler is not None else '不使用'}")

profiles = [
    {
        "HighBP": 1, "HighChol": 1, "CholCheck": 1, "BMI": 38.0, "Smoker": 1,
        "Stroke": 0, "HeartDiseaseorAttack": 1, "PhysActivity": 0, "Fruits": 0,
        "Veggies": 0, "HvyAlcoholConsump": 0, "AnyHealthcare": 1, "NoDocbcCost": 0,
        "GenHlth": 5, "MentHlth": 10, "PhysHlth": 15, "DiffWalk": 1, "Sex": 1,
        "Age": 11, "Education": 4, "Income": 3,
    },
    {
        "HighBP": 0, "HighChol": 0, "CholCheck": 1, "BMI": 22.0, "Smoker": 0,
        "Stroke": 0, "HeartDiseaseorAttack": 0, "PhysActivity": 1, "Fruits": 1,
        "Veggies": 1, "HvyAlcoholConsump": 0, "AnyHealthcare": 1, "NoDocbcCost": 0,
        "GenHlth": 1, "MentHlth": 0, "PhysHlth": 0, "DiffWalk": 0, "Sex": 0,
        "Age": 3, "Education": 6, "Income": 7,
    },
]
for index, d in enumerate(profiles, start=1):
    d["BMI_cat"] = 0 if d["BMI"] <= 18.5 else 1 if d["BMI"] <= 25 else 2 if d["BMI"] <= 30 else 3
    d["RiskCount"] = sum(d[c] for c in
                         ["HighBP", "HighChol", "Smoker", "Stroke", "HeartDiseaseorAttack"])
    input_df = pd.DataFrame([d], columns=FEATURES)
    model_input = scaler.transform(input_df) if scaler is not None else input_df
    probabilities = model.predict_proba(model_input)
    assert probabilities.shape == (1, 2), f"概率输出形状异常: {probabilities.shape}"
    positive_score = float(probabilities[0, 1])
    assert np.isfinite(positive_score) and 0.0 <= positive_score <= 1.0, \
        f"预测分数无效: {positive_score}"
    print(f"[{index + 2}] 样本{index}预测输出有效: {positive_score:.1%}")

print("\n=== 推理冒烟测试全部通过 ===")
