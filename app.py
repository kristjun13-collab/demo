# -*- coding: utf-8 -*-
"""糖尿病风险预测系统 —— 前端改版（五页面）

运行：streamlit run app.py

页面结构：
  1. 系统首页    —— 项目介绍、数据集信息、功能概览
  2. 数据分析    —— 样本分布、类别分布、特征统计、可视化
  3. 模型分析    —— 四种算法指标对比、ROC、混淆矩阵、特征重要性
  4. 风险评估    —— 填写健康指标，调用模型分类
  5. 预测记录    —— 历史预测记录（已持久化到本地 SQLite 数据库，重启后仍保留）

约束：不修改训练/预处理脚本，不改变特征顺序与模型加载/predict_proba 流程。
"""
import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# 数据库层（SQLite）
from scripts import db

# ---------------------------------------------------------------------------
# 基础配置
# ---------------------------------------------------------------------------
BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, "models")
DATA_DIR = os.path.join(BASE, "data")
FIG_DIR = os.path.join(BASE, "figures")

st.set_page_config(
    page_title="糖尿病风险预测系统",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 主题色：白 / 浅蓝 / 蓝绿
CSS = """
<style>
:root {
    --primary: #2b7a8c;       /* 蓝绿主色 */
    --primary-light: #e6f2f5;
    --accent: #3a86a8;        /* 浅蓝 */
    --bg: #f7fafb;
    --card-border: #dce8ec;
    --text: #1f2d33;
    --muted: #6b7c85;
}
.block-container {padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1200px;}
h1, h2, h3 {color: var(--text);}
[data-testid="stSidebar"] {background: #ffffff; border-right: 1px solid var(--card-border);}
div[data-testid="stMetric"] {
    background: #ffffff; border: 1px solid var(--card-border);
    border-radius: 10px; padding: 16px 18px;
}
div[data-testid="stMetricLabel"] {color: var(--muted); font-size: 0.85rem;}
div[data-testid="stMetricValue"] {color: var(--primary); font-size: 1.7rem;}
.card {
    background: #ffffff; border: 1px solid var(--card-border);
    border-radius: 12px; padding: 20px 22px; margin-bottom: 14px;
}
.section-title {
    font-size: 1.05rem; font-weight: 600; color: var(--primary);
    margin: 0 0 6px 0; padding-bottom: 6px;
    border-bottom: 2px solid var(--primary-light);
}
.result-card {
    background: var(--primary-light); border: 1px solid #cfe4ea;
    border-radius: 12px; padding: 22px 24px; margin-top: 6px;
}
.score-big {font-size: 2.4rem; font-weight: 700; color: var(--primary);}
.muted {color: var(--muted); font-size: 0.9rem;}
.warn-note {
    background: #fff8e6; border-left: 4px solid #e6b800;
    padding: 10px 14px; border-radius: 6px; color: #6b5a00;
    font-size: 0.9rem; margin: 8px 0;
}
.chip {display:inline-block; background:var(--primary-light); color:var(--primary);
       border-radius: 14px; padding: 2px 10px; font-size: 0.8rem; margin: 2px 4px 2px 0;}
.stButton > button {
    background: var(--primary); color: #fff; border: none;
    border-radius: 8px; padding: 8px 22px; font-weight: 600; font-size: 1rem;
}
.stButton > button:hover {background: #236677; color: #fff;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# 模型加载（保持原有逻辑不变）
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model():
    model_path = os.path.join(MODEL_DIR, "best_model.pkl")
    name_path = os.path.join(MODEL_DIR, "best_model_name.txt")
    if not os.path.exists(model_path) or not os.path.exists(name_path):
        return None, None, None
    model = joblib.load(model_path)
    with open(name_path, "r", encoding="utf-8") as f:
        model_name = f.read().strip()
    scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")
    scaler = (joblib.load(scaler_path)
              if model_name == "逻辑回归" and os.path.exists(scaler_path)
              else None)
    return model, scaler, model_name


model, scaler, model_name = load_model()

# 数据库自动初始化（幂等：建表、导入实验指标、写入模型信息）
db.init_db()

# 与训练脚本保持一致的 23 个特征顺序
FEATURES = ["HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke",
            "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
            "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "GenHlth",
            "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Education",
            "Income", "BMI_cat", "RiskCount"]

# 风险评估页所有输入组件的 key，供「一键恢复默认值」清除
INPUT_KEYS = ["sex", "age", "edu", "income", "bmi", "genhlth", "menthlth",
              "physhlth", "diffwalk", "highbp", "highchol", "stroke", "heart",
              "smoker", "alcohol", "activity", "fruits", "veggies", "cholcheck",
              "anyhc", "nodoc"]

# ---------------------------------------------------------------------------
# 公共数据加载（缓存）
# ---------------------------------------------------------------------------
@st.cache_data
def load_processed_data():
    path = os.path.join(DATA_DIR, "processed_data.csv")
    return pd.read_csv(path)


@st.cache_data
def load_metrics():
    path = os.path.join(MODEL_DIR, "metrics.csv")
    return pd.read_csv(path)


@st.cache_data
def load_feature_importance():
    path = os.path.join(MODEL_DIR, "feature_importance.csv")
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


def build_input(d):
    """根据问卷字典构造与训练一致的特征 DataFrame。"""
    d["BMI_cat"] = (0 if d["BMI"] <= 18.5 else 1 if d["BMI"] <= 25
                    else 2 if d["BMI"] <= 30 else 3)
    d["RiskCount"] = sum(d[c] for c in
                         ["HighBP", "HighChol", "Smoker", "Stroke",
                          "HeartDiseaseorAttack"])
    return pd.DataFrame([d], columns=FEATURES)


# 年龄段说明（用于评估页，不把编码当实际年龄）
AGE_LABELS = {
    1: "18-24岁", 2: "25-29岁", 3: "30-34岁", 4: "35-39岁",
    5: "40-44岁", 6: "45-49岁", 7: "50-54岁", 8: "55-59岁",
    9: "60-64岁", 10: "65-69岁", 11: "70-74岁", 12: "75-79岁", 13: "80岁及以上",
}
EDU_LABELS = {1: "未上学或仅上过幼儿园", 2: "小学1至8年级",
              3: "9至11年级（未完成高中）", 4: "高中毕业或 GED",
              5: "大学或技术学校1至3年", 6: "大学或技术学校4年及以上"}
INCOME_LABELS = {1: "低于 $10,000", 2: "$10,000-$14,999", 3: "$15,000-$19,999",
                 4: "$20,000-$24,999", 5: "$25,000-$34,999", 6: "$35,000-$49,999",
                 7: "$50,000-$74,999", 8: "$75,000 及以上"}
GENHLTH_LABELS = {1: "1（优秀）", 2: "2（很好）", 3: "3（好）",
                  4: "4（一般）", 5: "5（较差）"}

# ---------------------------------------------------------------------------
# 侧边栏导航
# ---------------------------------------------------------------------------
st.sidebar.title("🩺 糖尿病风险预测系统")
st.sidebar.caption("基于 BRFSS 2015 的机器学习分类研究")
page = st.sidebar.radio(
    "功能导航",
    ["系统首页", "数据分析", "模型分析", "风险评估", "预测记录"],
    label_visibility="collapsed",
)
st.sidebar.markdown("---")
if model_name:
    st.sidebar.markdown(
        f"<div class='chip'>当前模型：{model_name}</div>",
        unsafe_allow_html=True,
    )
st.sidebar.caption("研究性分类演示，不用于临床诊断。")


# ===========================================================================
# 页面 1：系统首页
# ===========================================================================
def page_home():
    st.title("🩺 基于机器学习的糖尿病风险预测系统")
    st.markdown(
        "<span class='muted'>基于 BRFSS 2015 健康调查数据的研究性分类演示，"
        "不用于临床诊断。</span>",
        unsafe_allow_html=True,
    )

    st.markdown("### 项目简介")
    st.markdown(
        "本系统以美国疾病预防控制中心（CDC）行为风险因素监测系统"
        "（BRFSS）2015 年健康指标数据为基础，构建机器学习分类模型，"
        "对调查记录中的糖尿病状态进行二分类预测。系统对比了逻辑回归、"
        "决策树、随机森林与 XGBoost 四种算法。本系统以 ROC-AUC 作为主要"
        "模型选择依据，并结合 Precision、Recall 和 F1 等指标分析模型表现。"
    )

    st.markdown("### 数据集基本信息")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("样本总量", "253,680")
    c2.metric("特征数量", "23")
    c3.metric("缺失值", "0")
    c4.metric("糖尿病占比", "13.93%")

    st.markdown("### 系统功能概览")
    funcs = [
        ("📊 数据分析", "查看样本分布、类别分布与特征统计可视化"),
        ("🧠 模型分析", "对比四种算法的 Accuracy / Recall / F1 / AUC 等指标"),
        ("🎯 风险评估", "填写健康指标，调用最优模型进行分类"),
        ("📝 预测记录", "查看历史预测记录"),
    ]
    for icon, desc in funcs:
        st.markdown(f"<div class='card'><b>{icon}</b>　{desc}</div>",
                    unsafe_allow_html=True)

    st.markdown("### 研究说明")
    st.markdown(
        "- 目标变量 `Diabetes_binary` 表示调查记录中的糖尿病状态（0=无，1=有）。\n"
        "- 模型输出的 **分类结果** 与 **输出分数** 均基于该数据集训练，"
        "**不能**解读为个人真实患病概率，也不能替代血糖检测或医生诊断。\n"
        "- 数据存在类别不平衡（正类约 13.93%），训练时采用 SMOTENC 对训练集"
        "做重采样，测试集保持原始比例。"
    )


# ===========================================================================
# 页面 2：数据分析
# ===========================================================================
def page_analysis():
    st.title("📊 数据分析")
    st.caption("基于 BRFSS 2015 处理后的 253,680 条样本")

    df = load_processed_data()

    st.markdown("### 糖尿病类别分布")
    c1, c2 = st.columns([1, 1.4])
    with c1:
        counts = df["Diabetes_binary"].value_counts().sort_index()
        labels = ["无糖尿病", "糖尿病"]
        data = pd.DataFrame({
            "类别": labels,
            "样本数": [int(counts.get(0, 0)), int(counts.get(1, 0))],
        })
        st.dataframe(data, hide_index=True, width="stretch")
        st.markdown(
            f"<span class='muted'>糖尿病样本占比 "
            f"{df['Diabetes_binary'].mean()*100:.2f}%，存在明显类别不平衡。</span>",
            unsafe_allow_html=True,
        )
    with c2:
        img = os.path.join(FIG_DIR, "class_distribution.png")
        if os.path.exists(img):
            st.image(img, caption="类别分布图", width="stretch")
        else:
            st.info("类别分布图未生成，请先运行 scripts/1_preprocess.py")

    st.markdown("### 特征统计")
    st.caption("二值特征的正类占比（即回答“是”的比例）")
    bin_cols = ["HighBP", "HighChol", "CholCheck", "Smoker", "Stroke",
                "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
                "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "DiffWalk"]
    bin_names = {
        "HighBP": "高血压", "HighChol": "高胆固醇", "CholCheck": "近5年查过胆固醇",
        "Smoker": "吸过≥100支香烟", "Stroke": "中风史", "HeartDiseaseorAttack": "心脏病/心梗",
        "PhysActivity": "近30天运动", "Fruits": "每天吃水果", "Veggies": "每天吃蔬菜",
        "HvyAlcoholConsump": "重度饮酒", "AnyHealthcare": "有医保",
        "NoDocbcCost": "因费用无法就医", "DiffWalk": "行走困难",
    }
    rows = []
    for c in bin_cols:
        rows.append({"特征": bin_names.get(c, c), "是(1)占比": f"{df[c].mean()*100:.1f}%"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    st.markdown("### 连续/计数特征统计")
    cont_cols = ["BMI", "MentHlth", "PhysHlth"]
    cont_names = {"BMI": "BMI 指数", "MentHlth": "心理不健康天数",
                  "PhysHlth": "身体不健康天数"}
    stat = df[cont_cols].describe().T
    stat.index = [cont_names[c] for c in cont_cols]
    st.dataframe(stat[["mean", "std", "min", "50%", "max"]].round(2),
                 width="stretch")

    st.markdown("### 特征相关性热力图")
    img = os.path.join(FIG_DIR, "correlation_heatmap.png")
    if os.path.exists(img):
        st.image(img, caption="特征相关性热力图", width="stretch")
    else:
        st.info("相关性热力图未生成，请先运行 scripts/1_preprocess.py")


# ===========================================================================
# 页面 3：模型分析
# ===========================================================================
def page_model():
    st.title("🧠 模型分析")
    st.caption("四种算法在相同训练/测试划分与相同 SMOTENC 重采样下的对比")

    metrics = load_metrics()
    if metrics.empty:
        st.warning("未找到指标表，请先运行 scripts/2_train.py")
        return

    # 指标中文说明
    explain = {
        "Accuracy": "准确率：预测正确的样本占比，数值越高整体越准。",
        "Precision": "精确率：预测为“糖尿病”的样本中真正患病的比例，衡量误报程度。",
        "Recall": "召回率：真实糖尿病患者中被正确识别的比例，衡量漏报程度（不平衡数据重点看）。",
        "F1": "F1 分数：精确率与召回率的调和平均，两者兼顾的平衡指标。",
        "ROC_AUC": "ROC-AUC：模型区分正负类的综合能力，越接近 1 越好，0.5 为随机猜测。",
    }

    st.markdown("### 模型评价指标对比")
    show = metrics.copy()
    show = show.rename(columns={"训练时间_秒": "训练时间(秒)"})
    st.dataframe(show, hide_index=True, width="stretch")

    st.markdown("### 指标含义说明")
    for k, v in explain.items():
        st.markdown(f"- **{k}**：{v}")

    # 选出最优（按 ROC_AUC）
    best = metrics.sort_values("ROC_AUC", ascending=False).iloc[0]
    st.markdown("### 最优模型")
    st.markdown(
        f"<div class='result-card'><b>{best['模型']}</b>　"
        f"ROC-AUC = {best['ROC_AUC']:.4f}，F1 = {best['F1']:.4f}。"
        f"<br><span class='muted'>本系统以 ROC-AUC 作为主要模型选择依据，"
        f"并结合 Precision、Recall 和 F1 等指标分析模型表现。</span></div>",
        unsafe_allow_html=True,
    )

    st.markdown("### ROC 曲线对比")
    img = os.path.join(FIG_DIR, "roc_curve.png")
    if os.path.exists(img):
        st.image(img, width="stretch")
    else:
        st.info("ROC 曲线未生成，请先运行 scripts/2_train.py")

    st.markdown("### 混淆矩阵（最优模型）")
    img = os.path.join(FIG_DIR, "confusion_matrix.png")
    if os.path.exists(img):
        st.image(img, width="stretch")
    else:
        st.info("混淆矩阵未生成，请先运行 scripts/2_train.py")

    # 特征重要性（仅树模型支持）
    imp = load_feature_importance()
    if imp is not None and not imp.empty:
        st.markdown("### 特征重要性分析")
        st.caption("仅当最优模型为树模型（随机森林/决策树/XGBoost）时展示")
        top = imp.head(10)
        st.dataframe(top.assign(重要性=top["重要性"].round(4)),
                     hide_index=True, width="stretch")
        st.bar_chart(top.set_index("特征")["重要性"], height=320)
    else:
        st.info("当前最优模型不支持特征重要性输出。")


# ===========================================================================
# 页面 4：风险评估
# ===========================================================================
def page_assess():
    st.title("🎯 风险评估")
    st.caption("填写健康问卷指标，调用当前最优模型进行分类")

    if model is None:
        st.warning("尚未找到训练产物。请先放置数据集并依次运行 "
                   "scripts/1_preprocess.py、scripts/2_train.py。")
        return

    # ---- 重置表单：通过 session_state 键清除实现一键恢复默认值 ----
    if st.button("🔄 一键恢复默认值", key="reset_form"):
        for k in list(st.session_state.keys()):
            if k in INPUT_KEYS:
                del st.session_state[k]
        st.rerun()

    # ============ 基本信息 ============
    st.markdown("### 基本信息")
    with st.container():
        c1, c2, c3, c4 = st.columns(4)
        sex = c1.radio("性别", ["女性（0）", "男性（1）"], key="sex")
        age_opt = c2.selectbox(
            "年龄段", list(AGE_LABELS.keys()),
            format_func=lambda x: f"{AGE_LABELS[x]}（编码{x}）", index=7, key="age")
        edu = c3.selectbox(
            "教育程度", list(EDU_LABELS.keys()),
            format_func=lambda x: f"{EDU_LABELS[x]}（编码{x}）", index=4, key="edu")
        income = c4.selectbox(
            "收入等级", list(INCOME_LABELS.keys()),
            format_func=lambda x: f"等级{x}：{INCOME_LABELS[x]}", index=4, key="income")
        st.markdown(
            "<span class='muted'>提示：年龄段、教育程度、收入等级均为 BRFSS "
            "问卷的<b>分类编码</b>，选项括号内为对应中文说明，编码本身并非"
            "实际年龄或具体收入数值。</span>",
            unsafe_allow_html=True,
        )

    # ============ 身体状况 ============
    st.markdown("### 身体状况")
    with st.container():
        c1, c2, c3, c4 = st.columns(4)
        bmi = c1.number_input("BMI 指数（kg/m²）", 10.0, 70.0, 25.0, 0.5, key="bmi")
        genhlth = c2.selectbox(
            "总体健康状况", list(GENHLTH_LABELS.keys()),
            format_func=lambda x: GENHLTH_LABELS[x], index=1, key="genhlth")
        menthlth = c3.slider("过去30天心理不健康天数", 0, 30, 0, key="menthlth")
        physhlth = c4.slider("过去30天身体不健康天数", 0, 30, 0, key="physhlth")
        c1b, c2b = st.columns(2)
        diffwalk = c1b.radio(
            "是否存在行走困难", ["否", "是"], key="diffwalk",
            help="指因身体或健康原因，在走路或爬楼梯时存在困难。")
        c2b.markdown(
            "<span class='muted'>「心理/身体不健康天数」指过去 30 天内"
            "自我感觉心理或身体不健康的天数，范围为 0–30 天。</span>",
            unsafe_allow_html=True,
        )

    # ============ 疾病史 ============
    st.markdown("### 疾病史")
    st.markdown(
        "<span class='muted'>以下字段来自 BRFSS 健康调查中受访者自报的"
        "既往病史记录，选项编码与原始数据一致（0=否，1=是）。</span>",
        unsafe_allow_html=True,
    )
    with st.container():
        c1, c2, c3, c4 = st.columns(4)
        highbp = c1.radio("是否曾被医生告知患有高血压", ["否", "是"], key="highbp")
        highchol = c2.radio("是否曾被医生告知胆固醇偏高", ["否", "是"], key="highchol")
        stroke = c3.radio("是否曾有中风史", ["否", "是"], key="stroke")
        heart = c4.radio("是否有心脏病或心肌梗死史", ["否", "是"], key="heart")

    # ============ 生活习惯及医疗保障 ============
    st.markdown("### 生活习惯及医疗保障")
    with st.container():
        c1, c2, c3, c4 = st.columns(4)
        smoker = c1.radio("是否曾经吸过至少100支香烟", ["否", "是"], key="smoker",
                          help="指一生中是否累计吸过至少 100 支香烟。")
        alcohol = c2.radio(
            "是否符合重度饮酒定义", ["否", "是"], key="alcohol",
            help="数据集中重度饮酒指：成年男性每周饮酒超过 14 杯，"
                 "成年女性每周饮酒超过 7 杯（此为数据集调查定义，非医学诊断标准）。")
        activity = c3.radio("过去30天是否进行体育活动", ["否", "是"],
                            index=1, key="activity")
        fruits = c4.radio("是否每天吃水果", ["否", "是"], key="fruits")
        c1b, c2b, c3b, c4b = st.columns(4)
        veggies = c1b.radio("是否每天吃蔬菜", ["否", "是"], index=1, key="veggies")
        cholcheck = c2b.radio(
            "过去5年是否检查过胆固醇", ["否", "是"], index=1, key="cholcheck",
            help="指过去 5 年内是否进行过胆固醇水平检测。")
        anyhc = c3b.radio("是否有医疗保障", ["否", "是"], index=1, key="anyhc",
                          help="指是否有任何一种形式的医疗保险或健康保障。")
        nodoc = c4b.radio("是否因费用问题无法就医", ["否", "是"], key="nodoc",
                          help="指过去 12 个月内，是否因费用原因而未能去看医生。")

    st.markdown("")
    submitted = st.button("开始评估", width="stretch", key="submit")

    if submitted:
        d = {
            "HighBP": int(highbp == "是"), "HighChol": int(highchol == "是"),
            "CholCheck": int(cholcheck == "是"), "BMI": float(bmi),
            "Smoker": int(smoker == "是"), "Stroke": int(stroke == "是"),
            "HeartDiseaseorAttack": int(heart == "是"),
            "PhysActivity": int(activity == "是"), "Fruits": int(fruits == "是"),
            "Veggies": int(veggies == "是"),
            "HvyAlcoholConsump": int(alcohol == "是"),
            "AnyHealthcare": int(anyhc == "是"),
            "NoDocbcCost": int(nodoc == "是"),
            "GenHlth": int(genhlth), "MentHlth": int(menthlth),
            "PhysHlth": int(physhlth), "DiffWalk": int(diffwalk == "是"),
            "Sex": int(sex.startswith("男")), "Age": int(age_opt),
            "Education": int(edu), "Income": int(income),
        }
        input_df = build_input(d)
        model_input = scaler.transform(input_df) if scaler is not None else input_df
        # 保留原 predict / predict_proba / 阈值逻辑，不修改
        score = float(model.predict_proba(model_input)[0, 1])
        predicted = int(model.predict(model_input)[0])

        # 自动保存预测记录到 SQLite（仅保存健康指标编码，不存真实身份信息）
        try:
            record_input = {
                "Sex": d["Sex"], "Age": d["Age"], "Education": d["Education"],
                "Income": d["Income"], "BMI": d["BMI"], "GenHlth": d["GenHlth"],
                "MentHlth": d["MentHlth"], "PhysHlth": d["PhysHlth"],
                "DiffWalk": d["DiffWalk"], "HighBP": d["HighBP"],
                "HighChol": d["HighChol"], "Stroke": d["Stroke"],
                "HeartDiseaseorAttack": d["HeartDiseaseorAttack"],
                "Smoker": d["Smoker"], "HvyAlcoholConsump": d["HvyAlcoholConsump"],
                "PhysActivity": d["PhysActivity"], "Fruits": d["Fruits"],
                "Veggies": d["Veggies"], "CholCheck": d["CholCheck"],
                "AnyHealthcare": d["AnyHealthcare"], "NoDocbcCost": d["NoDocbcCost"],
            }
            db.insert_prediction(record_input, predicted, score * 100, model_name)
        except Exception as e:
            st.warning(f"预测记录保存失败：{e}")

        st.markdown("### 评估结果")

        # ---- 1. 分类结果 ----
        if predicted == 1:
            cls_text = "模型分类结果：糖尿病类别"
        else:
            cls_text = "模型分类结果：非糖尿病类别"
        st.markdown(
            "<div class='result-card'>"
            "<div class='section-title'>分类结果</div>"
            f"<div style='font-size:1.3rem; font-weight:600;'>{cls_text}</div>"
            f"<div class='muted'>原始类别编码：{predicted}（供技术核查）</div>"
            "</div>",
            unsafe_allow_html=True,
        )

        # ---- 2. 模型输出分数 ----
        score100 = score * 100
        st.markdown(
            "<div class='result-card'>"
            "<div class='section-title'>模型正类输出分数</div>"
            f"<div class='score-big'>{score100:.1f} / 100</div>"
            "<div class='muted'>该数值是模型对糖尿病状态为 1 这一类别的输出分数，"
            "不是个人真实患病概率，也不代表未来患病的可能性。</div>"
            "</div>",
            unsafe_allow_html=True,
        )

        # ---- 3. 结果通俗解释 ----
        if predicted == 1:
            explain_text = (
                "根据您填写的健康信息，当前模型将本次样本归入糖尿病类别。"
                "这表示模型识别到与数据集中糖尿病正类相似的特征，并不代表医学确诊。"
            )
        else:
            explain_text = (
                "根据您填写的健康信息，当前模型将本次样本归入非糖尿病类别。"
                "这是基于历史健康调查数据训练的分类结果，不能用于判断您是否患有糖尿病。"
            )
        st.markdown(
            f"<div class='card'><div class='section-title'>结果通俗解释</div>"
            f"{explain_text}</div>",
            unsafe_allow_html=True,
        )

        # ---- 4. 本次输入中值得关注的指标 ----
        row = input_df.iloc[0]
        risks = []
        # BMI 沿用项目当前实际使用的分组规则（与 build_input 一致）
        if row["BMI"] >= 30:
            risks.append(("BMI", f"BMI = {row['BMI']:.1f} kg/m²，处于肥胖区间"
                                 "（BMI ≥ 30）"))
        elif row["BMI"] >= 25:
            risks.append(("BMI", f"BMI = {row['BMI']:.1f} kg/m²，处于超重区间"
                                 "（25 ≤ BMI < 30）"))
        for col, label, human in [
            ("HighBP", "高血压", "自报曾被医生告知患有高血压"),
            ("HighChol", "高胆固醇", "自报曾被医生告知胆固醇偏高"),
            ("Smoker", "吸烟", "自报曾经吸过至少100支香烟"),
            ("Stroke", "中风史", "自报曾有中风史"),
            ("HeartDiseaseorAttack", "心脏病/心梗史", "自报有心脏病或心肌梗死史"),
            ("DiffWalk", "行走困难", "自报存在行走困难"),
        ]:
            if row[col]:
                risks.append((label, f"「{label}」为是（{human}）"))
        if not row["PhysActivity"]:
            risks.append(("缺乏运动", "过去 30 天未进行体育活动"))

        st.markdown("### 本次输入中值得关注的指标")
        st.markdown(
            "<span class='muted'>以下仅展示本次填写的实际输入值及其通俗含义，"
            "并非疾病因果关系判断，也不构成医学诊断。</span>",
            unsafe_allow_html=True,
        )
        if risks:
            for _, desc in risks:
                st.markdown(f"- {desc}")
        else:
            st.markdown("本次没有触发系统设定的指标提示。")

        # ---- 5. 免责声明 ----
        st.markdown(
            "<div class='warn-note'>本系统基于 BRFSS 2015 历史调查数据训练，"
            "提供的是研究性机器学习分类结果，不属于医学诊断，也不能预测个人"
            "未来是否会患糖尿病。如有健康疑虑，请咨询医疗专业人员。</div>",
            unsafe_allow_html=True,
        )


# ===========================================================================
# 页面 5：预测记录
# ===========================================================================
def page_history():
    st.title("📝 预测记录")
    st.caption("从本地 SQLite 数据库读取的真实历史预测记录")

    # 字段中文名映射（用于详情展示）
    FIELD_CN = {
        "Sex": "性别", "Age": "年龄段", "Education": "教育程度",
        "Income": "收入等级", "BMI": "BMI", "GenHlth": "总体健康",
        "MentHlth": "心理不健康天数", "PhysHlth": "身体不健康天数",
        "DiffWalk": "行走困难", "HighBP": "高血压", "HighChol": "高胆固醇",
        "Stroke": "中风史", "HeartDiseaseorAttack": "心脏病/心梗",
        "Smoker": "吸烟(≥100支)", "HvyAlcoholConsump": "重度饮酒",
        "PhysActivity": "体育活动", "Fruits": "每天吃水果",
        "Veggies": "每天吃蔬菜", "CholCheck": "检查过胆固醇",
        "AnyHealthcare": "医疗保障", "NoDocbcCost": "因费用无法就医",
    }
    BIN_CN = {0: "否", 1: "是"}

    records = db.fetch_predictions(desc=True)

    # 顶部操作区
    c1, c2 = st.columns([3, 1])
    with c1:
        st.markdown(
            f"<span class='muted'>共 {len(records)} 条预测记录。"
            "记录仅保存在本地数据库，不存储任何真实身份信息。</span>",
            unsafe_allow_html=True,
        )
    with c2:
        if records and st.button("🗑️ 清空历史记录", key="clear_all"):
            st.session_state["confirm_clear"] = True

    # 清空二次确认
    if st.session_state.get("confirm_clear", False):
        st.markdown(
            "<div class='warn-note'>⚠️ 确定要清空全部预测记录吗？"
            "此操作不可撤销。</div>",
            unsafe_allow_html=True,
        )
        cc1, cc2 = st.columns(2)
        with cc1:
            if st.button("确认清空", key="confirm_yes"):
                db.clear_predictions()
                st.session_state["confirm_clear"] = False
                st.success("已清空所有预测记录。")
                st.rerun()
        with cc2:
            if st.button("取消", key="confirm_no"):
                st.session_state["confirm_clear"] = False
                st.rerun()

    st.markdown("---")

    if not records:
        st.info("暂无预测记录。前往「风险评估」页面进行一次预测后，"
                "记录会自动保存在这里。")
        return

    # 展示记录列表
    for r in records:
        pid = r["id"]
        cls_txt = "糖尿病类别" if r["predicted"] == 1 else "非糖尿病类别"
        with st.expander(
            f"#{pid}　{r['created_at']}　{cls_txt}　分数 {r['score']:.1f}/100　"
            f"模型 {r['model_name']}"
        ):
            # 详情：输入指标
            st.markdown("**输入健康指标**")
            try:
                inp = json.loads(r["input_json"])
                detail_rows = []
                for k, v in inp.items():
                    cn = FIELD_CN.get(k, k)
                    if k in BIN_CN and isinstance(v, (int, float)) and v in BIN_CN:
                        detail_rows.append(f"{cn}：{BIN_CN[v]}")
                    elif k in ("Sex",):
                        detail_rows.append(f"{cn}：{'男' if v == 1 else '女'}")
                    else:
                        detail_rows.append(f"{cn}：{v}")
                st.markdown("　".join(detail_rows[:8]))
                st.markdown("　".join(detail_rows[8:16]))
                st.markdown("　".join(detail_rows[16:]))
            except Exception:
                st.markdown("（输入数据解析失败）")

            # 预测结果
            st.markdown(
                f"**预测结果**：分类 {cls_txt}（编码 {r['predicted']}），"
                f"模型正类输出分数 {r['score']:.1f}/100"
            )

            # 删除单条
            if st.button("删除此条记录", key=f"del_{pid}"):
                db.delete_prediction(pid)
                st.success(f"已删除记录 #{pid}。")
                st.rerun()

    st.markdown("---")
    st.markdown(
        "<div class='warn-note'>本系统为<b>毕业设计演示系统</b>，预测结果基于 "
        "BRFSS 2015 历史调查数据，属于研究性机器学习分类，<b>不用于真实临床诊断</b>。"
        "系统不采集、不存储用户真实身份信息。</div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# 路由
# ---------------------------------------------------------------------------
if page == "系统首页":
    page_home()
elif page == "数据分析":
    page_analysis()
elif page == "模型分析":
    page_model()
elif page == "风险评估":
    page_assess()
else:
    page_history()
