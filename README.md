# 基于机器学习的糖尿病风险预测系统

基于 BRFSS2015 健康指标数据集，使用机器学习算法构建糖尿病风险预测系统。

## 数据集
- 来源：Kaggle — `diabetes_binary_health_indicators_BRFSS2015.csv`
- 样本量：253,680 行，22 个原始特征
- 目标变量：`Diabetes_binary`（0=无糖尿病，1=糖尿病，占比 13.93%，存在类别不平衡）

## 项目结构
```
diabetes-risk-prediction/
├── app.py                # Streamlit 预测系统(主入口)
├── scripts/
│   ├── 1_preprocess.py   # 数据探索 + 预处理 + 特征工程
│   └── 2_train.py        # 模型训练与对比
├── data/                 # 数据集
├── models/               # 训练产物(模型/指标/特征重要性)
├── figures/              # 可视化图表
└── venv/                 # 虚拟环境
```

## 运行步骤
```bash
# 1. 进入项目目录
cd diabetes-risk-prediction

# 2. 激活虚拟环境(Windows)
venv\Scripts\activate

# 3. 数据预处理
python scripts/1_preprocess.py

# 4. 模型训练(4算法对比)
python scripts/2_train.py

# 5. 启动预测系统
streamlit run app.py
```

## 算法与结果
- 对比算法：逻辑回归、决策树、随机森林、XGBoost
- 数据划分：分层抽样，训练集 80%、测试集 20%，固定随机种子以便复现
- 类别不平衡处理：SMOTENC，仅在训练集上拟合和重采样；测试集保持原始类别分布
- 训练样本：四种算法均使用同一份重采样训练集，不做任何单独抽样
- 评估指标：Accuracy、Precision、Recall、F1、ROC-AUC，并记录训练耗时
- 最优模型按测试集 ROC-AUC 选取，自动保存至 `models/best_model.pkl`

## 特征说明（21 个原始特征 + 2 个派生特征）
- 派生特征：`BMI_cat`（BMI分箱 0-3）、`RiskCount`（风险因素计数 0-5）
