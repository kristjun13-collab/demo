# 数据集说明

本项目使用的数据集为 **BRFSS 2015 健康指标数据集**，用于糖尿病风险二分类预测。

## 下载方式

### 方式一：Kaggle
数据集名称：`diabetes_binary_health_indicators_BRFSS2015.csv`
Kaggle 地址：https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset

### 方式二：UCI（数据源头）
https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators

## 放置位置

下载后将 CSV 文件命名为 `diabetes_binary_health_indicators_BRFSS2015.csv`，
放到本目录 `data/` 下（与本 README 同级）。

> 注意：原始数据集约 22MB，未提交到 Git 仓库（已被 `.gitignore` 排除）。

## 数据字段说明

| 字段 | 含义 | 取值 |
|---|---|---|
| Diabetes_binary | 是否患糖尿病(目标变量) | 0=否, 1=是 |
| HighBP | 高血压 | 0/1 |
| HighChol | 高胆固醇 | 0/1 |
| CholCheck | 近5年是否检查胆固醇 | 0/1 |
| BMI | 身体质量指数 | 连续值 |
| Smoker | 是否吸烟 | 0/1 |
| Stroke | 是否中风 | 0/1 |
| HeartDiseaseorAttack | 心脏病或心梗 | 0/1 |
| PhysActivity | 近30天是否运动 | 0/1 |
| Fruits | 是否每天吃水果 | 0/1 |
| Veggies | 是否每天吃蔬菜 | 0/1 |
| HvyAlcoholConsump | 是否重度饮酒 | 0/1 |
| AnyHealthcare | 是否有医保 | 0/1 |
| NoDocbcCost | 是否因费用无法就医 | 0/1 |
| GenHlth | 总体健康状况 | 1优-5差 |
| MentHlth | 近30天心理不健康天数 | 0-30 |
| PhysHlth | 近30天身体不健康天数 | 0-30 |
| DiffWalk | 是否行走困难 | 0/1 |
| Sex | 性别 | 0女/1男 |
| Age | 年龄段 | 1-13 |
| Education | 教育程度 | 1-6 |
| Income | 收入等级 | 1-8 |

- 样本量：253,680 行
- 糖尿病患者占比：约 13.93%（存在类别不平衡，需 SMOTE 处理）
