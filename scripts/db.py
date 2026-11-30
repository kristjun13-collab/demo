# -*- coding: utf-8 -*-
"""糖尿病风险预测系统 —— SQLite 数据库层。

使用 Python 内置 sqlite3 实现，简单稳定，无额外依赖。

数据库文件：data/diabetes_system.db

三张表：
  1. predictions       —— 预测记录（预测时间、输入指标、类别、分数、模型名）
  2. model_experiments —— 四种模型的真实实验指标（从 metrics.csv 导入，不伪造）
  3. model_info        —— 当前最佳模型名称、模型版本、数据库结构版本、训练信息

本系统为毕业设计演示系统，不存储真实身份信息，不用于真实临床诊断。

说明：所有函数均接受可选的 db_path 参数。默认使用正式数据库
data/diabetes_system.db；测试时可传入独立临时路径，从而完全不触碰正式库。
"""
import os
import json
import sqlite3
import datetime

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE, "data")
DB_PATH = os.path.join(DATA_DIR, "diabetes_system.db")

# 模型版本：随模型/特征/训练流程的变更而递增
MODEL_VERSION = "1.0"
# 数据库结构版本：随三张表 schema 的变更而递增
SCHEMA_VERSION = "1.0"


def get_conn(db_path=None):
    """获取数据库连接（自动创建文件与目录）。

    db_path 为 None 时使用正式数据库；传入路径则使用该路径（测试用临时库）。
    """
    path = db_path or DB_PATH
    if path != ":memory:":
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path=None):
    """初始化数据库：建表 + 导入实验指标 + 写入模型信息（幂等）。

    db_path 为 None 时初始化正式数据库；传入路径则初始化该路径的库（测试用）。
    """
    conn = get_conn(db_path)
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE IF NOT EXISTS predictions (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at  TEXT NOT NULL,          -- 预测时间（ISO 8601）
            input_json  TEXT NOT NULL,          -- 输入健康指标（JSON）
            predicted   INTEGER NOT NULL,       -- 预测类别 0/1
            score       REAL NOT NULL,          -- 模型正类输出分数（0~100）
            model_name  TEXT NOT NULL           -- 使用的模型名称
        );

        CREATE TABLE IF NOT EXISTS model_experiments (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            model_name  TEXT NOT NULL,          -- 算法名称
            accuracy    REAL NOT NULL,
            precision   REAL NOT NULL,
            recall      REAL NOT NULL,
            f1          REAL NOT NULL,
            roc_auc     REAL NOT NULL,
            train_time  REAL NOT NULL,          -- 该模型真实训练耗时（秒）
            is_best     INTEGER NOT NULL DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS model_info (
            id             INTEGER PRIMARY KEY AUTOINCREMENT,
            best_model     TEXT NOT NULL,       -- 最佳模型名称
            model_version  TEXT NOT NULL,       -- 模型版本号（模型/训练流程）
            schema_version TEXT NOT NULL,       -- 数据库结构版本号
            train_seconds  REAL NOT NULL,       -- 最佳模型真实训练耗时（秒）
            trained_at     TEXT NOT NULL,       -- 训练产物真实生成时间（来自 metrics.csv 文件时间）
            description    TEXT NOT NULL DEFAULT ''
        );
        """
    )
    conn.commit()

    # 兼容迁移：旧版 model_info 表字段语义错误（version 实为结构版本、
    # trained_at 实为首次初始化时间）。检测到旧结构则重建该表并写入正确信息，
    # 不影响 predictions / model_experiments 中的真实数据。
    _migrate_model_info(conn)

    # 导入四种模型真实实验指标（仅当表为空时导入，避免重复/覆盖）
    cur.execute("SELECT COUNT(*) FROM model_experiments")
    if cur.fetchone()[0] == 0:
        _import_experiment_metrics(conn)

    # 写入最佳模型信息（仅当表为空时写入）
    cur.execute("SELECT COUNT(*) FROM model_info")
    if cur.fetchone()[0] == 0:
        _write_model_info(conn)

    conn.close()


def _migrate_model_info(conn):
    """将旧版 model_info 表迁移到新字段结构（幂等，只做一次）。

    旧结构：best_model / version / trained_at / description
    新结构：best_model / model_version / schema_version /
            train_seconds / trained_at / description
    """
    cur = conn.cursor()
    cur.execute("PRAGMA table_info(model_info)")
    cols = [r["name"] for r in cur.fetchall()]
    # 新结构已包含 model_version 与 schema_version 列，无需迁移
    if "model_version" in cols and "schema_version" in cols:
        return
    # 否则重建 model_info（该表仅含静态模型元信息，可安全重建）
    cur.execute("DROP TABLE IF EXISTS model_info")
    cur.execute(
        """
        CREATE TABLE model_info (
            id             INTEGER PRIMARY KEY AUTOINCREMENT,
            best_model     TEXT NOT NULL,
            model_version  TEXT NOT NULL,
            schema_version TEXT NOT NULL,
            train_seconds  REAL NOT NULL,
            trained_at     TEXT NOT NULL,
            description    TEXT NOT NULL DEFAULT ''
        );
        """
    )
    conn.commit()


def _import_experiment_metrics(conn):
    """从 models/metrics.csv 导入四种模型的真实实验指标，不伪造、不重算。"""
    import csv
    metrics_path = os.path.join(BASE, "models", "metrics.csv")
    if not os.path.exists(metrics_path):
        return
    cur = conn.cursor()
    # 找出 ROC_AUC 最高的模型作为最佳模型
    rows = []
    best_name = None
    best_auc = -1.0
    with open(metrics_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            name = r["模型"]
            auc = float(r["ROC_AUC"])
            rows.append((name, r["Accuracy"], r["Precision"], r["Recall"],
                         r["F1"], r["ROC_AUC"], r["训练时间_秒"]))
            if auc > best_auc:
                best_auc = auc
                best_name = name
    for (name, acc, prec, rec, f1, auc, t) in rows:
        cur.execute(
            "INSERT INTO model_experiments "
            "(model_name, accuracy, precision, recall, f1, roc_auc, train_time, is_best) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (name, float(acc), float(prec), float(rec), float(f1),
             float(auc), float(t), 1 if name == best_name else 0),
        )
    conn.commit()


def _write_model_info(conn):
    """从真实训练产物写入 model_info，不伪造训练时间。

    - best_model     ：来自 models/best_model_name.txt
    - model_version  ：MODEL_VERSION（模型/训练流程版本）
    - schema_version ：SCHEMA_VERSION（数据库结构版本）
    - train_seconds  ：最佳模型在 metrics.csv 中的真实训练耗时（秒）
    - trained_at     ：metrics.csv 文件的真实修改时间（训练产物生成时间），
                       绝不使用数据库首次初始化时间冒充训练时间。
    """
    name_path = os.path.join(BASE, "models", "best_model_name.txt")
    best_name = "未知"
    if os.path.exists(name_path):
        with open(name_path, "r", encoding="utf-8") as f:
            best_name = f.read().strip()

    # 从 metrics.csv 读取最佳模型的真实训练耗时（秒）
    train_seconds = 0.0
    metrics_path = os.path.join(BASE, "models", "metrics.csv")
    if os.path.exists(metrics_path):
        import csv
        with open(metrics_path, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("模型") == best_name:
                    train_seconds = float(r.get("训练时间_秒", 0.0))
                    break

    # 训练产物真实生成时间：metrics.csv 的文件修改时间（不是初始化时间）
    if os.path.exists(metrics_path):
        mtime = os.path.getmtime(metrics_path)
        trained_at = datetime.datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M:%S")
    else:
        trained_at = "未知（缺少 metrics.csv）"

    cur = conn.cursor()
    cur.execute(
        "INSERT INTO model_info (best_model, model_version, schema_version, "
        "train_seconds, trained_at, description) VALUES (?, ?, ?, ?, ?, ?)",
        (best_name, MODEL_VERSION, SCHEMA_VERSION, train_seconds, trained_at,
         "基于 BRFSS 2015 数据训练，四种算法（逻辑回归/决策树/随机森林/XGBoost）"
         "按测试集 ROC-AUC 选出最佳模型。"),
    )
    conn.commit()


# ---------------------------------------------------------------------------
# 预测记录 CRUD
# ---------------------------------------------------------------------------
def insert_prediction(input_dict, predicted, score, model_name, db_path=None):
    """保存一条预测记录。score 为 0~100 的模型正类输出分数。"""
    conn = get_conn(db_path)
    cur = conn.cursor()
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cur.execute(
        "INSERT INTO predictions (created_at, input_json, predicted, score, model_name) "
        "VALUES (?, ?, ?, ?, ?)",
        (now, json.dumps(input_dict, ensure_ascii=False),
         int(predicted), float(score), model_name),
    )
    conn.commit()
    row_id = cur.lastrowid
    conn.close()
    return row_id


def fetch_predictions(desc=True, db_path=None):
    """按时间排序读取所有预测记录。"""
    conn = get_conn(db_path)
    cur = conn.cursor()
    order = "DESC" if desc else "ASC"
    cur.execute(f"SELECT * FROM predictions ORDER BY id {order}")
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def fetch_prediction(pid, db_path=None):
    """读取单条预测记录。"""
    conn = get_conn(db_path)
    cur = conn.cursor()
    cur.execute("SELECT * FROM predictions WHERE id = ?", (pid,))
    r = cur.fetchone()
    conn.close()
    return dict(r) if r else None


def delete_prediction(pid, db_path=None):
    """删除单条预测记录。"""
    conn = get_conn(db_path)
    cur = conn.cursor()
    cur.execute("DELETE FROM predictions WHERE id = ?", (pid,))
    conn.commit()
    conn.close()


def clear_predictions(db_path=None):
    """清空所有预测记录。

    警告：默认操作正式数据库。测试时务必传入独立临时库路径，
    绝不可对正式数据库调用本函数清空用户真实预测记录。
    """
    conn = get_conn(db_path)
    cur = conn.cursor()
    cur.execute("DELETE FROM predictions")
    conn.commit()
    conn.close()


def count_predictions(db_path=None):
    conn = get_conn(db_path)
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM predictions")
    n = cur.fetchone()[0]
    conn.close()
    return n


# ---------------------------------------------------------------------------
# 实验结果 / 模型信息读取
# ---------------------------------------------------------------------------
def fetch_experiments(db_path=None):
    conn = get_conn(db_path)
    cur = conn.cursor()
    cur.execute("SELECT * FROM model_experiments ORDER BY roc_auc DESC")
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def fetch_model_info(db_path=None):
    conn = get_conn(db_path)
    cur = conn.cursor()
    cur.execute("SELECT * FROM model_info ORDER BY id DESC LIMIT 1")
    r = cur.fetchone()
    conn.close()
    return dict(r) if r else None


if __name__ == "__main__":
    # 独立运行：初始化数据库并做一次自检
    init_db()
    print("数据库初始化完成:", DB_PATH)
    print("预测记录数:", count_predictions())
    print("实验指标条数:", len(fetch_experiments()))
    print("模型信息:", fetch_model_info())
