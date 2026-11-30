# -*- coding: utf-8 -*-
"""SQLite 数据库读写测试：使用独立临时数据库，绝不触碰正式数据库。

运行：python scripts/test_db.py

测试原则：
  - 全程使用 tempfile 创建的独立临时数据库，通过 db_path 参数传入。
  - 禁止对正式数据库 data/diabetes_system.db 调用 clear_predictions() 或
    任何写操作，正式库内容在测试前后保持不变。
  - 测试结束后清理临时数据库文件。
  - 覆盖：新增、查询、倒序排列、删除单条、清空、重新连接后的持久化、重复初始化。
"""
import os
import sys
import sqlite3
import tempfile

# 保证既能从项目根目录运行，也能直接运行本脚本
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts import db


def _snapshot(conn_path):
    """返回正式库（或任意库）predictions 表的 id 列表，用于断言未被改动。"""
    conn = sqlite3.connect(conn_path)
    ids = [r[0] for r in conn.execute("SELECT id FROM predictions ORDER BY id")]
    conn.close()
    return ids


def main():
    print("=== SQLite 数据库读写测试（独立临时库）===\n")

    # 正式数据库路径（只读快照，绝不写入）
    formal_db = db.DB_PATH
    formal_existed = os.path.exists(formal_db)
    formal_ids_before = _snapshot(formal_db) if formal_existed else None

    # 创建独立临时数据库目录与文件
    tmp_dir = tempfile.mkdtemp(prefix="diabetes_test_db_")
    tmp_db = os.path.join(tmp_dir, "test.db")
    print(f"[临时库] {tmp_db}\n")

    try:
        # 0. 初始化临时库（幂等）
        db.init_db(db_path=tmp_db)
        exp = db.fetch_experiments(db_path=tmp_db)
        info = db.fetch_model_info(db_path=tmp_db)
        assert len(exp) == 4, "临时库实验指标条数错误"
        assert info["best_model"] == "随机森林", "临时库最佳模型错误"
        print("[0] 初始化通过：实验指标", len(exp), "条，最佳模型",
              info["best_model"])

        # 1. 新增
        id1 = db.insert_prediction(
            {"Sex": 1, "Age": 9, "BMI": 38.0, "HighBP": 1}, 1, 93.3,
            "随机森林", db_path=tmp_db)
        id2 = db.insert_prediction(
            {"Sex": 0, "Age": 3, "BMI": 22.0, "HighBP": 0}, 0, 1.3,
            "随机森林", db_path=tmp_db)
        assert id1 and id2, "新增失败"
        print(f"[1] 新增通过：两条记录 id={id1},{id2}，总数",
              db.count_predictions(db_path=tmp_db))

        # 2. 查询（倒序）
        rows = db.fetch_predictions(desc=True, db_path=tmp_db)
        assert len(rows) == 2, "查询数量错误"
        assert rows[0]["id"] == max(id1, id2), "倒序排序错误"
        assert rows[1]["id"] == min(id1, id2), "倒序排序错误"
        assert db.fetch_prediction(id1, db_path=tmp_db)["predicted"] == 1, \
            "单条查询错误"
        print("[2] 查询通过：倒序排列正确（新记录在前），单条详情可读")

        # 3. 删除单条
        db.delete_prediction(id2, db_path=tmp_db)
        assert db.count_predictions(db_path=tmp_db) == 1, "删除单条失败"
        assert db.fetch_prediction(id2, db_path=tmp_db) is None, "删除后仍可查到"
        print("[3] 删除单条通过，剩余", db.count_predictions(db_path=tmp_db))

        # 4. 清空（仅作用于临时库）
        db.clear_predictions(db_path=tmp_db)
        assert db.count_predictions(db_path=tmp_db) == 0, "清空失败"
        print("[4] 清空通过，剩余", db.count_predictions(db_path=tmp_db))

        # 5. 重新连接后的持久化（全新连接读磁盘）
        db.insert_prediction({"Sex": 1, "Age": 5, "BMI": 26.0}, 1, 55.0,
                             "随机森林", db_path=tmp_db)
        conn = sqlite3.connect(tmp_db)
        n = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        conn.close()
        assert n == 1, "重新连接后数据丢失"
        print("[5] 重新连接持久化通过：全新连接读磁盘 predictions =", n)

        # 6. 重复初始化（幂等：不覆盖、不重复导入）
        db.init_db(db_path=tmp_db)
        assert db.count_predictions(db_path=tmp_db) == 1, "init_db 覆盖了预测记录"
        assert len(db.fetch_experiments(db_path=tmp_db)) == 4, "init_db 重复导入实验指标"
        print("[6] 重复初始化通过：预测记录未覆盖，实验指标仍为 4 条")

        # 7. 断言正式数据库未被改动
        if formal_existed:
            formal_ids_after = _snapshot(formal_db)
            assert formal_ids_after == formal_ids_before, \
                "正式数据库预测记录在测试中被改动！"
            print("[7] 正式数据库保护通过：预测记录 id 列表与测试前完全一致")
        else:
            print("[7] 正式数据库原本不存在，跳过保护断言")

        print("\n全部测试通过 ✅（临时库已就绪，将在清理阶段删除）")

    finally:
        # 清理临时数据库，确保不残留
        try:
            if os.path.exists(tmp_db):
                os.remove(tmp_db)
            if os.path.isdir(tmp_dir):
                os.rmdir(tmp_dir)
            print(f"\n[清理] 临时库已删除：{tmp_db}")
        except OSError as e:
            print(f"\n[清理] 临时库清理失败（可手动删除）：{e}")


if __name__ == "__main__":
    main()
