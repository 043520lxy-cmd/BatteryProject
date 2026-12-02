"""12月1日（day02）任务4 · L1 基础：数据质量问题清单（统计放电容量三类异常行数）。

业务问题：
    算 SOH 之前先找茬：容量列里有三种脏数据，数清它们的量，才能定下第 4 天的清洗规则。

输入：
    目录卡 metadata.csv（仅看 type='discharge' 放电记录）

运行方式：
    spark-submit src/1201_task04_l1_sql_dq_issues.py
"""

import argparse
from pathlib import Path
import sys

# 自动把项目根目录加入 Python 搜索路径，支持直接 `spark-submit src/1201_task04_l1_sql_dq_issues.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pyspark.sql import functions as F

from src.common.config_loader import load_config, to_local_uri
from src.common.spark_utils import create_spark_session


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="12月1日任务4 · L1 基础：统计放电记录中三类异常容量的行数"
    )
    parser.add_argument(
        "--config", default="config/config.yaml", help="配置文件路径"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    meta_path = Path(cfg["resolved_paths"]["raw_dataset_dir"]) / "metadata.csv"
    if not meta_path.exists():
        raise FileNotFoundError(f"找不到目录卡 metadata.csv: {meta_path}")

    cap_max = float(cfg.get("cleaning", {}).get("capacity_max_ah", 2.05))

    spark = create_spark_session(cfg, app_name_suffix="1201_task04_l1_sql_dq_issues")
    try:
        # 1. 读入 metadata.csv，把 Capacity cast 成数值列 cap，注册临时视图 m
        meta = spark.read.csv(
            to_local_uri(meta_path),
            header=True,
            inferSchema=True,
        )
        m = meta.withColumn("cap", F.col("Capacity").cast("double"))
        m.createOrReplaceTempView("m")

        # 2. 统计空数组字符串 '[]' 的行数
        print("=== 空数组 [] 的行数 ===")
        spark.sql(
            """
            SELECT COUNT(*) AS n
            FROM m
            WHERE type = 'discharge' AND trim(Capacity) = '[]'
            """
        ).show()

        # 3. 统计容量为 0 的行数
        print("=== 容量为 0 的行数 ===")
        spark.sql(
            """
            SELECT COUNT(*) AS n
            FROM m
            WHERE type = 'discharge' AND cap = 0
            """
        ).show()

        # 4. 统计容量超过项目上限 2.05 的行数
        print(f"=== 容量超过 {cap_max} 的行数 ===")
        spark.sql(
            f"""
            SELECT COUNT(*) AS n
            FROM m
            WHERE type = 'discharge' AND cap > {cap_max}
            """
        ).show()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
