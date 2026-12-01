"""12月1日（day02）任务1 · L1 基础：Spark SQL 数据家底清单（按 type 分组统计）。

业务问题：
    先把数据集的家底数清楚：三类循环各有多少行，才知道这个数据集能回答哪些问题、
    不能回答哪些。

输入：
    目录卡 metadata.csv

运行方式：
    spark-submit src/1201_task01_l1_sql_type_count.py
"""

import argparse
from pathlib import Path
import sys

# 自动把项目根目录加入 Python 搜索路径，支持直接 `spark-submit src/1201_task01_l1_sql_type_count.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.config_loader import load_config, to_local_uri
from src.common.spark_utils import create_spark_session


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="12月1日任务1 · L1 基础：用 Spark SQL 按 type 分组统计记录数"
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

    spark = create_spark_session(cfg, app_name_suffix="1201_task01_l1_sql_type_count")
    try:
        # 1. 读入 metadata.csv，用 createOrReplaceTempView 注册成临时视图 meta
        meta = spark.read.csv(
            to_local_uri(meta_path),
            header=True,
            inferSchema=True,
        )
        meta.createOrReplaceTempView("meta")

        # 2. 用 spark.sql 按 type 分组，count(*) 统计每组行数并命名为 n
        # 3. ORDER BY n DESC 按循环数从多到少排序，show 查看结果
        result = spark.sql(
            """
            SELECT type, COUNT(*) AS n
            FROM meta
            GROUP BY type
            ORDER BY n DESC
            """
        )
        result.show()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
