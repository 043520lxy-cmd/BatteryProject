"""12月1日（day02）任务1 · L2 进阶：Spark SQL 数电池组（去重统计电池总数与前 5 编号）。

业务问题：
    先认识这批数据涉及多少块电池、编号长什么样，才知道按电池分组时怎么区分一块电池。

输入：
    目录卡 metadata.csv

运行方式：
    spark-submit src/1201_task01_l2_sql_battery_count.py
"""

import argparse
from pathlib import Path
import sys

# 自动把项目根目录加入 Python 搜索路径，支持直接 `spark-submit src/1201_task01_l2_sql_battery_count.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.config_loader import load_config, to_local_uri
from src.common.spark_utils import create_spark_session


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="12月1日任务1 · L2 进阶：用 Spark SQL 统计不同电池块数并查看前 5 个编号"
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

    spark = create_spark_session(cfg, app_name_suffix="1201_task01_l2_sql_battery_count")
    try:
        # 1. 读入 metadata.csv 并注册临时视图 meta
        meta = spark.read.csv(
            to_local_uri(meta_path),
            header=True,
            inferSchema=True,
        )
        meta.createOrReplaceTempView("meta")

        # 2. 用 COUNT(DISTINCT battery_id) 数出不同电池块数，列别名 batteries，show 查看
        battery_total = spark.sql(
            """
            SELECT COUNT(DISTINCT battery_id) AS batteries
            FROM meta
            """
        )
        battery_total.show()

        # 3. 用 SELECT DISTINCT battery_id 取不同编号，按编号升序取前 5 个并 show 查看
        top5_batteries = spark.sql(
            """
            SELECT DISTINCT battery_id
            FROM meta
            ORDER BY battery_id
            LIMIT 5
            """
        )
        top5_batteries.show()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
