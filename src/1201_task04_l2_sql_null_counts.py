"""12月1日（day02）任务4 · L2 进阶：数据质量问题清单（统计三类设计性缺失空值行数）。

业务问题：
    把三类设计性缺失一次数清，给阶段门交一份数据质量问题清单，证明至少 3 类问题、
    每类有数量。

输入：
    目录卡 metadata.csv

运行方式：
    spark-submit src/1201_task04_l2_sql_null_counts.py
"""

import argparse
from pathlib import Path
import sys

# 自动把项目根目录加入 Python 搜索路径，支持直接 `spark-submit src/1201_task04_l2_sql_null_counts.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.config_loader import load_config, to_local_uri
from src.common.spark_utils import create_spark_session


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="12月1日任务4 · L2 进阶：统计目录卡 Capacity / Re / Rct 三列空值行数"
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

    spark = create_spark_session(cfg, app_name_suffix="1201_task04_l2_sql_null_counts")
    try:
        # 1. 读入 metadata.csv 并注册临时视图 m
        meta = spark.read.csv(
            to_local_uri(meta_path),
            header=True,
            inferSchema=True,
        )
        meta.createOrReplaceTempView("m")

        # 2. 分别统计 Capacity / Re / Rct 三列 IS NULL 的行数（列别名 n）
        # 3. 依次打印三段标题与对应的统计结果
        for col_name in ["Capacity", "Re", "Rct"]:
            print(f"=== {col_name} 空值 ===")
            spark.sql(
                f"""
                SELECT COUNT(*) AS n
                FROM m
                WHERE {col_name} IS NULL
                """
            ).show()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
