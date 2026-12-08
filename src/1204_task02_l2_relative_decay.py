"""12月4日（day05）任务2 · L2 进阶：衰减量（按电池统计相对衰减率 rel_decay 并降序取前 5）。

业务问题：
    L1 用绝对衰减量（最大 SOH - 最小 SOH）排序；换个角度看相对老化程度——
    末期 SOH 相对初期还剩几成，算相对衰减率 1 - soh_end / soh_start 再排序，
    看两种排序的结论是否一致。

输入：
    原始 CSV 文件 metadata.csv

运行方式：
    spark-submit src/1204_task02_l2_relative_decay.py
"""

import argparse
from pathlib import Path
import sys

# 自动把项目根目录加入 Python 搜索路径，支持直接 `spark-submit src/1204_task02_l2_relative_decay.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pyspark.sql import functions as F

from src.common.config_loader import load_config, to_local_uri
from src.common.spark_utils import create_spark_session


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="12月4日任务2 · L2 进阶：计算相对衰减率 rel_decay 并降序取前 5 块电池"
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

    cleaning_cfg = cfg.get("cleaning", {})
    cap_min = float(cleaning_cfg.get("capacity_min_ah", 0.50))
    cap_max = float(cleaning_cfg.get("capacity_max_ah", 2.05))
    rated_capacity = float(cleaning_cfg.get("rated_capacity_ah", 2.0))

    spark = create_spark_session(cfg, app_name_suffix="1204_task02_l2_relative_decay")
    try:
        # 1. 读数据、清洗并按 battery_id 分组得到含 soh_start、soh_end、decay 的表
        dis = (
            spark.read.csv(to_local_uri(meta_path), header=True, inferSchema=True)
            .withColumn("cap", F.col("Capacity").cast("double"))
            .withColumn("soh", F.col("cap") / F.lit(rated_capacity))
            .filter(F.col("type") == "discharge")
            .filter((F.col("cap") >= cap_min) & (F.col("cap") <= cap_max))
        )

        # 2. 造列 keep = soh_end / soh_start（剩余容量保持率），再算 rel_decay = 1 - keep
        rel_df = (
            dis.groupBy("battery_id")
            .agg(
                F.max("soh").alias("soh_start"),
                F.min("soh").alias("soh_end"),
            )
            .withColumn("decay", F.col("soh_start") - F.col("soh_end"))
            .withColumn("keep", F.col("soh_end") / F.col("soh_start"))
            .withColumn("rel_decay", F.lit(1.0) - F.col("keep"))
        )

        # 3. 打印 REL_TOP 标记，按 rel_decay 降序 show 前 5 块（固定 4 位小数）
        print("REL_TOP")
        (
            rel_df.orderBy(F.col("rel_decay").desc())
            .select(
                "battery_id",
                F.round("soh_start", 4).cast("decimal(10, 4)").alias("soh_start"),
                F.round("soh_end", 4).cast("decimal(10, 4)").alias("soh_end"),
                F.round("decay", 4).cast("decimal(10, 4)").alias("decay"),
                F.round("rel_decay", 4).cast("decimal(10, 4)").alias("rel_decay"),
            )
            .show(5)
        )
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
