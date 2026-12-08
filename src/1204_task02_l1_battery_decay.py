"""12月4日（day05）任务2 · L1 基础：衰减量（按电池统计绝对衰减量并降序取前 5）。

业务问题：
    项目要从一批电池里挑典型样本，老得快用首尾 SOH 之差衡量；按电池分组算衰减量
    并降序排列，定位衰减最快的电池。

输入：
    原始 CSV 文件 metadata.csv

运行方式：
    spark-submit src/1204_task02_l1_battery_decay.py
"""

import argparse
from pathlib import Path
import sys

# 自动把项目根目录加入 Python 搜索路径，支持直接 `spark-submit src/1204_task02_l1_battery_decay.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pyspark.sql import functions as F

from src.common.config_loader import load_config, to_local_uri
from src.common.spark_utils import create_spark_session


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="12月4日任务2 · L1 基础：按电池分组计算绝对衰减量 decay 并降序取前 5"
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

    spark = create_spark_session(cfg, app_name_suffix="1204_task02_l1_battery_decay")
    try:
        # 1. 读数据、生成 cap 与 soh，并按 type='discharge' 且 cap 在 0.5~2.05 过滤得到 dis
        dis = (
            spark.read.csv(to_local_uri(meta_path), header=True, inferSchema=True)
            .withColumn("cap", F.col("Capacity").cast("double"))
            .withColumn("soh", F.col("cap") / F.lit(rated_capacity))
            .filter(F.col("type") == "discharge")
            .filter((F.col("cap") >= cap_min) & (F.col("cap") <= cap_max))
        )

        # 2. 按 battery_id 分组聚合：max(soh) 为 soh_start，min(soh) 为 soh_end
        # 3. 新增 decay = soh_start - soh_end（在原始浮点上计算，确保四舍五入精度一致）
        decay_df = (
            dis.groupBy("battery_id")
            .agg(
                F.max("soh").alias("soh_start"),
                F.min("soh").alias("soh_end"),
            )
            .withColumn("decay", F.col("soh_start") - F.col("soh_end"))
            .cache()
        )

        # 4. 打印参与统计的电池数，再按 decay 降序显示前 5 行（固定 4 位小数）
        print(f"BATTERIES {decay_df.count()}")
        (
            decay_df.orderBy(F.col("decay").desc())
            .select(
                "battery_id",
                F.round("soh_start", 4).cast("decimal(10, 4)").alias("soh_start"),
                F.round("soh_end", 4).cast("decimal(10, 4)").alias("soh_end"),
                F.round("decay", 4).cast("decimal(10, 4)").alias("decay"),
            )
            .show(5)
        )

        decay_df.unpersist()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
