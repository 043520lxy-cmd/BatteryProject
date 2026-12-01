"""任务3 · L2 进阶：用 Spark 对比 B0005 / B0006 / B0007 的首尾 SOH 与衰减量。

业务问题：
    L1 只画了 B0005 一块电池的曲线。一块衰减快可能是偶然，把 B0005、B0006、
    B0007 放在一起比对首尾 SOH，才能看出不同电池老化快慢不一样，为后面挑典型
    样本提供依据。

输入：
    目录卡 metadata.csv

运行方式：
    spark-submit src/task03_l2_soh_compare.py
"""

import argparse
from pathlib import Path
import sys

# 自动把项目根目录加入 Python 搜索路径，支持直接 `spark-submit src/task03_l2_soh_compare.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pyspark.sql import functions as F

from src.common.config_loader import load_config, to_local_uri
from src.common.spark_utils import create_spark_session


TARGET_BATTERIES = ["B0005", "B0006", "B0007"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="任务3 · L2 进阶：对比 B0005/B0006/B0007 的首尾 SOH 与衰减量"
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

    rated_capacity = float(cfg.get("cleaning", {}).get("rated_capacity_ah", 2.0))

    spark = create_spark_session(cfg, app_name_suffix="task03_l2_soh_compare")
    try:
        # 1. 读入 metadata.csv，筛出放电记录，算出 SOH（Capacity ÷ 2.0）
        meta = spark.read.csv(
            to_local_uri(meta_path),
            header=True,
            inferSchema=True,
        )

        discharge_df = (
            meta.filter(F.col("type") == "discharge")
            .withColumn("uid", F.col("uid").cast("int"))
            .withColumn("Capacity", F.col("Capacity").cast("double"))
            .withColumn("SOH", F.col("Capacity") / F.lit(rated_capacity))
            .filter(F.col("SOH").isNotNull())
        )

        # 2. 依次取 B0005、B0006、B0007，按 uid 排序取最早一行和最晚一行的 SOH
        # 3. 打印每块电池的首、末 SOH 与衰减量（首减末），三行对比
        for bat_id in TARGET_BATTERIES:
            bat_df = discharge_df.filter(F.col("battery_id") == bat_id)
            first_soh = bat_df.orderBy(F.col("uid").asc()).first()["SOH"]
            last_soh = bat_df.orderBy(F.col("uid").desc()).first()["SOH"]
            fade = first_soh - last_soh
            print(
                f"{bat_id} 首={first_soh:.4f} 末={last_soh:.4f} 衰减={fade:.4f}"
            )
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
