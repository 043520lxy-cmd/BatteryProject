"""12月4日（day05）任务1 · L2 进阶：挑典型电池（按有效循环数排名取前 5 块电池）。

业务问题：
    L1 数清了 B0005 的循环数；挑画图样本不能只盯着一块电池，要按有效循环点数
    给全部电池排名——点数越多记录越完整，越适合作为出图样本。

输入：
    原始 CSV 文件 metadata.csv

运行方式：
    spark-submit src/1204_task01_l2_top_batteries.py
"""

import argparse
from pathlib import Path
import sys

# 自动把项目根目录加入 Python 搜索路径，支持直接 `spark-submit src/1204_task01_l2_top_batteries.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pyspark.sql import functions as F

from src.common.config_loader import load_config, to_local_uri
from src.common.spark_utils import create_spark_session


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="12月4日任务1 · L2 进阶：按有效放电循环点数对全部电池降序排名取前 5"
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

    spark = create_spark_session(cfg, app_name_suffix="1204_task01_l2_top_batteries")
    try:
        # 1. 读入 metadata.csv，生成 cap 与 soh，筛出 discharge 且 cap 在 0.5~2.05 的有效集 dis
        dis = (
            spark.read.csv(to_local_uri(meta_path), header=True, inferSchema=True)
            .withColumn("cap", F.col("Capacity").cast("double"))
            .withColumn("soh", F.col("cap") / F.lit(rated_capacity))
            .filter(F.col("type") == "discharge")
            .filter((F.col("cap") >= cap_min) & (F.col("cap") <= cap_max))
        )

        # 2. 按 battery_id 分组计数得到 cycles
        # 3. 按 cycles 降序排列，打印 TOP_SAMPLES 标记并展示前 5 行
        top5 = (
            dis.groupBy("battery_id")
            .agg(F.count("*").alias("cycles"))
            .orderBy(F.col("cycles").desc())
            .select("battery_id", "cycles")
        )

        print("TOP_SAMPLES")
        top5.show(5)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
