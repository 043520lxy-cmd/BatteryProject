"""12月4日（day05）任务1 · L1 基础：挑典型电池（统计 B0005 有效循环数及首尾 uid）。

业务问题：
    画衰减曲线前要先挑一块记录最全的电池，B0005 是其中之一；先数清它的有效
    循环数和首尾 uid，uid 越大越新，可当时间轴用。

输入：
    原始 CSV 文件 metadata.csv

运行方式：
    spark-submit src/1204_task01_l1_b0005_uid_range.py
"""

import argparse
from pathlib import Path
import sys

# 自动把项目根目录加入 Python 搜索路径，支持直接 `spark-submit src/1204_task01_l1_b0005_uid_range.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pyspark.sql import functions as F

from src.common.config_loader import load_config, to_local_uri
from src.common.spark_utils import create_spark_session


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="12月4日任务1 · L1 基础：统计 B0005 清洗后有效循环数及首尾 uid"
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

    spark = create_spark_session(cfg, app_name_suffix="1204_task01_l1_b0005_uid_range")
    try:
        # 1. 读 metadata.csv，Capacity 转 double 生成 cap，再算 cap / 2.0 生成 soh
        # 2. 只留 type='discharge' 且 cap 在 0.5~2.05 的记录
        dis = (
            spark.read.csv(to_local_uri(meta_path), header=True, inferSchema=True)
            .withColumn("uid", F.col("uid").cast("int"))
            .withColumn("cap", F.col("Capacity").cast("double"))
            .withColumn("soh", F.col("cap") / F.lit(rated_capacity))
            .filter(F.col("type") == "discharge")
            .filter((F.col("cap") >= cap_min) & (F.col("cap") <= cap_max))
        )

        # 3. 筛出 B0005 并按 uid 升序排序
        b0005 = dis.filter(F.col("battery_id") == "B0005").orderBy("uid").cache()

        # 4. 打印有效循环数及首尾 uid
        b0005_cycles = b0005.count()
        uid_first = b0005.first()["uid"]
        uid_last = b0005.orderBy(F.col("uid").desc()).first()["uid"]

        print(f"B0005_CYCLES {b0005_cycles}")
        print(f"UID_FIRST {uid_first} UID_LAST {uid_last}")

        b0005.unpersist()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
