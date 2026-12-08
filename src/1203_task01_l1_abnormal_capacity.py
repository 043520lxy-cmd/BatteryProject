"""12月3日（day04）任务1 · L1 基础：异常容量统计（空数组 / 零容量 / 超上限）。

业务问题：
    清洗的第一步不是动手改数据，而是先数清放电容量里三类典型异常——
    空数组、数值 0、超过上限，为后面定清洗口径提供依据。

输入：
    目录卡文件 metadata.csv

运行方式：
    spark-submit src/1203_task01_l1_abnormal_capacity.py
"""

import argparse
from pathlib import Path
import sys

# 自动把项目根目录加入 Python 搜索路径，支持直接 `spark-submit src/1203_task01_l1_abnormal_capacity.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pyspark.sql import functions as F

from src.common.config_loader import load_config, to_local_uri
from src.common.spark_utils import create_spark_session


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="12月3日任务1 · L1 基础：统计放电容量三类典型异常行数"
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

    spark = create_spark_session(cfg, app_name_suffix="1203_task01_l1_abnormal_capacity")
    try:
        # 1. 读 metadata.csv，将 Capacity 转字符串后正则去掉 [] 再转 double 生成数值列 cap
        meta = spark.read.csv(
            to_local_uri(meta_path),
            header=True,
            inferSchema=True,
        ).withColumn(
            "cap",
            F.regexp_replace(F.col("Capacity").cast("string"), r"[\[\]]", "").cast(
                "double"
            ),
        )

        # 2. 只保留 type 为 discharge 的放电记录
        dis = meta.filter(F.col("type") == "discharge").cache()

        # 3. 统计原 Capacity 去空白后等于 '[]' 的条数
        empty_arr = dis.filter(F.trim(F.col("Capacity").cast("string")) == "[]").count()
        print(f"EMPTY_ARR {empty_arr}")

        # 4. 统计数值列 cap 等于 0 的条数
        zero_cap = dis.filter(F.col("cap") == 0).count()
        print(f"ZERO_CAP {zero_cap}")

        # 5. 统计数值列 cap 大于 2.05 的条数
        over_cap = dis.filter(F.col("cap") > cap_max).count()
        print(f"OVER_CAP {over_cap}")

        dis.unpersist()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
