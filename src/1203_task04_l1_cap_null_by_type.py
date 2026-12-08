"""12月3日（day04）任务4 · L1 基础：清洗规则文档（按 type 统计总行数与容量空值数）。

业务问题：
    把容量缺失的性质说清楚：按 type 统计行数和容量空值，证明 charge 与 impedance
    的空容量是设计性缺失，而不是脏数据。

输入：
    目录卡文件 metadata.csv

运行方式：
    spark-submit src/1203_task04_l1_cap_null_by_type.py
"""

import argparse
from pathlib import Path
import sys

# 自动把项目根目录加入 Python 搜索路径，支持直接 `spark-submit src/1203_task04_l1_cap_null_by_type.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pyspark.sql import functions as F

from src.common.config_loader import load_config, to_local_uri
from src.common.spark_utils import create_spark_session


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="12月3日任务4 · L1 基础：按 type 统计行数与 cap 空值数"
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

    spark = create_spark_session(cfg, app_name_suffix="1203_task04_l1_cap_null_by_type")
    try:
        # 1. 读 metadata.csv，把 Capacity 去 [] 后转 double 生成 cap
        meta = spark.read.csv(
            to_local_uri(meta_path), header=True, inferSchema=True
        ).withColumn(
            "cap",
            F.regexp_replace(F.col("Capacity").cast("string"), r"[\[\]]", "").cast(
                "double"
            ),
        )

        # 2. 按 type 分组统计总行数与 cap 为空值的行数，按 type 升序排列
        rows = (
            meta.groupBy("type")
            .agg(
                F.count("*").alias("total_rows"),
                F.sum(F.when(F.col("cap").isNull(), 1).otherwise(0)).alias("cap_null"),
            )
            .orderBy("type")
            .collect()
        )

        # 3. 逐组打印 TYPE 类型 该类行数 CAP_NULL 空值数
        for row in rows:
            print(f"TYPE {row['type']} {row['total_rows']} CAP_NULL {row['cap_null']}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
