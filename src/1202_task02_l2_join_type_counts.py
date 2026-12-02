"""12月2日（day03）任务2 · L2 进阶：JOIN 命中率（关联后按 type 统计原始时序行数）。

业务问题：
    关联完成后按类型数一数，确认放电记录有多少——它是后面按循环聚合成特征表的
    唯一原料。

输入：
    原始时序目录 data/*.csv 与目录卡 metadata.csv

运行方式：
    spark-submit src/1202_task02_l2_join_type_counts.py
"""

import argparse
from pathlib import Path
import sys

# 自动把项目根目录加入 Python 搜索路径，支持直接 `spark-submit src/1202_task02_l2_join_type_counts.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pyspark.sql import functions as F

from src.common.config_loader import load_config, to_local_uri
from src.common.spark_utils import create_spark_session


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="12月2日任务2 · L2 进阶：关联目录卡后按 type 统计原始时序采样行数"
    )
    parser.add_argument(
        "--config", default="config/config.yaml", help="配置文件路径"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    raw_dir = Path(cfg["resolved_paths"]["raw_dataset_dir"])
    data_dir = raw_dir / "data"
    meta_path = raw_dir / "metadata.csv"

    if not data_dir.exists():
        raise FileNotFoundError(f"找不到原始时序目录 data/: {data_dir}")
    if not meta_path.exists():
        raise FileNotFoundError(f"找不到目录卡 metadata.csv: {meta_path}")

    glob_uri = f"{to_local_uri(data_dir)}/*.csv"

    spark = create_spark_session(cfg, app_name_suffix="1202_task02_l2_join_type_counts")
    try:
        # 1. 读入 data/*.csv 提取 _fname 并 cache；读入 metadata.csv
        d = (
            spark.read.csv(glob_uri, header=True, inferSchema=False)
            .withColumn(
                "_fname",
                F.regexp_extract(F.input_file_name(), r"(\d+\.csv)$", 1),
            )
            .cache()
        )
        meta = spark.read.csv(
            to_local_uri(meta_path),
            header=True,
            inferSchema=False,
        ).select("filename", "type")

        # 2. 按 _fname = filename 做 inner join 得到 joined（小表广播优化）
        joined = d.join(
            F.broadcast(meta),
            d["_fname"] == meta["filename"],
            how="inner",
        )

        # 3. 对 joined 按 type 分组 count()，按行数降序排列
        type_rows = (
            joined.groupBy("type")
            .count()
            .orderBy(F.col("count").desc())
            .collect()
        )

        # 4. 遍历 collect() 结果，按「TYPE 类型 行数」格式打印
        for row in type_rows:
            print(f"TYPE {row['type']} {row['count']}")

        d.unpersist()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
