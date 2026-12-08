"""12月2日（day03）任务4 · L2 进阶：阶段交付（将循环级 7 特征表落盘 Parquet 并读回校验）。

业务问题：
    把 2794 个循环的 7 个特征写成 parquet 交付，再读回核对行数与列数——
    交出去之前先自己证明它对。

输入：
    原始时序目录 data/*.csv 与目录卡 metadata.csv

输出：
    data/processed/t3_cycle_features.parquet（2794 行 × 12 列）

运行方式：
    spark-submit src/1202_task04_l2_export_parquet.py
"""

import argparse
from pathlib import Path
import sys

# 自动把项目根目录加入 Python 搜索路径，支持直接 `spark-submit src/1202_task04_l2_export_parquet.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pyspark.sql import functions as F

from src.common.config_loader import load_config, to_local_uri
from src.common.spark_utils import create_spark_session


NUMERIC_COLS = [
    "Voltage_measured",
    "Current_measured",
    "Temperature_measured",
    "Time",
]

GROUP_KEYS = [
    "_fname",
    "battery_id",
    "ambient_temperature",
    "uid",
    "Capacity",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="12月2日任务4 · L2 进阶：落盘 t3_cycle_features.parquet 并读回核对"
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

    processed_dir = Path(cfg["resolved_paths"].get("processed_dir", PROJECT_ROOT / "data" / "processed"))
    processed_dir.mkdir(parents=True, exist_ok=True)
    out_path = processed_dir / "t3_cycle_features.parquet"

    glob_uri = f"{to_local_uri(data_dir)}/*.csv"
    out_uri = to_local_uri(out_path)

    spark = create_spark_session(cfg, app_name_suffix="1202_task04_l2_export_parquet")
    try:
        # 1. 读入 data/*.csv 提取 _fname 并 cache；读 metadata.csv；inner join 后 filter type='discharge'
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
            inferSchema=True,
        ).select("filename", "type", "battery_id", "ambient_temperature", "uid", "Capacity")

        dis = d.join(
            F.broadcast(meta),
            d["_fname"] == meta["filename"],
            how="inner",
        ).filter(F.col("type") == "discharge")

        # 2. 把四个测量列 cast 成 double，按五个键分组 agg 出 7 个特征，得到 cycle 表
        for col_name in NUMERIC_COLS:
            dis = dis.withColumn(col_name, F.col(col_name).cast("double"))

        cycle = (
            dis.groupBy(*GROUP_KEYS)
            .agg(
                F.count("*").alias("n_points"),
                F.avg("Voltage_measured").alias("v_mean"),
                F.stddev("Voltage_measured").alias("v_std"),
                F.avg("Current_measured").alias("i_mean"),
                F.avg("Temperature_measured").alias("temp_mean"),
                F.max("Temperature_measured").alias("temp_max"),
                (F.max("Time") - F.min("Time")).alias("discharge_duration"),
            )
            .cache()
        )

        # 3. 以 overwrite 模式落盘至 data/processed/t3_cycle_features.parquet
        written_rows = cycle.count()
        cycle.write.mode("overwrite").parquet(out_uri)

        # 4. 用 spark.read.parquet 读回，核对行数与列数
        readback = spark.read.parquet(out_uri)
        readback_rows = readback.count()
        readback_cols = len(readback.columns)

        # 5. 按 WRITTEN / READBACK / COLS 三个标记打印结果
        print(f"WRITTEN {written_rows}")
        print(f"READBACK {readback_rows}")
        print(f"COLS {readback_cols}")

        cycle.unpersist()
        d.unpersist()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
