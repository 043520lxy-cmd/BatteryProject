"""12月2日（day03）任务3 · L2 进阶：按循环聚合 7 个建模特征。

业务问题：
    把每个放电循环聚合成建模要用的 7 个特征，产出循环级特征表，
    这是当天核心交付物的雏形。

输入：
    原始时序目录 data/*.csv 与目录卡 metadata.csv（仅使用 type='discharge' 放电记录）

运行方式：
    spark-submit src/1202_task03_l2_cycle_features_7.py
"""

import argparse
from pathlib import Path
import sys

# 自动把项目根目录加入 Python 搜索路径，支持直接 `spark-submit src/1202_task03_l2_cycle_features_7.py`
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

FEATURE_COLS = [
    "n_points",
    "v_mean",
    "v_std",
    "i_mean",
    "temp_mean",
    "temp_max",
    "discharge_duration",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="12月2日任务3 · L2 进阶：按放电循环聚合 7 个核心特征"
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

    spark = create_spark_session(cfg, app_name_suffix="1202_task03_l2_cycle_features_7")
    try:
        # 1. 读入 data/*.csv 提取 _fname 并 cache；读 metadata.csv；inner join；filter type='discharge'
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

        # 2. 把四个测量列 cast 成 double
        for col_name in NUMERIC_COLS:
            dis = dis.withColumn(col_name, F.col(col_name).cast("double"))

        # 3. 按五个键分组，一次 agg 出 7 个特征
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

        # 4. 打印 CYCLES 和 FEATURE_COLS，再 select 三列展示 3 行样本
        print(f"CYCLES {cycle.count()}")
        print(f"FEATURE_COLS {len(FEATURE_COLS)}")
        cycle.select(
            F.round(F.col("v_mean"), 4).alias("v_mean"),
            F.round(F.col("v_std"), 4).alias("v_std"),
            F.round(F.col("discharge_duration"), 3).alias("discharge_duration"),
        ).show(3)

        cycle.unpersist()
        d.unpersist()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
