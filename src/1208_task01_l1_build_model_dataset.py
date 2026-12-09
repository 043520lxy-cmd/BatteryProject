"""12月8日（day07）任务1 · L1 基础：拼出建模表（生成 data/processed/model_dataset.parquet）。

业务问题：
    把 T3 的循环特征和 T4 的清洗容量拼到一起，裁列得到模型可直接读的建模表
    model_dataset.parquet；保留明细的宽表 cycle_level.csv 放到 L2 单独导出。

输入：
    data/processed/t4_clean_discharge.parquet
    data/processed/t3_cycle_features.parquet

输出：
    data/processed/model_dataset.parquet（2538 行 × 12 列）

运行方式：
    spark-submit src/1208_task01_l1_build_model_dataset.py
"""

import argparse
from functools import reduce
from pathlib import Path
import sys

# 自动把项目根目录加入 Python 搜索路径，支持直接 `spark-submit src/1208_task01_l1_build_model_dataset.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pyspark.sql import Window, functions as F

from src.common.config_loader import load_config, to_local_uri
from src.common.spark_utils import create_spark_session


FEATURE_COLS = [
    "ambient_temperature",
    "volt_mean",
    "volt_std",
    "curr_mean",
    "temp_mean",
    "temp_max",
    "time_duration",
    "n_points",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="12月8日任务1 · L1 基础：拼接 T3 特征与 T4 清洗表生成 model_dataset.parquet"
    )
    parser.add_argument(
        "--config", default="config/config.yaml", help="配置文件路径"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    processed_dir = Path(
        cfg["resolved_paths"].get("processed_dir", PROJECT_ROOT / "data" / "processed")
    )
    t4_path = processed_dir / "t4_clean_discharge.parquet"
    t3_path = processed_dir / "t3_cycle_features.parquet"
    out_path = processed_dir / "model_dataset.parquet"

    if not t4_path.exists():
        raise FileNotFoundError(
            f"找不到 T4 清洗表: {t4_path}（请先运行 1203_task03_l1_save_clean_parquet.py）"
        )
    if not t3_path.exists():
        raise FileNotFoundError(
            f"找不到 T3 特征表: {t3_path}（请先运行 1202_task04_l2_export_parquet.py）"
        )

    cleaning_cfg = cfg.get("cleaning", {})
    rated_capacity = float(cleaning_cfg.get("rated_capacity_ah", 2.0))
    eol_threshold = float(cleaning_cfg.get("eol_soh_threshold", 0.70))

    out_uri = to_local_uri(out_path)

    spark = create_spark_session(
        cfg, app_name_suffix="1208_task01_l1_build_model_dataset"
    )
    try:
        # 1. 分别读入 t4_clean_discharge.parquet 和 t3_cycle_features.parquet
        t4 = spark.read.parquet(to_local_uri(t4_path)).withColumn(
            "uid", F.col("uid").cast("int")
        )
        t3 = spark.read.parquet(to_local_uri(t3_path)).withColumn(
            "uid", F.col("uid").cast("int")
        )

        # 2. T3 特征表只保留 battery_id、uid 和 7 个特征列
        t3_feats = t3.select(
            "battery_id",
            "uid",
            "n_points",
            "v_mean",
            "v_std",
            "i_mean",
            "temp_mean",
            "temp_max",
            "discharge_duration",
        )

        # 3. 按 battery_id、uid 内连接（inner join）得到 joined（2538 行）
        joined = t4.join(t3_feats, on=["battery_id", "uid"], how="inner")

        # 4. 造标签与辅助列：SOH、EOL，以及窗口函数生成的循环序号 cycle_index
        w = Window.partitionBy("battery_id").orderBy("uid")
        joined = (
            joined.withColumn("SOH", F.col("cap") / F.lit(rated_capacity))
            .withColumn(
                "EOL",
                F.when(F.col("SOH") <= F.lit(eol_threshold), F.lit(1)).otherwise(
                    F.lit(0)
                ),
            )
            .withColumn("cycle_index", F.row_number().over(w))
        )

        # 5. 裁建模表：去泄漏/冗余列并重命名特征，保留最终 12 列
        model_df = joined.select(
            "battery_id",
            "ambient_temperature",
            "uid",
            "SOH",
            "EOL",
            F.col("v_mean").alias("volt_mean"),
            F.col("v_std").alias("volt_std"),
            F.col("i_mean").alias("curr_mean"),
            "temp_mean",
            "temp_max",
            F.col("discharge_duration").alias("time_duration"),
            "n_points",
        ).cache()

        build_rows = model_df.count()
        build_cols = len(model_df.columns)
        print(f"BUILD_ROWS {build_rows}")
        print(f"BUILD_COLS {build_cols}")

        model_df.select(
            "battery_id",
            "uid",
            F.round("SOH", 4).alias("SOH"),
            "EOL",
            F.round("volt_mean", 4).alias("volt_mean"),
            F.round("volt_std", 4).alias("volt_std"),
        ).show(3)

        # 写入 model_dataset.parquet 并读回核验
        model_df.write.mode("overwrite").parquet(out_uri)
        back = spark.read.parquet(out_uri).cache()

        readback_rows = back.count()
        readback_cols = len(back.columns)
        stats = back.agg(
            F.round(F.min("SOH"), 4).alias("soh_min"),
            F.round(F.max("SOH"), 4).alias("soh_max"),
        ).first()
        eol_n = back.filter(F.col("EOL") == 1).count()

        # 统计任意列存在空值的行数
        any_null_cond = reduce(
            lambda a, b: a | b, [F.col(c).isNull() for c in back.columns]
        )
        null_rows = back.filter(any_null_cond).count()

        print(f"WRITTEN {build_rows}")
        print(f"READBACK {readback_rows}")
        print(f"READBACK_COLS {readback_cols}")
        print(f"N_FEATS {len(FEATURE_COLS)}")
        print(f"SOH_MIN {stats['soh_min']:.4f}")
        print(f"SOH_MAX {stats['soh_max']:.4f}")
        print(f"EOL_N {eol_n}")
        print(f"NULLS {null_rows}")

        back.unpersist()
        model_df.unpersist()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
