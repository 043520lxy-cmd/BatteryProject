"""12月8日（day07）任务1 · L2 进阶：拼出建模表（导出 18 列明细宽表 cycle_level.csv）。

业务问题：
    建模表为了让模型好用，把容量、阻抗、温度档这些列都裁掉了，可 T9 大屏还要按温度档
    分组、按循环序号画衰减曲线，T10 也要拿明细核对自己的图表。所以要把同一份基表拉平
    成 18 列的明细宽表 cycle_level.csv 留档导出。

输入：
    data/processed/t4_clean_discharge.parquet
    data/processed/t3_cycle_features.parquet

输出：
    data/processed/cycle_level.csv（2538 行 × 18 列，含表头共 2539 行，utf-8-sig 编码）

运行方式：
    spark-submit src/1208_task01_l2_export_cycle_wide.py
"""

import argparse
from pathlib import Path
import sys

# 自动把项目根目录加入 Python 搜索路径，支持直接 `spark-submit src/1208_task01_l2_export_cycle_wide.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pyspark.sql import Window, functions as F

from src.common.config_loader import load_config, to_local_uri
from src.common.spark_utils import create_spark_session


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="12月8日任务1 · L2 进阶：导出 18 列明细宽表 data/processed/cycle_level.csv"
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
    processed_dir.mkdir(parents=True, exist_ok=True)

    t4_path = processed_dir / "t4_clean_discharge.parquet"
    t3_path = processed_dir / "t3_cycle_features.parquet"
    out_csv_path = processed_dir / "cycle_level.csv"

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

    spark = create_spark_session(
        cfg, app_name_suffix="1208_task01_l2_export_cycle_wide"
    )
    try:
        # 1. 重新读入 t4_clean_discharge.parquet 和 t3_cycle_features.parquet，按 battery_id、uid 内连接
        t4 = spark.read.parquet(to_local_uri(t4_path)).withColumn(
            "uid", F.col("uid").cast("int")
        )
        t3_feats = (
            spark.read.parquet(to_local_uri(t3_path))
            .withColumn("uid", F.col("uid").cast("int"))
            .select(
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
        )
        joined = t4.join(t3_feats, on=["battery_id", "uid"], how="inner")

        # 2. 补标签与辅助列：SOH、EOL，以及五档温度文字 temp_group
        temp_col = F.col("ambient_temperature").cast("int")
        temp_group_expr = (
            F.when(temp_col == 4, F.lit("低温 4℃"))
            .when(temp_col == 22, F.lit("室温 22℃"))
            .when(temp_col == 24, F.lit("室温 24℃"))
            .when(temp_col == 43, F.lit("高温 43℃"))
            .when(temp_col == 44, F.lit("高温 44℃"))
            .otherwise(F.concat(F.col("ambient_temperature").cast("string"), F.lit("℃")))
        )

        # 3. 用窗口函数按 battery_id 分组、uid 排序生成循环序号 cycle_index
        w = Window.partitionBy("battery_id").orderBy("uid")

        joined = (
            joined.withColumn("SOH", F.col("cap") / F.lit(rated_capacity))
            .withColumn(
                "EOL",
                F.when(F.col("SOH") <= F.lit(eol_threshold), F.lit(1)).otherwise(
                    F.lit(0)
                ),
            )
            .withColumn("temp_group", temp_group_expr)
            .withColumn("cycle_index", F.row_number().over(w))
        )

        # 4. 选出 18 列：6 标识 + 3 容量与标签 + 7 特征 + 2 阻抗
        wide = (
            joined.select(
                "uid",
                "battery_id",
                "ambient_temperature",
                "temp_group",
                "test_id",
                "cycle_index",
                F.col("cap").alias("Capacity"),
                "SOH",
                "EOL",
                F.col("v_mean").alias("volt_mean"),
                F.col("v_std").alias("volt_std"),
                F.col("i_mean").alias("curr_mean"),
                "temp_mean",
                "temp_max",
                F.col("discharge_duration").alias("time_duration"),
                "n_points",
                "Re",
                "Rct",
            )
            .orderBy("battery_id", "uid")
            .cache()
        )

        wide_rows = wide.count()
        wide_cols = len(wide.columns)

        # 5. toPandas() 后用 to_csv 写成单文件 data/processed/cycle_level.csv（utf-8-sig）
        pdf = wide.toPandas()
        pdf.to_csv(out_csv_path, index=False, encoding="utf-8-sig")
        wide_written = len(pdf)

        print(f"WIDE_ROWS {wide_rows}")
        print(f"WIDE_COLS {wide_cols}")
        print(f"WIDE_WRITTEN {wide_written}")

        wide.unpersist()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
