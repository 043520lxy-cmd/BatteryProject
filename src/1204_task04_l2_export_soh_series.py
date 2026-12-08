"""12月4日（day05）任务4 · L2 进阶：时序数据落盘（写出 t5_soh_series.parquet 并读回验收）。

业务问题：
    单块序列只是样本，真正要交给下游的是全量时序表；把清洗后全部 2538 行
    （battery_id、uid、soh 三列）写成 parquet，再从落盘文件读回跑验收断言：
    行数对、电池数对、SOH 无空值、主键无重复；另统计 SOH 略超 1 的行数作为观察项。

输入：
    原始 CSV 文件 metadata.csv

输出：
    data/processed/t5_soh_series.parquet（2538 行 × 3 列）

运行方式：
    spark-submit src/1204_task04_l2_export_soh_series.py
"""

import argparse
from pathlib import Path
import sys

# 自动把项目根目录加入 Python 搜索路径，支持直接 `spark-submit src/1204_task04_l2_export_soh_series.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pyspark.sql import functions as F

from src.common.config_loader import load_config, to_local_uri
from src.common.spark_utils import create_spark_session


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="12月4日任务4 · L2 进阶：落盘 t5_soh_series.parquet 并执行 5 项读回验收"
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

    processed_dir = Path(
        cfg["resolved_paths"].get("processed_dir", PROJECT_ROOT / "data" / "processed")
    )
    processed_dir.mkdir(parents=True, exist_ok=True)
    out_path = processed_dir / "t5_soh_series.parquet"
    out_uri = to_local_uri(out_path)

    spark = create_spark_session(
        cfg, app_name_suffix="1204_task04_l2_export_soh_series"
    )
    try:
        # 1. 读数据、生成 cap 与 soh，按 type='discharge' 且 cap 在 0.5~2.05 过滤得到 dis
        dis = (
            spark.read.csv(to_local_uri(meta_path), header=True, inferSchema=True)
            .withColumn("uid", F.col("uid").cast("int"))
            .withColumn("cap", F.col("Capacity").cast("double"))
            .withColumn("soh", F.col("cap") / F.lit(rated_capacity))
            .filter(F.col("type") == "discharge")
            .filter((F.col("cap") >= cap_min) & (F.col("cap") <= cap_max))
        )

        # 2. select 出 battery_id、uid、soh 三列得到 series
        series = dis.select("battery_id", "uid", "soh")

        # 3. 用 overwrite 模式写成 data/processed/t5_soh_series.parquet，再读回为 back
        series.write.mode("overwrite").parquet(out_uri)
        back = spark.read.parquet(out_uri).cache()

        # 4. 验收行数与电池数
        case_rows = back.count()
        case_batteries = back.select("battery_id").distinct().count()

        # 5. 验收 SOH 空值数与 (battery_id, uid) 重复主键数
        case_null_soh = back.filter(F.col("soh").isNull()).count()
        case_dup_key = (
            back.groupBy("battery_id", "uid")
            .count()
            .filter(F.col("count") > 1)
            .count()
        )

        # 6. 观察项：SOH 大于 1 的行数
        case_over1_soh = back.filter(F.col("soh") > 1.0).count()

        print(f"CASE_ROWS {case_rows}")
        print(f"CASE_BATTERIES {case_batteries}")
        print(f"CASE_NULL_SOH {case_null_soh}")
        print(f"CASE_DUP_KEY {case_dup_key}")
        print(f"CASE_OVER1_SOH {case_over1_soh}")

        back.unpersist()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
