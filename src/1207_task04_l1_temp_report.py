"""12月7日（day06）任务4 · L1 基础：温度报告（按温度汇总样本量、平均 SOH、最低 SOH）。

业务问题：
    温度分析报告的主表：按温度汇总样本量、平均 SOH、最低 SOH，
    为「温度影响老化」的讨论提供数据支撑。

输入：
    metadata.csv（type='discharge' 且容量 0.5~2.05）

运行方式：
    spark-submit src/1207_task04_l1_temp_report.py
"""

import argparse
from pathlib import Path
import sys

# 自动把项目根目录加入 Python 搜索路径，支持直接 `spark-submit src/1207_task04_l1_temp_report.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pyspark.sql import functions as F

from src.common.config_loader import load_config, to_local_uri
from src.common.spark_utils import create_spark_session


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="12月7日任务4 · L1 基础：按温度汇总放电样本量、平均 SOH 与最低 SOH"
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

    spark = create_spark_session(cfg, app_name_suffix="1207_task04_l1_temp_report")
    try:
        # 1. 读 metadata.csv，Capacity 转 double 成 cap，soh = cap / 2.0，过滤 discharge 且 cap∈[0.5, 2.05]
        dis = (
            spark.read.csv(to_local_uri(meta_path), header=True, inferSchema=True)
            .withColumn("cap", F.col("Capacity").cast("double"))
            .withColumn("soh", F.col("cap") / F.lit(rated_capacity))
            .filter(F.col("type") == "discharge")
            .filter((F.col("cap") >= cap_min) & (F.col("cap") <= cap_max))
        )

        # 2. 按 ambient_temperature 分组汇总 cycles、avg_soh、min_soh
        # 3. 按温度升序 show
        report = (
            dis.groupBy("ambient_temperature")
            .agg(
                F.count("*").alias("cycles"),
                F.round(F.avg("soh"), 4).alias("avg_soh"),
                F.round(F.min("soh"), 4).alias("min_soh"),
            )
            .orderBy("ambient_temperature")
        )
        report.show()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
