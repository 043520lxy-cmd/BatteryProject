"""12月7日（day06）任务1 · L1 基础：温度组老化速度（按电池+温度算衰减量再按温度求平均）。

业务问题：
    温度是本项目最重要的工况变量；按电池+温度联合分组算每组衰减量再按温度求平均，
    得到 T9 图②「温度组老化对比」柱状图的数据底稿。

输入：
    metadata.csv（目录卡，只用 type='discharge' 且容量 0.5~2.05 的放电记录）

运行方式：
    spark-submit src/1207_task01_l1_temp_decay.py
"""

import argparse
from pathlib import Path
import sys

# 自动把项目根目录加入 Python 搜索路径，支持直接 `spark-submit src/1207_task01_l1_temp_decay.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pyspark.sql import functions as F

from src.common.config_loader import load_config, to_local_uri
from src.common.spark_utils import create_spark_session


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="12月7日任务1 · L1 基础：按温度组计算平均 SOH 衰减量"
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

    spark = create_spark_session(cfg, app_name_suffix="1207_task01_l1_temp_decay")
    try:
        # 1. 读 metadata.csv，Capacity 转 double 成 cap，再算 soh = cap / 2.0
        # 2. 过滤 type='discharge' 且 cap 在 0.5~2.05 之间，得到清洗后的 dis（2538 行）
        dis = (
            spark.read.csv(to_local_uri(meta_path), header=True, inferSchema=True)
            .withColumn("cap", F.col("Capacity").cast("double"))
            .withColumn("soh", F.col("cap") / F.lit(rated_capacity))
            .filter(F.col("type") == "discharge")
            .filter((F.col("cap") >= cap_min) & (F.col("cap") <= cap_max))
        )

        # 3. 按 battery_id、ambient_temperature 联合分组，取 soh_min 和 soh_max
        # 4. 造列 decay = soh_max - soh_min；打印 GROUPS 与分组行数
        groups_df = (
            dis.groupBy("battery_id", "ambient_temperature")
            .agg(
                F.min("soh").alias("soh_min"),
                F.max("soh").alias("soh_max"),
            )
            .withColumn("decay", F.col("soh_max") - F.col("soh_min"))
            .cache()
        )
        print(f"GROUPS {groups_df.count()}")

        # 5. 再按 ambient_temperature 分组求 avg(decay) 并 round 到 4 位成 avg_decay，按温度升序 show
        temp_df = (
            groups_df.groupBy("ambient_temperature")
            .agg(F.round(F.avg("decay"), 4).alias("avg_decay"))
            .orderBy("ambient_temperature")
        )
        temp_df.show()

        groups_df.unpersist()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
