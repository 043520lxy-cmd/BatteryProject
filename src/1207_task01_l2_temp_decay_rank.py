"""12月7日（day06）任务1 · L2 进阶：温度组老化速度（统计各温度实验组数并按平均衰减降序排名）。

业务问题：
    同为 T9 大屏图②：在平均衰减基础上排出顺序，找出老化最快的温度组，
    给报告一句明确的排序结论。

输入：
    metadata.csv（type='discharge' 且容量 0.5~2.05）

运行方式：
    spark-submit src/1207_task01_l2_temp_decay_rank.py
"""

import argparse
from pathlib import Path
import sys

# 自动把项目根目录加入 Python 搜索路径，支持直接 `spark-submit src/1207_task01_l2_temp_decay_rank.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pyspark.sql import functions as F

from src.common.config_loader import load_config, to_local_uri
from src.common.spark_utils import create_spark_session


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="12月7日任务1 · L2 进阶：统计各温度实验组数并按平均衰减降序排名"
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

    spark = create_spark_session(cfg, app_name_suffix="1207_task01_l2_temp_decay_rank")
    try:
        # 1. 读 metadata.csv，Capacity 转 double 成 cap，soh = cap / 2.0，过滤 discharge 且 cap∈[0.5, 2.05]
        dis = (
            spark.read.csv(to_local_uri(meta_path), header=True, inferSchema=True)
            .withColumn("cap", F.col("Capacity").cast("double"))
            .withColumn("soh", F.col("cap") / F.lit(rated_capacity))
            .filter(F.col("type") == "discharge")
            .filter((F.col("cap") >= cap_min) & (F.col("cap") <= cap_max))
        )

        # 2. 按 battery_id + ambient_temperature 分组，取 soh_min、soh_max，造 decay = soh_max - soh_min
        groups_df = (
            dis.groupBy("battery_id", "ambient_temperature")
            .agg(
                F.min("soh").alias("soh_min"),
                F.max("soh").alias("soh_max"),
            )
            .withColumn("decay", F.col("soh_max") - F.col("soh_min"))
        )

        # 3. 再按 ambient_temperature 分组，count(*) 成 groups，round(avg(decay), 4) 成 avg_decay
        # 4. 按 avg_decay 降序 show
        rank_df = (
            groups_df.groupBy("ambient_temperature")
            .agg(
                F.count("*").alias("groups"),
                F.round(F.avg("decay"), 4).alias("avg_decay"),
            )
            .orderBy(F.col("avg_decay").desc())
        )
        rank_df.show()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
