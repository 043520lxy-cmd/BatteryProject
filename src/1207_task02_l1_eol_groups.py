"""12月7日（day06）任务2 · L1 基础：EOL 组间对比（实验组总数与到寿组数）。

业务问题：
    T9 大屏图④ 做「EOL 组间对比」，先给出两个总数：清洗后一共有多少实验组、
    其中多少组已到寿命终点。

输入：
    metadata.csv（type='discharge' 且容量 0.5~2.05）

运行方式：
    spark-submit src/1207_task02_l1_eol_groups.py
"""

import argparse
from pathlib import Path
import sys

# 自动把项目根目录加入 Python 搜索路径，支持直接 `spark-submit src/1207_task02_l1_eol_groups.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pyspark.sql import functions as F

from src.common.config_loader import load_config, to_local_uri
from src.common.spark_utils import create_spark_session


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="12月7日任务2 · L1 基础：统计实验组总数与到寿组数"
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
    eol_threshold = float(cleaning_cfg.get("eol_soh_threshold", 0.70))

    spark = create_spark_session(cfg, app_name_suffix="1207_task02_l1_eol_groups")
    try:
        # 1. 读 metadata.csv，Capacity 转 double 成 cap，soh = cap / 2.0，过滤 discharge 且 cap∈[0.5, 2.05] 得 dis
        dis = (
            spark.read.csv(to_local_uri(meta_path), header=True, inferSchema=True)
            .withColumn("cap", F.col("Capacity").cast("double"))
            .withColumn("soh", F.col("cap") / F.lit(rated_capacity))
            .filter(F.col("type") == "discharge")
            .filter((F.col("cap") >= cap_min) & (F.col("cap") <= cap_max))
        )

        # 2. 按 battery_id + ambient_temperature 分组，取 min(soh) 成 soh_min，得到实验组表 g
        g = (
            dis.groupBy("battery_id", "ambient_temperature")
            .agg(F.min("soh").alias("soh_min"))
            .cache()
        )

        # 3. 数 g 的行数，打印 TOTAL_GROUPS
        print(f"TOTAL_GROUPS {g.count()}")

        # 4. 从 g 里筛出 soh_min <= 0.7 的组，数行数，打印 EOL_GROUPS
        print(f"EOL_GROUPS {g.filter(F.col('soh_min') <= eol_threshold).count()}")

        g.unpersist()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
