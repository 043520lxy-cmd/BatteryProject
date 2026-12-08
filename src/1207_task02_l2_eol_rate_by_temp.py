"""12月7日（day06）任务2 · L2 进阶：EOL 组间对比（各温度档到寿占比）。

业务问题：
    T9 大屏图④ 要把到寿情况拆到各温度档，回答「到寿比例随温度怎么变」，
    用组占比而不是单块电池来说话。

输入：
    metadata.csv（type='discharge' 且容量 0.5~2.05）

运行方式：
    spark-submit src/1207_task02_l2_eol_rate_by_temp.py
"""

import argparse
from pathlib import Path
import sys

# 自动把项目根目录加入 Python 搜索路径，支持直接 `spark-submit src/1207_task02_l2_eol_rate_by_temp.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pyspark.sql import functions as F

from src.common.config_loader import load_config, to_local_uri
from src.common.spark_utils import create_spark_session


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="12月7日任务2 · L2 进阶：按温度统计实验组到寿占比"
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

    spark = create_spark_session(cfg, app_name_suffix="1207_task02_l2_eol_rate_by_temp")
    try:
        # 1. 读 metadata.csv，Capacity 转 double 成 cap，soh = cap / 2.0，过滤 discharge 且 cap∈[0.5, 2.05]
        dis = (
            spark.read.csv(to_local_uri(meta_path), header=True, inferSchema=True)
            .withColumn("cap", F.col("Capacity").cast("double"))
            .withColumn("soh", F.col("cap") / F.lit(rated_capacity))
            .filter(F.col("type") == "discharge")
            .filter((F.col("cap") >= cap_min) & (F.col("cap") <= cap_max))
        )

        # 2. 按 battery_id + ambient_temperature 分组取 min(soh)=soh_min，用 when 造 reached_eol 0/1 标记
        g = (
            dis.groupBy("battery_id", "ambient_temperature")
            .agg(F.min("soh").alias("soh_min"))
            .withColumn(
                "reached_eol",
                F.when(F.col("soh_min") <= F.lit(eol_threshold), 1).otherwise(0),
            )
        )

        # 3. 按 ambient_temperature 分组：count(*) 成 groups，avg(reached_eol) 成 eol_rate（0/1 求平均即比例）
        # 4. 造列 eol_pct = round(eol_rate * 100, 2)，按温度升序 show
        result = (
            g.groupBy("ambient_temperature")
            .agg(
                F.count("*").alias("groups"),
                F.round(F.avg("reached_eol"), 4).alias("eol_rate"),
            )
            .withColumn("eol_pct", F.round(F.col("eol_rate") * 100, 2))
            .orderBy("ambient_temperature")
        )
        result.show()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
