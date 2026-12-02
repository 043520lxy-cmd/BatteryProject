"""12月1日（day02）任务3 · L2 进阶：实验组对比表（按电池+温度双维度分组统计 SOH 范围与 EOL 组数）。

业务问题：
    要回答「不同温度下电池老化一样快吗」，得先把一块电池在一个温度下的所有循环
    压成一组，做成实验组对比表。

输入：
    目录卡 metadata.csv（仅使用 type='discharge' 且数值容量大于 0 的记录）

运行方式：
    spark-submit src/1201_task03_l2_sql_exp_groups.py
"""

import argparse
from pathlib import Path
import sys

# 自动把项目根目录加入 Python 搜索路径，支持直接 `spark-submit src/1201_task03_l2_sql_exp_groups.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pyspark.sql import functions as F

from src.common.config_loader import load_config, to_local_uri
from src.common.spark_utils import create_spark_session


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="12月1日任务3 · L2 进阶：按 battery_id 与温度构建实验组对比表"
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
    rated_capacity = float(cleaning_cfg.get("rated_capacity_ah", 2.0))
    eol_threshold = float(cleaning_cfg.get("eol_soh_threshold", 0.70))

    spark = create_spark_session(cfg, app_name_suffix="1201_task03_l2_sql_exp_groups")
    try:
        # 1. 读入 metadata.csv，cast Capacity 成数值列 cap，再算 soh = cap / 2.0
        meta = spark.read.csv(
            to_local_uri(meta_path),
            header=True,
            inferSchema=True,
        )
        m2 = meta.withColumn("cap", F.col("Capacity").cast("double")).withColumn(
            "soh", F.col("cap") / F.lit(rated_capacity)
        )

        # 2. 注册临时视图 m2，用 spark.sql 筛 type='discharge' 且 cap > 0
        # 3. 按 battery_id 和 ambient_temperature 两列一起分组统计循环数与 SOH 范围
        # 4. 按 temp、battery_id 排序（使用 DECIMAL(10,4) 固定保留 4 位小数显示）
        m2.createOrReplaceTempView("m2")

        exp_groups = spark.sql(
            """
            SELECT
                battery_id,
                ambient_temperature AS temp,
                COUNT(*) AS cycles,
                CAST(ROUND(MIN(soh), 4) AS DECIMAL(10, 4)) AS soh_min,
                CAST(ROUND(MAX(soh), 4) AS DECIMAL(10, 4)) AS soh_max
            FROM m2
            WHERE type = 'discharge' AND cap > 0
            GROUP BY battery_id, ambient_temperature
            ORDER BY temp, battery_id
            """
        )

        total_groups = exp_groups.count()
        eol_groups = exp_groups.filter(F.col("soh_min") <= eol_threshold).count()

        print(f"实验组行数: {total_groups}")
        print(f"到EOL的组数: {eol_groups}")
        exp_groups.show(6)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
