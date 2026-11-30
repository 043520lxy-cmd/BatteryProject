"""
任务2 · L1 基础：用 Spark 数清数据家底。

"""

import argparse
from pathlib import Path

from src.common.config_loader import load_config, to_local_uri
from src.common.spark_utils import create_spark_session


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="任务2 · L1 基础：用 Spark 数清数据家底")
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

    spark = create_spark_session(cfg, app_name_suffix="task02_l1_data_overview")
    try:
        # 1. 读入 metadata.csv（带表头、自动推断类型）成 meta
        meta = spark.read.csv(
            to_local_uri(meta_path),
            header=True,
            inferSchema=True,
        )

        # 2. 用 count() 数总行数，配「总行数:」标记打印
        total_rows = meta.count()
        print(f"总行数: {total_rows}")

        # 3. 按 type 分组 count() 得到三类分布表，按 type 排序后 show() 出来
        type_dist = meta.groupBy("type").count().orderBy("type")
        type_dist.show()

        # 4. 对 ambient_temperature 去重计数，配「温度组:」标记打印
        temp_groups = meta.select("ambient_temperature").distinct().count()
        print(f"温度组: {temp_groups}")

        # 5. 对 battery_id 去重计数，配「电池数:」标记打印
        battery_count = meta.select("battery_id").distinct().count()
        print(f"电池数: {battery_count}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
