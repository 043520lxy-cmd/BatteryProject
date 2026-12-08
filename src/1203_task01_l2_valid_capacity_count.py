"""12月3日（day04）任务1 · L2 进阶：异常容量统计（放电总条数与 [0.5, 2.05] 有效条数）。

业务问题：
    先确定放电数据的规模：按项目统一的容量区间数出放电总条数和有效条数，
    作为后面清洗口径和报表的基准数字。

输入：
    目录卡文件 metadata.csv

运行方式：
    spark-submit src/1203_task01_l2_valid_capacity_count.py
"""

import argparse
from pathlib import Path
import sys

# 自动把项目根目录加入 Python 搜索路径，支持直接 `spark-submit src/1203_task01_l2_valid_capacity_count.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pyspark.sql import functions as F

from src.common.config_loader import load_config, to_local_uri
from src.common.spark_utils import create_spark_session


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="12月3日任务1 · L2 进阶：统计放电总条数与 [0.5, 2.05] 有效条数"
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

    spark = create_spark_session(
        cfg, app_name_suffix="1203_task01_l2_valid_capacity_count"
    )
    try:
        # 1. 读 metadata.csv，Capacity 去 [] 后转 double 生成数值列 cap
        meta = spark.read.csv(
            to_local_uri(meta_path),
            header=True,
            inferSchema=True,
        ).withColumn(
            "cap",
            F.regexp_replace(F.col("Capacity").cast("string"), r"[\[\]]", "").cast(
                "double"
            ),
        )

        # 2. 只保留 type 为 discharge 的放电记录
        dis = meta.filter(F.col("type") == "discharge").cache()

        # 3. 用 cap >= 0.5 且 cap <= 2.05 的组合条件过滤出有效集
        valid_dis = dis.filter((F.col("cap") >= cap_min) & (F.col("cap") <= cap_max))

        # 4. 统计放电集行数打印 TOTAL，统计有效集行数打印 VALID
        print(f"TOTAL {dis.count()}")
        print(f"VALID {valid_dis.count()}")

        dis.unpersist()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
