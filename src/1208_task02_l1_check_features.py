"""12月8日（day07）任务2 · L1 基础：核对特征值（标签体检与关键列均值）。

业务问题：
    特征表拼好之后先别急着算均值——先确认标签本身对不对：SOH 是模型要预测的目标，
    落在什么区间、到寿标记有多少条、真实样本行长什么样；确认无误再看几个关键列的
    均值，直观看出各特征的量纲差异。

输入：
    data/processed/model_dataset.parquet

运行方式：
    spark-submit src/1208_task02_l1_check_features.py
"""

import argparse
from pathlib import Path
import sys

# 自动把项目根目录加入 Python 搜索路径，支持直接 `spark-submit src/1208_task02_l1_check_features.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pyspark.sql import functions as F

from src.common.config_loader import load_config, to_local_uri
from src.common.spark_utils import create_spark_session


AVG_CHECK_COLS = ["ambient_temperature", "temp_mean", "volt_mean", "SOH"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="12月8日任务2 · L1 基础：核对 model_dataset.parquet 的标签与关键列均值"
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
    model_path = processed_dir / "model_dataset.parquet"
    if not model_path.exists():
        raise FileNotFoundError(
            f"找不到建模表: {model_path}（请先运行 1208_task01_l1_build_model_dataset.py）"
        )

    spark = create_spark_session(cfg, app_name_suffix="1208_task02_l1_check_features")
    try:
        # 1. 读 model_dataset.parquet 到 d
        d = spark.read.parquet(to_local_uri(model_path)).cache()

        # 2. 打印 LABEL SOH 指明标签列
        print("LABEL SOH")

        # 3. 用 agg 取 SOH 的最小最大值，round 到 4 位，打印 LABEL_MIN、LABEL_MAX
        # 4. 用 sum 统计 EOL 为 1 的行数，打印 EOL_N
        summary = d.agg(
            F.round(F.min("SOH"), 4).alias("label_min"),
            F.round(F.max("SOH"), 4).alias("label_max"),
            F.sum("EOL").alias("eol_n"),
        ).first()
        print(f"LABEL_MIN {summary['label_min']:.4f}")
        print(f"LABEL_MAX {summary['label_max']:.4f}")
        print(f"EOL_N {int(summary['eol_n'])}")

        # 5. select 出 battery_id、uid、SOH（4位小数）、EOL 四列，按 battery_id、uid 排序，show 前 5 行
        (
            d.select(
                "battery_id",
                "uid",
                F.round("SOH", 4).alias("SOH"),
                "EOL",
            )
            .orderBy("battery_id", "uid")
            .show(5)
        )

        # 6. 对 4 个关键列逐个循环求均值（round 到 4 位）并打印
        for col_name in AVG_CHECK_COLS:
            avg_val = d.agg(F.round(F.avg(col_name), 4).alias("v")).first()["v"]
            print(f"AVG {col_name} {avg_val:.4f}")

        d.unpersist()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
