"""12月8日（day07）任务2 · L2 进阶：核对特征值（8 个特征空值总数与温度档数校验）。

业务问题：
    特征表体检第二步：核对 8 个特征有没有空值、温度有几个档位，确认表干净且五档对齐大屏。

输入：
    data/processed/model_dataset.parquet

运行方式：
    spark-submit src/1208_task02_l2_check_nulls_temps.py
"""

import argparse
from pathlib import Path
import sys

# 自动把项目根目录加入 Python 搜索路径，支持直接 `spark-submit src/1208_task02_l2_check_nulls_temps.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pyspark.sql import functions as F

from src.common.config_loader import load_config, to_local_uri
from src.common.spark_utils import create_spark_session


NON_FEATURE_COLS = {"SOH", "battery_id", "EOL", "uid"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="12月8日任务2 · L2 进阶：核对 8 个特征空值总数与温度档数"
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

    spark = create_spark_session(
        cfg, app_name_suffix="1208_task02_l2_check_nulls_temps"
    )
    try:
        # 1. 读 model_dataset.parquet 到 d，排除非特征列得到 8 个特征名
        d = spark.read.parquet(to_local_uri(model_path)).cache()
        feature_cols = [c for c in d.columns if c not in NON_FEATURE_COLS]

        # 2. 对每个特征用 filter(isNull()) 计数并求和，打印 NULL_FEATURES
        null_features = sum(d.filter(F.col(c).isNull()).count() for c in feature_cols)
        print(f"NULL_FEATURES {null_features}")

        # 3. 对 ambient_temperature 取 distinct().count()，打印 TEMP_LEVELS
        temp_levels = d.select("ambient_temperature").distinct().count()
        print(f"TEMP_LEVELS {temp_levels}")

        d.unpersist()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
