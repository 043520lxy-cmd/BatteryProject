"""12月9日（day08）任务1 · L2 进阶：核对建模表（标签 SOH 范围与 EOL 到寿条数）。

业务问题：
    核对标签 SOH 的取值范围和到寿数量，确认回归目标合理。

输入：
    data/processed/model_dataset.parquet

运行方式：
    spark-submit src/1209_task01_l2_verify_labels.py
"""

import argparse
from pathlib import Path
import sys

# 自动把项目根目录加入 Python 搜索路径，支持直接 `spark-submit src/1209_task01_l2_verify_labels.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pyspark.sql import functions as F

from src.common.config_loader import load_config, to_local_uri
from src.common.spark_utils import create_spark_session


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="12月9日任务1 · L2 进阶：核对 model_dataset.parquet 的 SOH 极值与 EOL 总数"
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

    spark = create_spark_session(cfg, app_name_suffix="1209_task01_l2_verify_labels")
    try:
        # 1. 读表，用 agg 取 SOH 最小最大（round 4 位）与 sum(EOL)
        df = spark.read.parquet(to_local_uri(model_path))
        row = df.agg(
            F.round(F.min("SOH"), 4).alias("soh_min"),
            F.round(F.max("SOH"), 4).alias("soh_max"),
            F.sum("EOL").alias("eol_n"),
        ).first()

        # 2. 打印 SOH_MIN、SOH_MAX 与 EOL_N
        print(f"SOH_MIN {row['soh_min']:.4f}")
        print(f"SOH_MAX {row['soh_max']:.4f}")
        print(f"EOL_N {int(row['eol_n'])}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
