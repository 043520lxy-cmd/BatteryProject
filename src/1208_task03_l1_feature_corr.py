"""12月8日（day07）任务3 · L1 基础：建模前摸底特征（8 个特征与 SOH 的 Pearson 相关系数）。

业务问题：
    建模前先给特征做个摸底：用数据本身算每个特征与 SOH 的相关系数，
    排出和电池健康关系最强的特征，作为后续建模选征的参考依据。

输入：
    data/processed/model_dataset.parquet（2538 行 × 12 列）

运行方式：
    spark-submit src/1208_task03_l1_feature_corr.py
"""

import argparse
from pathlib import Path
import sys

# 自动把项目根目录加入 Python 搜索路径，支持直接 `spark-submit src/1208_task03_l1_feature_corr.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pyspark.sql import functions as F

from src.common.config_loader import load_config, to_local_uri
from src.common.spark_utils import create_spark_session


NON_FEATURE_COLS = {"SOH", "battery_id", "EOL", "uid"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="12月8日任务3 · L1 基础：计算 8 个特征与 SOH 的 Pearson 相关系数"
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

    spark = create_spark_session(cfg, app_name_suffix="1208_task03_l1_feature_corr")
    try:
        # 1. 读 model_dataset.parquet 到 d，排除非特征列得到 8 个特征名
        d = spark.read.parquet(to_local_uri(model_path)).cache()
        feature_cols = [c for c in d.columns if c not in NON_FEATURE_COLS]

        # 2. 对每个特征用 F.corr(列名, "SOH") 算它与标签的相关系数（一次 agg 避免多次扫描）
        # 3. round 到 4 位，逐个特征一行打印 CORR 特征名 系数
        row = d.agg(
            *[F.round(F.corr(c, "SOH"), 4).alias(c) for c in feature_cols]
        ).first()

        for c in feature_cols:
            print(f"CORR {c} {row[c]:.4f}")

        d.unpersist()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
