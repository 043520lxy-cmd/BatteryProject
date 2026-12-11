"""12月8日（day07）任务3 · L2 进阶：建模前摸底特征（最强相关特征与最小波动特征）。

业务问题：
    相关性强只是摸底的一个角度；再补一个波动视角——找出波动最小的“准常量”特征，
    看它是不是几乎不随样本变化。两个角度一起给后续建模提供参考，本轮不据此删特征。

输入：
    data/processed/model_dataset.parquet

运行方式：
    spark-submit src/1208_task03_l2_feature_profile.py
"""

import argparse
from pathlib import Path
import sys

# 自动把项目根目录加入 Python 搜索路径，支持直接 `spark-submit src/1208_task03_l2_feature_profile.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pyspark.sql import functions as F

from src.common.config_loader import load_config, to_local_uri
from src.common.spark_utils import create_spark_session


NON_FEATURE_COLS = {"SOH", "battery_id", "EOL", "uid"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="12月8日任务3 · L2 进阶：找出最强相关特征与最小标准差特征"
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

    spark = create_spark_session(cfg, app_name_suffix="1208_task03_l2_feature_profile")
    try:
        # 1. 读表、取 8 个特征名（同 L1）
        d = spark.read.parquet(to_local_uri(model_path)).cache()
        feature_cols = [c for c in d.columns if c not in NON_FEATURE_COLS]

        # 一次 agg 同时算出所有特征与 SOH 的相关系数及各自标准差
        agg_exprs = [F.corr(c, "SOH").alias(f"corr_{c}") for c in feature_cols] + [
            F.stddev(c).alias(f"std_{c}") for c in feature_cols
        ]
        stats = d.agg(*agg_exprs).first()

        # 2. 按与 SOH 相关系数绝对值降序排序取最大，打印 TOP_CORR
        abs_corrs = sorted(
            [(c, abs(stats[f"corr_{c}"])) for c in feature_cols],
            key=lambda x: x[1],
            reverse=True,
        )
        top_feat, top_corr = abs_corrs[0]
        print(f"TOP_CORR {top_feat} {top_corr:.4f}")

        # 3. 按标准差升序排序取最小，打印 MIN_STD
        stds = sorted(
            [(c, stats[f"std_{c}"]) for c in feature_cols],
            key=lambda x: x[1],
        )
        min_std_feat, min_std_val = stds[0]
        print(f"MIN_STD {min_std_feat} {min_std_val:.4f}")

        # 4. 打印 N_FEATS
        print(f"N_FEATS {len(feature_cols)}")

        d.unpersist()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
