"""12月9日（day08）任务1 · L1 基础：核对建模表（行列数与 8 个特征清单）。

业务问题：
    训练前先核对建模表的行列数和 8 个特征清单，确认和昨天造的一致。

输入：
    data/processed/model_dataset.parquet

运行方式：
    spark-submit src/1209_task01_l1_verify_dataset.py
"""

import argparse
from pathlib import Path
import sys

# 自动把项目根目录加入 Python 搜索路径，支持直接 `spark-submit src/1209_task01_l1_verify_dataset.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.config_loader import load_config, to_local_uri
from src.common.spark_utils import create_spark_session


NON_FEATURE_COLS = {"SOH", "battery_id", "EOL", "uid"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="12月9日任务1 · L1 基础：核对 model_dataset.parquet 的行列数与特征清单"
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

    spark = create_spark_session(cfg, app_name_suffix="1209_task01_l1_verify_dataset")
    try:
        # 1. 读 model_dataset.parquet 成 DataFrame
        df = spark.read.parquet(to_local_uri(model_path))

        # 2. 数行数打印 ROWS，数列数打印 COLS
        print(f"ROWS {df.count()}")
        print(f"COLS {len(df.columns)}")

        # 3. 从 columns 里排除 SOH、battery_id、EOL、uid 四列得到特征列表
        feats = [c for c in df.columns if c not in NON_FEATURE_COLS]

        # 4. 打印个数 N_FEATS 和逗号拼接的 FEATS
        print(f"N_FEATS {len(feats)}")
        print(f"FEATS {','.join(feats)}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
