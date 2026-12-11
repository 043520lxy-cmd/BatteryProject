"""12月9日（day08）任务2 · L1 基础：拼向量与划分训练/测试集。

业务问题：
    把 8 个特征拼成模型能读的向量，按固定种子划分训练/测试集，为所有模型准备统一输入。

输入：
    data/processed/model_dataset.parquet

运行方式：
    spark-submit src/1209_task02_l1_vector_split.py
"""

import argparse
from pathlib import Path
import sys

# 自动把项目根目录加入 Python 搜索路径，支持直接 `spark-submit src/1209_task02_l1_vector_split.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pyspark.ml.feature import VectorAssembler
from pyspark.sql import functions as F

from src.common.config_loader import load_config, to_local_uri
from src.common.spark_utils import create_spark_session


NON_FEATURE_COLS = {"SOH", "battery_id", "EOL", "uid"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="12月9日任务2 · L1 基础：使用 VectorAssembler 拼特征向量并 8:2 划分数据集"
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

    seed = int(cfg.get("modeling", {}).get("random_seed", 42))

    spark = create_spark_session(cfg, app_name_suffix="1209_task02_l1_vector_split")
    try:
        # 1. 读表，取 8 个特征名
        df = spark.read.parquet(to_local_uri(model_path))
        feats = [c for c in df.columns if c not in NON_FEATURE_COLS]

        # 2. 用 VectorAssembler 拼接为 features 向量列
        assembler = VectorAssembler(inputCols=feats, outputCol="features")
        assembled = assembler.transform(df)

        vector_cols = len(assembled.columns)
        feature_vector_len = len(assembled.select("features").first()["features"])
        print(f"VECTOR_COLS {vector_cols}")
        print(f"FEATURE_VECTOR_LEN {feature_vector_len}")

        # 3. 只保留 features 和改名为 label 的 SOH 两列并预览前 3 行
        data = assembled.select("features", F.col("SOH").alias("label")).cache()
        data.show(3, truncate=False)

        # 4. 按 8:2、seed=42 划分训练集与测试集，打印行数
        train, test = data.randomSplit([0.8, 0.2], seed=seed)
        print(f"TRAIN {train.count()}")
        print(f"TEST {test.count()}")

        data.unpersist()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
