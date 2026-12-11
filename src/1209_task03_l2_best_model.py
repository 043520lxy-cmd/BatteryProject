"""12月9日（day08）任务3 · L2 进阶：从对比表中按 MAE 升序挑出最优模型。

业务问题：
    从自己产出的对比表里按 MAE 升序挑出最准的模型，给大屏和报告一个明确答案。

输入：
    outputs/results/model_comparison.csv

运行方式：
    spark-submit src/1209_task03_l2_best_model.py
"""

import argparse
from pathlib import Path
import sys

# 自动把项目根目录加入 Python 搜索路径，支持直接 `spark-submit src/1209_task03_l2_best_model.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pyspark.sql import functions as F

from src.common.config_loader import load_config, to_local_uri
from src.common.spark_utils import create_spark_session


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="12月9日任务3 · L2 进阶：读取 model_comparison.csv 按 MAE 升序选出最优模型"
    )
    parser.add_argument(
        "--config", default="config/config.yaml", help="配置文件路径"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    comp_csv_path = (
        Path(cfg["resolved_paths"]["outputs_dir"]) / "results" / "model_comparison.csv"
    )
    if not comp_csv_path.exists():
        raise FileNotFoundError(
            f"找不到模型对比表: {comp_csv_path}（请先运行 1209_task03_l1_train_models.py）"
        )

    spark = create_spark_session(cfg, app_name_suffix="1209_task03_l2_best_model")
    try:
        # 1. 用 Spark 读 model_comparison.csv（header=True, inferSchema=True）
        comp_df = spark.read.csv(
            to_local_uri(comp_csv_path),
            header=True,
            inferSchema=True,
        )

        # 2. 按 MAE 升序 orderBy，取第一行
        best = comp_df.orderBy(F.col("MAE").asc()).first()

        # 3. 打印 BEST 模型名 MAE
        print(f"BEST {best['model']} {float(best['MAE']):.4f}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
