"""12月9日（day08）任务2 · L2 进阶：训练线性回归并在测试集评估 MAE / RMSE / R²。

业务问题：
    用训练集训练线性回归，在测试集上评估 MAE/RMSE/R²，确认这套流程跑得通。

输入：
    data/processed/model_dataset.parquet

运行方式：
    spark-submit src/1209_task02_l2_linear_regression.py
"""

import argparse
from pathlib import Path
import sys

# 自动把项目根目录加入 Python 搜索路径，支持直接 `spark-submit src/1209_task02_l2_linear_regression.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import LinearRegression
from pyspark.sql import functions as F

from src.common.config_loader import load_config, to_local_uri
from src.common.spark_utils import create_spark_session


NON_FEATURE_COLS = {"SOH", "battery_id", "EOL", "uid"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="12月9日任务2 · L2 进阶：训练线性回归模型并评估 MAE/RMSE/R²"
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

    spark = create_spark_session(
        cfg, app_name_suffix="1209_task02_l2_linear_regression"
    )
    try:
        # 1. 读表拼向量、按 seed=42 划分（同 L1）
        df = spark.read.parquet(to_local_uri(model_path))
        feats = [c for c in df.columns if c not in NON_FEATURE_COLS]

        assembler = VectorAssembler(inputCols=feats, outputCol="features")
        data = (
            assembler.transform(df)
            .select("features", F.col("SOH").alias("label"))
            .cache()
        )
        train, test = data.randomSplit([0.8, 0.2], seed=seed)

        # 2. 训练线性回归模型（maxIter=100）
        lr = LinearRegression(
            featuresCol="features", labelCol="label", maxIter=100
        )
        model = lr.fit(train)

        # 3. 对测试集 transform 得到预测列 prediction
        preds = model.transform(test).cache()

        # 4. 用 RegressionEvaluator 依次算 mae、rmse、r2，round 4 位打印
        metrics = {}
        for metric_name in ["mae", "rmse", "r2"]:
            evaluator = RegressionEvaluator(
                labelCol="label",
                predictionCol="prediction",
                metricName=metric_name,
            )
            metrics[metric_name] = evaluator.evaluate(preds)

        print(
            f"MODEL 线性回归 {metrics['mae']:.4f} "
            f"{metrics['rmse']:.4f} {metrics['r2']:.4f}"
        )

        preds.unpersist()
        data.unpersist()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
