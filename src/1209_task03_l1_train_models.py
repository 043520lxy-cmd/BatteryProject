"""12月9日（day08）任务3 · L1 基础：训练线性回归 / 决策树 / 随机森林三模型并对比落盘。

业务问题：
    训练三个模型、比出谁最准，把对比表、摘要与随机森林逐点预测落盘供大屏和报告使用。

输入：
    data/processed/model_dataset.parquet

输出：
    outputs/results/t8_test_predictions.csv
    outputs/results/model_comparison.csv
    outputs/results/model_summary.json

运行方式：
    spark-submit src/1209_task03_l1_train_models.py
"""

import argparse
import csv
import json
from pathlib import Path
import sys

# 自动把项目根目录加入 Python 搜索路径，支持直接 `spark-submit src/1209_task03_l1_train_models.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import (
    DecisionTreeRegressor,
    LinearRegression,
    RandomForestRegressor,
)
from pyspark.sql import functions as F

from src.common.config_loader import load_config, to_local_uri
from src.common.spark_utils import create_spark_session


NON_FEATURE_COLS = {"SOH", "battery_id", "EOL", "uid"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="12月9日任务3 · L1 基础：训练三模型并输出对比表、摘要与随机森林逐点预测"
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

    results_dir = Path(cfg["resolved_paths"]["outputs_dir"]) / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    pred_csv_path = results_dir / "t8_test_predictions.csv"
    comp_csv_path = results_dir / "model_comparison.csv"
    summary_json_path = results_dir / "model_summary.json"

    seed = int(cfg.get("modeling", {}).get("random_seed", 42))

    spark = create_spark_session(cfg, app_name_suffix="1209_task03_l1_train_models")
    try:
        # 1. 读建模表、拼向量，按 seed=42 划分训练/测试集（同任务 2）
        df = spark.read.parquet(to_local_uri(model_path))
        feats = [c for c in df.columns if c not in NON_FEATURE_COLS]

        assembler = VectorAssembler(inputCols=feats, outputCol="features")
        data = assembler.transform(df).select(
            "features", F.col("SOH").alias("label")
        )
        train, test = data.randomSplit([0.8, 0.2], seed=seed)
        train = train.cache()
        test = test.cache()

        train_rows = train.count()
        test_rows = test.count()

        # 2. 依次实例化三个回归模型
        model_specs = [
            (
                "线性回归",
                LinearRegression(
                    featuresCol="features", labelCol="label", maxIter=100
                ),
            ),
            (
                "决策树",
                DecisionTreeRegressor(
                    featuresCol="features",
                    labelCol="label",
                    maxDepth=5,
                    seed=seed,
                ),
            ),
            (
                "随机森林",
                RandomForestRegressor(
                    featuresCol="features",
                    labelCol="label",
                    numTrees=100,
                    maxDepth=20,
                    maxBins=64,
                    seed=seed,
                ),
            ),
        ]

        evaluator = RegressionEvaluator(
            labelCol="label", predictionCol="prediction"
        )

        comparison_rows = []
        rf_model = None
        rf_preds_pdf = None

        # 3. 逐个模型训练、测试集预测并评估 MAE / RMSE / R²
        for model_name, estimator in model_specs:
            fitted = estimator.fit(train)
            preds = fitted.transform(test).cache()

            mae = round(evaluator.setMetricName("mae").evaluate(preds), 4)
            rmse = round(evaluator.setMetricName("rmse").evaluate(preds), 4)
            r2 = round(evaluator.setMetricName("r2").evaluate(preds), 4)

            print(f"MODEL {model_name} {mae:.4f} {rmse:.4f} {r2:.4f}")
            comparison_rows.append(
                {
                    "model": model_name,
                    "MAE": mae,
                    "RMSE": rmse,
                    "R2": r2,
                }
            )

            if model_name == "随机森林":
                rf_model = fitted
                rf_preds_pdf = preds.select("label", "prediction").toPandas()

            preds.unpersist()

        # 4. 落盘随机森林测试集逐点预测 t8_test_predictions.csv
        rf_preds_pdf.to_csv(pred_csv_path, index=False, encoding="utf-8")
        print(f"SAVED_PRED {len(rf_preds_pdf)}")

        # 提取并打印随机森林特征重要性 Top5
        importances = rf_model.featureImportances.toArray().tolist()
        feat_imp_sorted = sorted(
            [
                {"feature": feat, "importance": round(float(imp), 4)}
                for feat, imp in zip(feats, importances)
            ],
            key=lambda x: x["importance"],
            reverse=True,
        )
        top5_imp = feat_imp_sorted[:5]
        for item in top5_imp:
            print(f"IMPORT {item['feature']} {item['importance']:.4f}")

        # 落盘三模型对比表 model_comparison.csv（UTF-8 无 BOM 便于 Spark 直接读回）
        with comp_csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["model", "MAE", "RMSE", "R2"])
            writer.writeheader()
            writer.writerows(comparison_rows)

        # 落盘完整摘要 model_summary.json
        best_model = min(comparison_rows, key=lambda x: x["MAE"])
        summary_payload = {
            "seed": seed,
            "train_rows": train_rows,
            "test_rows": test_rows,
            "features": feats,
            "models": comparison_rows,
            "best_model": best_model,
            "rf_feature_importance_top5": top5_imp,
            "rf_feature_importance_all": feat_imp_sorted,
            "outputs": {
                "predictions_csv": str(pred_csv_path),
                "comparison_csv": str(comp_csv_path),
                "summary_json": str(summary_json_path),
            },
        }
        with summary_json_path.open("w", encoding="utf-8") as f:
            json.dump(summary_payload, f, ensure_ascii=False, indent=2)

        print(f"SAVED {to_local_uri(summary_json_path)}")
        print("SAVED_COMPARISON")

        train.unpersist()
        test.unpersist()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
