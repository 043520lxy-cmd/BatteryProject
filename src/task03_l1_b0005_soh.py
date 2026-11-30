"""任务3 · L1 基础：用 Spark 第一次算出 SOH 并绘制 B0005 衰减曲线。

业务问题：
    全课程最重要的一步：把每次放电容量换算成 SOH，画出 B0005 的衰减曲线
    并标出 EOL 红线，让电池怎么老一眼看得见。

输入：
    目录卡 metadata.csv 中 B0005 的放电记录

输出：
    outputs/figures/B0005_SOH_spark.png

运行方式：
    spark-submit src/task03_l1_b0005_soh.py
"""

import argparse
from pathlib import Path
import sys

# 自动把项目根目录加入 Python 搜索路径，支持直接 `spark-submit src/task03_l1_b0005_soh.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

# 服务器无图形界面环境下必须使用非交互式后端 Agg
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pyspark.sql import functions as F

from src.common.config_loader import load_config, to_local_uri
from src.common.spark_utils import create_spark_session


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="任务3 · L1 基础：用 Spark 计算 B0005 的 SOH 并绘制衰减曲线"
    )
    parser.add_argument(
        "--config", default="config/config.yaml", help="配置文件路径"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    meta_path = Path(cfg["resolved_paths"]["raw_dataset_dir"]) / "metadata.csv"
    if not meta_path.exists():
        raise FileNotFoundError(f"找不到目录卡 metadata.csv: {meta_path}")

    cleaning_cfg = cfg.get("cleaning", {})
    rated_capacity = float(cleaning_cfg.get("rated_capacity_ah", 2.0))
    eol_threshold = float(cleaning_cfg.get("eol_soh_threshold", 0.70))

    figures_dir = Path(cfg["resolved_paths"]["outputs_dir"]) / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig_path = figures_dir / "B0005_SOH_spark.png"

    spark = create_spark_session(cfg, app_name_suffix="task03_l1_b0005_soh")
    try:
        # 1. 读入 metadata.csv，筛出 discharge 记录，将 Capacity 转成数字，新增 SOH 列
        meta = spark.read.csv(
            to_local_uri(meta_path),
            header=True,
            inferSchema=True,
        )

        discharge_df = (
            meta.filter(F.col("type") == "discharge")
            .withColumn("Capacity", F.col("Capacity").cast("double"))
            .withColumn("SOH", F.col("Capacity") / F.lit(rated_capacity))
        )

        # 2. 筛出 battery_id 为 B0005，按 uid 排序
        b0005_df = (
            discharge_df.filter(F.col("battery_id") == "B0005")
            .filter(F.col("SOH").isNotNull())
            .orderBy(F.col("uid").cast("int"))
        )

        # 3. 求 SOH 的最小值和最大值，按 4 位小数打印
        stats = b0005_df.agg(
            F.min("SOH").alias("min_soh"),
            F.max("SOH").alias("max_soh"),
        ).collect()[0]
        print(f"B0005 SOH 范围: {stats['min_soh']:.4f} ~ {stats['max_soh']:.4f}")

        # 4. 转成 pandas 数据，画 SOH 随循环序号变化的折线，并在 0.70 画红色虚线
        pdf = b0005_df.select("uid", "Capacity", "SOH").toPandas()
        cycles = range(1, len(pdf) + 1)

        plt.figure(figsize=(10, 5))
        plt.plot(
            cycles,
            pdf["SOH"],
            color="#1f77b4",
            linewidth=2.0,
            label="B0005 SOH",
        )
        plt.axhline(
            y=eol_threshold,
            color="red",
            linestyle="--",
            linewidth=1.5,
            label=f"EOL Threshold ({eol_threshold:.2f})",
        )
        plt.title("B0005 SOH Degradation Curve")
        plt.xlabel("Discharge Cycle")
        plt.ylabel("SOH (Capacity / 2.0 Ah)")
        plt.grid(True, linestyle=":", alpha=0.6)
        plt.legend()
        plt.tight_layout()
        plt.savefig(fig_path, dpi=150)
        plt.close()

        print(f"图已保存 {fig_path.name}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
