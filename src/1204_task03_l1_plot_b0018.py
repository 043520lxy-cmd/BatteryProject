"""12月4日（day05）任务3 · L1 基础：出图（绘制 B0018 SOH 衰减曲线图）。

业务问题：
    数据准备好后进入项目图01：把记录完整、首尾干净下降的 B0018 的 SOH 随循环顺序
    画成衰减曲线，直观看出电池的老化趋势。

输入：
    原始 CSV 文件 metadata.csv

输出：
    outputs/figures/b0018_soh.png

运行方式：
    spark-submit src/1204_task03_l1_plot_b0018.py
"""

import argparse
from pathlib import Path
import sys

# 自动把项目根目录加入 Python 搜索路径，支持直接 `spark-submit src/1204_task03_l1_plot_b0018.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

# 服务器无图形界面环境下使用 Agg 后端
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pyspark.sql import functions as F

from src.common.config_loader import load_config, to_local_uri
from src.common.spark_utils import create_spark_session


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="12月4日任务3 · L1 基础：绘制 B0018 SOH 衰减折线图"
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
    cap_min = float(cleaning_cfg.get("capacity_min_ah", 0.50))
    cap_max = float(cleaning_cfg.get("capacity_max_ah", 2.05))
    rated_capacity = float(cleaning_cfg.get("rated_capacity_ah", 2.0))

    figures_dir = Path(cfg["resolved_paths"]["outputs_dir"]) / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig_path = figures_dir / "b0018_soh.png"

    spark = create_spark_session(cfg, app_name_suffix="1204_task03_l1_plot_b0018")
    try:
        # 1. 读数据、生成 cap 与 soh，按 type='discharge' 且 cap 在 0.5~2.05 过滤得到 dis
        dis = (
            spark.read.csv(to_local_uri(meta_path), header=True, inferSchema=True)
            .withColumn("uid", F.col("uid").cast("int"))
            .withColumn("cap", F.col("Capacity").cast("double"))
            .withColumn("soh", F.col("cap") / F.lit(rated_capacity))
            .filter(F.col("type") == "discharge")
            .filter((F.col("cap") >= cap_min) & (F.col("cap") <= cap_max))
        )

        # 2. 筛出 B0018，选 uid 与 soh 两列并按 uid 升序排序
        # 3. 用 toPandas 转成小 DataFrame 并打印 PLOT_POINTS
        pdf = (
            dis.filter(F.col("battery_id") == "B0018")
            .select("uid", "soh")
            .orderBy("uid")
            .toPandas()
        )
        print(f"PLOT_POINTS {len(pdf)}")

        # 4. 用 matplotlib 的 Agg 后端画 uid 对 soh 的折线（无 EOL 参考线）
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(pdf["uid"], pdf["soh"], color="#1f77b4", linewidth=1.5)
        ax.set_xlabel("uid (cycle order)")
        ax.set_ylabel("SOH")
        ax.set_title("B0018 SOH decay")
        fig.tight_layout()

        # 5. 保存为 outputs/figures/b0018_soh.png 并打印 SAVED
        fig.savefig(fig_path, dpi=150)
        plt.close(fig)
        print(f"SAVED {fig_path}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
