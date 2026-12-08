"""12月4日（day05）任务3 · L2 进阶：出图（B0046 / B0047 / B0048 多电池 SOH 对比图）。

业务问题：
    一块电池衰减快可能是偶然。把 B0046、B0047、B0048 三块长度均衡、首尾干净下降
    的电池 SOH 曲线画在同一张图上，加上 EOL 红线，直观看出谁老得快。

输入：
    原始 CSV 文件 metadata.csv

输出：
    outputs/figures/soh_clean_compare.png

运行方式：
    spark-submit src/1204_task03_l2_plot_compare.py
"""

import argparse
from pathlib import Path
import sys

# 自动把项目根目录加入 Python 搜索路径，支持直接 `spark-submit src/1204_task03_l2_plot_compare.py`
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


TARGET_BATTERIES = ["B0046", "B0047", "B0048"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="12月4日任务3 · L2 进阶：绘制 B0046/B0047/B0048 多电池 SOH 对比图"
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
    eol_threshold = float(cleaning_cfg.get("eol_soh_threshold", 0.70))

    figures_dir = Path(cfg["resolved_paths"]["outputs_dir"]) / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig_path = figures_dir / "soh_clean_compare.png"

    spark = create_spark_session(cfg, app_name_suffix="1204_task03_l2_plot_compare")
    try:
        # 1. 读 metadata.csv，Capacity 转数字、算 SOH，过滤 discharge 且 cap 在 0.5~2.05
        dis = (
            spark.read.csv(to_local_uri(meta_path), header=True, inferSchema=True)
            .withColumn("uid", F.col("uid").cast("int"))
            .withColumn("cap", F.col("Capacity").cast("double"))
            .withColumn("soh", F.col("cap") / F.lit(rated_capacity))
            .filter(F.col("type") == "discharge")
            .filter((F.col("cap") >= cap_min) & (F.col("cap") <= cap_max))
            .cache()
        )

        # 2. 建一张空图，循环三块电池 B0046、B0047、B0048
        fig, ax = plt.subplots(figsize=(9, 5))

        # 3. 每块电池筛出 uid 与 soh，按 uid 排序转 pandas，画带图例标签的曲线并打印点数
        for bat_id in TARGET_BATTERIES:
            pdf = (
                dis.filter(F.col("battery_id") == bat_id)
                .select("uid", "soh")
                .orderBy("uid")
                .toPandas()
            )
            ax.plot(pdf["uid"], pdf["soh"], linewidth=1.5, label=bat_id)
            print(f"LINES {bat_id} {len(pdf)}")

        # 4. 加 0.7 红色虚线参考线，设置轴标签、标题与图例，保存并打印 SAVED
        ax.axhline(
            y=eol_threshold,
            color="red",
            linestyle="--",
            linewidth=1.5,
            label=f"EOL {eol_threshold:g}",
        )
        ax.set_xlabel("uid (cycle order)")
        ax.set_ylabel("SOH")
        ax.set_title("SOH decay: B0046 vs B0047 vs B0048")
        ax.legend()
        fig.tight_layout()

        fig.savefig(fig_path, dpi=150)
        plt.close(fig)
        print(f"SAVED {fig_path}")

        dis.unpersist()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
