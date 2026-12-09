"""12月7日（day06）任务4 · L2 进阶：温度报告（汇总实验组总数与到寿组数结论）。

业务问题：
    把到寿结论写进温度报告：汇总 39 组中 27 组到寿，作为 T9 大屏图④ 的一句话结论。

输入：
    metadata.csv（type='discharge' 且容量 0.5~2.05）

运行方式：
    spark-submit src/1207_task04_l2_eol_report.py
"""

import argparse
from pathlib import Path
import sys

# 自动把项目根目录加入 Python 搜索路径，支持直接 `spark-submit src/1207_task04_l2_eol_report.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pyspark.sql import functions as F

from src.common.config_loader import load_config, to_local_uri
from src.common.spark_utils import create_spark_session


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="12月7日任务4 · L2 进阶：输出温度报告 EOL 汇总结论行"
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

    spark = create_spark_session(cfg, app_name_suffix="1207_task04_l2_eol_report")
    try:
        # 1. 读 metadata.csv，Capacity 转 double 成 cap，soh = cap / 2.0，过滤 discharge 且 cap∈[0.5, 2.05]
        dis = (
            spark.read.csv(to_local_uri(meta_path), header=True, inferSchema=True)
            .withColumn("cap", F.col("Capacity").cast("double"))
            .withColumn("soh", F.col("cap") / F.lit(rated_capacity))
            .filter(F.col("type") == "discharge")
            .filter((F.col("cap") >= cap_min) & (F.col("cap") <= cap_max))
        )

        # 2. 按 battery_id + ambient_temperature 分组取 min(soh)=soh_min，得到实验组表 g
        g = (
            dis.groupBy("battery_id", "ambient_temperature")
            .agg(F.min("soh").alias("soh_min"))
            .cache()
        )

        # 3. 统计总组数 groups 与到寿组数 eol
        groups = g.count()
        eol = g.filter(F.col("soh_min") <= eol_threshold).count()

        # 4. 用字符串格式化打印 REPORT groups=... eol=...
        print(f"REPORT groups={groups} eol={eol}")

        g.unpersist()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
