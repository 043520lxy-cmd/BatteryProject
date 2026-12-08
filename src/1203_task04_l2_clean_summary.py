"""12月3日（day04）任务4 · L2 进阶：清洗规则文档（清洗闭环计数与覆盖实验组数）。

业务问题：
    把清洗口径写成可核对的闭环：总数、有效数、剔除数要对得上，并说明清洗结果
    覆盖了多少组实验，三句话可直接写进清洗规则文档。

输入：
    目录卡文件 metadata.csv

运行方式：
    spark-submit src/1203_task04_l2_clean_summary.py
"""

import argparse
from pathlib import Path
import sys

# 自动把项目根目录加入 Python 搜索路径，支持直接 `spark-submit src/1203_task04_l2_clean_summary.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pyspark.sql import functions as F

from src.common.config_loader import load_config, to_local_uri
from src.common.spark_utils import create_spark_session


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="12月3日任务4 · L2 进阶：统计清洗闭环计数及覆盖实验组数"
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

    spark = create_spark_session(cfg, app_name_suffix="1203_task04_l2_clean_summary")
    try:
        # 1. 读 metadata.csv，Capacity 去 [] 后转 double 生成 cap，只留 discharge 记录
        dis = (
            spark.read.csv(to_local_uri(meta_path), header=True, inferSchema=True)
            .withColumn(
                "cap",
                F.regexp_replace(F.col("Capacity").cast("string"), r"[\[\]]", "").cast(
                    "double"
                ),
            )
            .filter(F.col("type") == "discharge")
            .cache()
        )

        # 2. 按 cap 在 0.5~2.05 之间过滤得到 clean
        clean = dis.filter((F.col("cap") >= cap_min) & (F.col("cap") <= cap_max)).cache()

        # 3. 打印 TOTAL、VALID 与 REMOVED（两者之差）
        total = dis.count()
        valid = clean.count()
        removed = total - valid
        print(f"TOTAL {total}")
        print(f"VALID {valid}")
        print(f"REMOVED {removed}")

        # 4. 对 clean 的 battery_id 与 ambient_temperature 组合去重计数，打印 GROUPS
        groups = clean.select("battery_id", "ambient_temperature").distinct().count()
        print(f"GROUPS {groups}")

        clean.unpersist()
        dis.unpersist()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
