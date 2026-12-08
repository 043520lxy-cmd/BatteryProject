"""12月3日（day04）任务2 · L2 进阶：清洗打标签（构造 SOH 与 EOL 标签并核对口径）。

业务问题：
    给清洗后的每条循环打上健康度和到寿标签，让后续建模能直接用 SOH/EOL 判断电池状态，
    并核对清洗口径是否与项目成果一致。

输入：
    目录卡文件 metadata.csv

运行方式：
    spark-submit src/1203_task02_l2_clean_and_label.py
"""

import argparse
from pathlib import Path
import sys

# 自动把项目根目录加入 Python 搜索路径，支持直接 `spark-submit src/1203_task02_l2_clean_and_label.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pyspark.sql import functions as F

from src.common.config_loader import load_config, to_local_uri
from src.common.spark_utils import create_spark_session


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="12月3日任务2 · L2 进阶：清洗放电记录并构造 SOH / EOL 标签"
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

    spark = create_spark_session(cfg, app_name_suffix="1203_task02_l2_clean_and_label")
    try:
        # 1. 读 metadata.csv，去 [] 转 double 生成 cap，只留 discharge 并按 0.5~2.05 过滤得到 clean
        # 2. 新增 SOH = cap / 2.0
        # 3. 新增 EOL：SOH <= 0.7 取 1，否则取 0
        clean = (
            spark.read.csv(to_local_uri(meta_path), header=True, inferSchema=True)
            .withColumn(
                "cap",
                F.regexp_replace(F.col("Capacity").cast("string"), r"[\[\]]", "").cast(
                    "double"
                ),
            )
            .filter(F.col("type") == "discharge")
            .filter((F.col("cap") >= cap_min) & (F.col("cap") <= cap_max))
            .withColumn("SOH", F.col("cap") / F.lit(rated_capacity))
            .withColumn(
                "EOL",
                F.when(F.col("SOH") <= F.lit(eol_threshold), F.lit(1)).otherwise(
                    F.lit(0)
                ),
            )
            .cache()
        )

        # 打印 SOH 最高、最低各一条样例（SAMPLE_HIGH / SAMPLE_LOW）
        hi = clean.orderBy(F.col("SOH").desc()).first()
        lo = clean.orderBy(F.col("SOH").asc()).first()
        print(
            f"SAMPLE_HIGH {hi['battery_id']} CAP {hi['cap']:.4f} "
            f"SOH {hi['SOH']:.4f} EOL {hi['EOL']}"
        )
        print(
            f"SAMPLE_LOW {lo['battery_id']} CAP {lo['cap']:.4f} "
            f"SOH {lo['SOH']:.4f} EOL {lo['EOL']}"
        )

        # 4. 用 agg 取 SOH 的最小值和最大值并四舍五入 4 位，打印 SOH_MIN、SOH_MAX
        stats = clean.agg(
            F.round(F.min("SOH"), 4).alias("soh_min"),
            F.round(F.max("SOH"), 4).alias("soh_max"),
        ).collect()[0]
        print(f"SOH_MIN {stats['soh_min']:.4f}")
        print(f"SOH_MAX {stats['soh_max']:.4f}")

        # 5. 筛选 EOL == 1 的行计数，打印 EOL_CYCLES
        eol_cycles = clean.filter(F.col("EOL") == 1).count()
        print(f"EOL_CYCLES {eol_cycles}")

        clean.unpersist()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
