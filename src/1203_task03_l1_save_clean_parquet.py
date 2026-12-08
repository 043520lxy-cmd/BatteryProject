"""12月3日（day04）任务3 · L1 基础：清洗结果落盘（写出 t4_clean_discharge.parquet）。

业务问题：
    清洗结果要交给后面的特征工程和建模，所以写成 parquet 文件落盘，
    这是当天第一个可交付的数据产物。

输入：
    目录卡文件 metadata.csv

输出：
    data/processed/t4_clean_discharge.parquet（2538 行 × 11 列）

运行方式：
    spark-submit src/1203_task03_l1_save_clean_parquet.py
"""

import argparse
from pathlib import Path
import sys

# 自动把项目根目录加入 Python 搜索路径，支持直接 `spark-submit src/1203_task03_l1_save_clean_parquet.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pyspark.sql import functions as F

from src.common.config_loader import load_config, to_local_uri
from src.common.spark_utils import create_spark_session


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="12月3日任务3 · L1 基础：清洗放电记录并落盘为 t4_clean_discharge.parquet"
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

    processed_dir = Path(
        cfg["resolved_paths"].get("processed_dir", PROJECT_ROOT / "data" / "processed")
    )
    processed_dir.mkdir(parents=True, exist_ok=True)
    out_path = processed_dir / "t4_clean_discharge.parquet"

    spark = create_spark_session(
        cfg, app_name_suffix="1203_task03_l1_save_clean_parquet"
    )
    try:
        # 1. 读 metadata.csv，Capacity 去 [] 后转 double 生成 cap，只留 discharge 并按 0.5~2.05 过滤得到 clean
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
            .cache()
        )

        # 2. 用 overwrite 模式把 clean 写成 parquet 到 data/processed/t4_clean_discharge.parquet
        clean.write.mode("overwrite").parquet(to_local_uri(out_path))

        # 3. 统计行数与列数，按标准打印 WRITTEN / PARQUET / COLS
        written_rows = clean.count()
        print(f"WRITTEN {written_rows}")
        print(f"PARQUET {out_path.name}")
        print(f"COLS {len(clean.columns)}")

        clean.unpersist()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
