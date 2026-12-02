"""12月2日（day03）任务1 · L2 进阶：通配符批量读取（原始文件数与目录卡行数对账）。

业务问题：
    数清原始文件数并和目录卡行数对账，确认「一个文件对应目录卡一行」，
    后面的关联才有前提。

输入：
    原始时序目录 data/*.csv 与目录卡 metadata.csv

运行方式：
    spark-submit src/1202_task01_l2_file_meta_reconcile.py
"""

import argparse
from pathlib import Path
import sys

# 自动把项目根目录加入 Python 搜索路径，支持直接 `spark-submit src/1202_task01_l2_file_meta_reconcile.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pyspark.sql import functions as F

from src.common.config_loader import load_config, to_local_uri
from src.common.spark_utils import create_spark_session


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="12月2日任务1 · L2 进阶：核对原始 CSV 文件数与目录卡行数"
    )
    parser.add_argument(
        "--config", default="config/config.yaml", help="配置文件路径"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    raw_dir = Path(cfg["resolved_paths"]["raw_dataset_dir"])
    data_dir = raw_dir / "data"
    meta_path = raw_dir / "metadata.csv"

    if not data_dir.exists():
        raise FileNotFoundError(f"找不到原始时序目录 data/: {data_dir}")
    if not meta_path.exists():
        raise FileNotFoundError(f"找不到目录卡 metadata.csv: {meta_path}")

    glob_uri = f"{to_local_uri(data_dir)}/*.csv"

    spark = create_spark_session(
        cfg, app_name_suffix="1202_task01_l2_file_meta_reconcile"
    )
    try:
        # 1. 用通配符读入 data/*.csv，regexp_extract 提取 _fname 列
        raw = spark.read.csv(glob_uri, header=True, inferSchema=False).withColumn(
            "_fname",
            F.regexp_extract(F.input_file_name(), r"(\d+\.csv)$", 1),
        )

        # 2. 对 _fname 取 distinct 后 count()，得到来源文件数，打印 RAW_FILES
        raw_files = raw.select("_fname").distinct().count()
        print(f"RAW_FILES {raw_files}")

        # 3. 读入 metadata.csv，count() 其行数，打印 META_ROWS
        meta = spark.read.csv(
            to_local_uri(meta_path),
            header=True,
            inferSchema=False,
        )
        meta_rows = meta.count()
        print(f"META_ROWS {meta_rows}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
