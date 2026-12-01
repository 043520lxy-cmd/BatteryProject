"""12月1日（day02）任务2 · L1 基础：三类文件表头对比（按测试类型找代表文件）。

业务问题：
    要从 data/ 里翻开文件看表头，得先按类型各挑一个代表文件——目录卡上的 filename
    就是去书库找书的书号。

输入：
    目录卡 metadata.csv

运行方式：
    spark-submit src/1201_task02_l1_sql_sample_files.py
"""

import argparse
from pathlib import Path
import sys

# 自动把项目根目录加入 Python 搜索路径，支持直接 `spark-submit src/1201_task02_l1_sql_sample_files.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.config_loader import load_config, to_local_uri
from src.common.spark_utils import create_spark_session


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="12月1日任务2 · L1 基础：用 Spark SQL 按 type 各挑一个代表 CSV 文件名"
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

    spark = create_spark_session(cfg, app_name_suffix="1201_task02_l1_sql_sample_files")
    try:
        # 1. 读入 metadata.csv 并注册临时视图 meta
        meta = spark.read.csv(
            to_local_uri(meta_path),
            header=True,
            inferSchema=True,
        )
        meta.createOrReplaceTempView("meta")

        # 2. 按 type 分组取 MIN(filename) 作为代表文件名 fn
        # 3. 按 type 字母序排列（charge -> discharge -> impedance）并 show 查看
        result = spark.sql(
            """
            SELECT type, MIN(filename) AS fn
            FROM meta
            GROUP BY type
            ORDER BY type
            """
        )
        result.show()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
