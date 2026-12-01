"""任务4 · 全员任务：A. Spark 窥书堆（查看单个原始时序 CSV 结构与前 3 行）。

业务问题：
    看一眼真实数据文件长什么样，为立项书提供数据规模依据。

输入：
    data/00001.csv

运行方式：
    spark-submit src/task04_a_peek_raw_csv.py
"""

import argparse
from pathlib import Path
import sys

# 自动把项目根目录加入 Python 搜索路径，支持直接 `spark-submit src/task04_a_peek_raw_csv.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.config_loader import load_config, to_local_uri
from src.common.spark_utils import create_spark_session


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="任务4 · 全员任务：A. 查看 data/00001.csv 规模与前 3 行"
    )
    parser.add_argument(
        "--config", default="config/config.yaml", help="配置文件路径"
    )
    parser.add_argument(
        "--filename", default="00001.csv", help="待查看的时序 CSV 文件名"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    csv_path = Path(cfg["resolved_paths"]["raw_dataset_dir"]) / "data" / args.filename
    if not csv_path.exists():
        raise FileNotFoundError(f"找不到原始时序文件: {csv_path}")

    spark = create_spark_session(cfg, app_name_suffix="task04_a_peek_raw_csv")
    try:
        # 1. 用 spark.read.csv 读入 data/00001.csv（带表头、自动推断类型）
        raw = spark.read.csv(
            to_local_uri(csv_path),
            header=True,
            inferSchema=True,
        )

        # 2. 用 len(raw.columns) 数列数、raw.count() 数行数，配标记打印
        print(f"列数: {len(raw.columns)} 行数: {raw.count()}")

        # 3. 打印 raw.columns，再 raw.show(3) 看前 3 行
        print(f"列名: {raw.columns}")
        raw.show(3)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
