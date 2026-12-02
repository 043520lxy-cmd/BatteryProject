"""12月2日（day03）任务1 · L1 基础：通配符批量读取 7565 个原始 CSV 并提取文件名。

业务问题：
    今天第一步是把整座数据书库一次读进 Spark：只有先确认全库总行数，
    才谈得上后续的关联和建模。

输入：
    原始时序目录 data/*.csv（7565 个小 CSV，用通配符一次读入）

运行方式：
    spark-submit src/1202_task01_l1_glob_read.py
"""

import argparse
from pathlib import Path
import sys

# 自动把项目根目录加入 Python 搜索路径，支持直接 `spark-submit src/1202_task01_l1_glob_read.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pyspark.sql import functions as F

from src.common.config_loader import load_config, to_local_uri
from src.common.spark_utils import create_spark_session


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="12月2日任务1 · L1 基础：通配符批量读取 data/*.csv 并提取 _fname"
    )
    parser.add_argument(
        "--config", default="config/config.yaml", help="配置文件路径"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    data_dir = Path(cfg["resolved_paths"]["raw_dataset_dir"]) / "data"
    if not data_dir.exists():
        raise FileNotFoundError(f"找不到原始时序目录 data/: {data_dir}")

    glob_uri = f"{to_local_uri(data_dir)}/*.csv"

    spark = create_spark_session(cfg, app_name_suffix="1202_task01_l1_glob_read")
    try:
        # 1. 用 spark.read.csv 加通配符 data/*.csv 一次读入全部文件（header=True, inferSchema=True）
        # 2. 用 input_file_name() + regexp_extract 抠出末尾文件名存入 _fname 列
        # 3. cache 缓存 DataFrame，避免后续多次 action 重复读盘
        raw = (
            spark.read.csv(glob_uri, header=True, inferSchema=True)
            .withColumn(
                "_fname",
                F.regexp_extract(F.input_file_name(), r"(\d+\.csv)$", 1),
            )
            .cache()
        )

        # 4. count() 得到总行数，按「RAW_ROWS 数字」格式打印
        print(f"RAW_ROWS {raw.count()}")

        # 5. 对 _fname 取 distinct、orderBy 后 show 前 3 行
        raw.select("_fname").distinct().orderBy("_fname").show(3)

        raw.unpersist()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
