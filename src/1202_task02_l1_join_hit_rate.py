"""12月2日（day03）任务2 · L1 基础：JOIN 命中率（原始时序表与目录卡 inner join 核验）。

业务问题：
    把毫秒级时序和目录卡按文件名关联，并算出命中率，证明每一行时序都找到了
    对应的电池和温度。

输入：
    原始时序目录 data/*.csv 与目录卡 metadata.csv

运行方式：
    spark-submit src/1202_task02_l1_join_hit_rate.py
"""

import argparse
from pathlib import Path
import sys

# 自动把项目根目录加入 Python 搜索路径，支持直接 `spark-submit src/1202_task02_l1_join_hit_rate.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pyspark.sql import functions as F

from src.common.config_loader import load_config, to_local_uri
from src.common.spark_utils import create_spark_session


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="12月2日任务2 · L1 基础：计算 data/*.csv 与 metadata.csv 的 JOIN 命中率"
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

    spark = create_spark_session(cfg, app_name_suffix="1202_task02_l1_join_hit_rate")
    try:
        # 1. 读入 data/*.csv，提取 _fname 并 cache；读入 metadata.csv
        d = (
            spark.read.csv(glob_uri, header=True, inferSchema=False)
            .withColumn(
                "_fname",
                F.regexp_extract(F.input_file_name(), r"(\d+\.csv)$", 1),
            )
            .cache()
        )
        meta = spark.read.csv(
            to_local_uri(meta_path),
            header=True,
            inferSchema=False,
        )

        # 2. 用 inner join 按 d._fname == meta.filename 连接两表（小表广播避免大表 shuffle）
        joined = d.join(
            F.broadcast(meta),
            d["_fname"] == meta["filename"],
            how="inner",
        )

        # 3. 分别 count() 原始表 d 和 joined，得到关联前后行数
        raw_rows = d.count()
        join_rows = joined.count()

        # 4. 打印 JOIN_ROWS 以及保留两位小数的 JOIN_RATE
        join_rate = round(join_rows * 100.0 / raw_rows, 2)
        print(f"JOIN_ROWS {join_rows}")
        print(f"JOIN_RATE {join_rate}")

        d.unpersist()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
