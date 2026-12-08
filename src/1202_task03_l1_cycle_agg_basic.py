"""12月2日（day03）任务3 · L1 基础：按循环聚合特征（n_points 与 v_mean）。

业务问题：
    把毫秒级采样点压成「一个放电循环一行」的第一版特征表，先练 2 个特征，
    确认能聚出 2794 个循环。

输入：
    原始时序目录 data/*.csv 与目录卡 metadata.csv（仅使用 type='discharge' 放电记录）

运行方式：
    spark-submit src/1202_task03_l1_cycle_agg_basic.py
"""

import argparse
from pathlib import Path
import sys

# 自动把项目根目录加入 Python 搜索路径，支持直接 `spark-submit src/1202_task03_l1_cycle_agg_basic.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pyspark.sql import functions as F

from src.common.config_loader import load_config, to_local_uri
from src.common.spark_utils import create_spark_session


NUMERIC_COLS = [
    "Voltage_measured",
    "Current_measured",
    "Temperature_measured",
    "Time",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="12月2日任务3 · L1 基础：按放电循环聚合采样点数 n_points 与电压均值 v_mean"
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

    spark = create_spark_session(cfg, app_name_suffix="1202_task03_l1_cycle_agg_basic")
    try:
        # 1. 读入 data/*.csv 提取 _fname 并 cache；读入 metadata.csv；按 _fname = filename 做 inner join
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
        ).select("filename", "type", "battery_id", "uid")

        joined = d.join(
            F.broadcast(meta),
            d["_fname"] == meta["filename"],
            how="inner",
        )

        # 2. filter 只留 type='discharge'
        dis = joined.filter(F.col("type") == "discharge")

        # 3. 把 Voltage_measured、Current_measured、Temperature_measured、Time 四列 cast 成 double
        for col_name in NUMERIC_COLS:
            dis = dis.withColumn(col_name, F.col(col_name).cast("double"))

        # 4. 按 _fname、battery_id、uid 分组，agg 出 count(*) 作 n_points、avg(Voltage_measured) 作 v_mean
        cycles_df = (
            dis.groupBy("_fname", "battery_id", "uid")
            .agg(
                F.count("*").alias("n_points"),
                F.avg("Voltage_measured").alias("v_mean"),
            )
            .cache()
        )

        # 5. count() 得到循环数，按「CYCLES 数字」格式打印
        print(f"CYCLES {cycles_df.count()}")

        # 6. select 出 n_points 和 round(v_mean, 4)，show 前 3 行
        cycles_df.select(
            "n_points",
            F.round(F.col("v_mean"), 4).alias("v_mean"),
        ).show(3)

        cycles_df.unpersist()
        d.unpersist()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
