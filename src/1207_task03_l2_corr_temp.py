"""12月7日（day06）任务3 · L2 进阶：相关性（SOH 与环境温度、容量的 Pearson 相关系数）。

业务问题：
    算 SOH 与环境温度的相关系数，判断温度与健康度之间有没有线性关联、关联多强；
    同时复算 SOH-容量相关作对照，结果供 T9 图⑥ 相关性条形取数。

输入：
    metadata.csv（type='discharge' 且容量 0.5~2.05）

运行方式：
    spark-submit src/1207_task03_l2_corr_temp.py
"""

import argparse
from pathlib import Path
import sys

# 自动把项目根目录加入 Python 搜索路径，支持直接 `spark-submit src/1207_task03_l2_corr_temp.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pyspark.sql import functions as F

from src.common.config_loader import load_config, to_local_uri
from src.common.spark_utils import create_spark_session


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="12月7日任务3 · L2 进阶：计算 SOH 与环境温度、容量的相关系数"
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

    spark = create_spark_session(cfg, app_name_suffix="1207_task03_l2_corr_temp")
    try:
        # 1. 读 metadata.csv，Capacity 转 double 成 cap，soh = cap / 2.0，过滤 discharge 且 cap∈[0.5, 2.05]
        # 2. 造列 cycle_idx = uid.cast(double)、temp_num = ambient_temperature.cast(double)
        # 3. select 出 soh、cycle_idx、cap、temp_num 四列
        df = (
            spark.read.csv(to_local_uri(meta_path), header=True, inferSchema=True)
            .withColumn("cap", F.col("Capacity").cast("double"))
            .withColumn("soh", F.col("cap") / F.lit(rated_capacity))
            .filter(F.col("type") == "discharge")
            .filter((F.col("cap") >= cap_min) & (F.col("cap") <= cap_max))
            .withColumn("cycle_idx", F.col("uid").cast("double"))
            .withColumn("temp_num", F.col("ambient_temperature").cast("double"))
            .select("soh", "cycle_idx", "cap", "temp_num")
        )

        # 4. 用 corr 算 soh 与 temp_num、soh 与 cap，round 到 4 位并打印
        row = df.select(
            F.round(F.corr("soh", "temp_num"), 4).alias("corr_temp"),
            F.round(F.corr("soh", "cap"), 4).alias("corr_cap"),
        ).first()
        print(f"CORR_SOH_TEMP {row['corr_temp']}")
        print(f"CORR_SOH_CAP {row['corr_cap']}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
