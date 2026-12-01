"""12月1日（day02）任务3 · L1 基础：实验组对比表（按环境温度分组统计放电循环数与电池数）。

业务问题：
    不同温度下各测了多少次放电循环、涉及多少块电池，这是温度对比的第一张基础表。

输入：
    目录卡 metadata.csv（仅使用 type='discharge' 放电记录）

运行方式：
    spark-submit src/1201_task03_l1_sql_temp_group.py
"""

import argparse
from pathlib import Path
import sys

# 自动把项目根目录加入 Python 搜索路径，支持直接 `spark-submit src/1201_task03_l1_sql_temp_group.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pyspark.sql import functions as F

from src.common.config_loader import load_config, to_local_uri
from src.common.spark_utils import create_spark_session


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="12月1日任务3 · L1 基础：按环境温度分组统计放电循环数与涉及电池数"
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

    rated_capacity = float(cfg.get("cleaning", {}).get("rated_capacity_ah", 2.0))

    spark = create_spark_session(cfg, app_name_suffix="1201_task03_l1_sql_temp_group")
    try:
        # 1. 读入 metadata.csv，把 Capacity 转成数字（新列 cap），再算 SOH = cap / 2（新列 soh）
        meta = spark.read.csv(
            to_local_uri(meta_path),
            header=True,
            inferSchema=True,
        )
        m2 = meta.withColumn("cap", F.col("Capacity").cast("double")).withColumn(
            "soh", F.col("cap") / F.lit(rated_capacity)
        )

        # 2. 把处理好的表注册成临时视图 m2
        m2.createOrReplaceTempView("m2")

        # 3. 只筛 type='discharge'，按环境温度分组统计循环数和去重电池数
        # 4. 按温度升序 ORDER BY 后 show 查看结果
        result = spark.sql(
            """
            SELECT
                ambient_temperature AS temp,
                COUNT(*) AS cycles,
                COUNT(DISTINCT battery_id) AS bat
            FROM m2
            WHERE type = 'discharge'
            GROUP BY ambient_temperature
            ORDER BY temp
            """
        )
        result.show()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
