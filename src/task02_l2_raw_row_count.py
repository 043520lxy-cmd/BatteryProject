"""任务2 · L2 进阶：用 Spark 数清数据家底（原始 7565 个时序 CSV 总行数）。

业务问题：
    L1 数的是目录卡 7565 行（每份文件一行摘要），真正的原始时序藏在 data/ 下的
    7565 个小 CSV 里。用通配符一次读全部文件数总行数，才知道这个项目到底多大、
    为什么非用 Spark 不可。

输入：
    data/*.csv（全部 7565 个小 CSV）

运行方式：
    spark-submit src/task02_l2_raw_row_count.py
"""

import argparse
from pathlib import Path
import sys

# 自动把项目根目录加入 Python 搜索路径，支持直接 `spark-submit src/task02_l2_raw_row_count.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.config_loader import load_config, to_local_uri
from src.common.spark_utils import create_spark_session


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="任务2 · L2 进阶：用通配符统计全部原始时序 CSV 总行数"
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

    # 先将目录转为本地 file:/// URI，再拼接通配符 *.csv
    glob_uri = f"{to_local_uri(data_dir)}/*.csv"

    spark = create_spark_session(cfg, app_name_suffix="task02_l2_raw_row_count")
    try:
        # 1. 用通配符 data/*.csv 一次性读入全部小 CSV
        #    header=True 会自动跳过每个 CSV 的表头行；inferSchema=False 避免二次扫描提速
        raw_df = spark.read.csv(glob_uri, header=True, inferSchema=False)

        # 2. 用 count() 数出原始总行数
        total_raw_rows = raw_df.count()

        # 3. 打印「原始文件总行数」标记和数字
        print(f"原始文件总行数: {total_raw_rows}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
