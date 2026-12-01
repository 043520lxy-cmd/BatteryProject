"""12月1日（day02）任务2 · L2 进阶：三类文件表头对比（量化独有字段与共有字段）。

业务问题：
    把三类表头的差异量化出来：哪些字段是某类独有、三类有没有共有字段，
    从而证明必须按 type 分表处理。

输入：
    data/ 下三个代表文件：00003.csv（charge）、00001.csv（discharge）、00002.csv（impedance）

运行方式：
    spark-submit src/1201_task02_l2_compare_headers.py
"""

import argparse
from pathlib import Path
import sys

# 自动把项目根目录加入 Python 搜索路径，支持直接 `spark-submit src/1201_task02_l2_compare_headers.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.config_loader import load_config, to_local_uri
from src.common.spark_utils import create_spark_session


SAMPLE_FILES = {
    "charge": "00003.csv",
    "discharge": "00001.csv",
    "impedance": "00002.csv",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="12月1日任务2 · L2 进阶：对比三类代表 CSV 的独有字段与共有字段"
    )
    parser.add_argument(
        "--config", default="config/config.yaml", help="配置文件路径"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    data_dir = Path(cfg["resolved_paths"]["raw_dataset_dir"]) / "data"
    for cycle_type, fn in SAMPLE_FILES.items():
        if not (data_dir / fn).exists():
            raise FileNotFoundError(f"找不到 {cycle_type} 代表文件: {data_dir / fn}")

    spark = create_spark_session(cfg, app_name_suffix="1201_task02_l2_compare_headers")
    try:
        # 1. 读入三个代表文件，各取列名集合 set(columns)
        col_sets = {}
        for cycle_type, fn in SAMPLE_FILES.items():
            df = spark.read.csv(
                to_local_uri(data_dir / fn),
                header=True,
                inferSchema=False,
            )
            col_sets[cycle_type] = set(df.columns)

        # 2. 对每一类，把另外两类的列名求并集，再用差集算出该类独有字段，sorted 后打印
        for cycle_type in ["charge", "discharge", "impedance"]:
            others_union = set().union(
                *(cols for k, cols in col_sets.items() if k != cycle_type)
            )
            unique_cols = sorted(col_sets[cycle_type] - others_union)
            print(f"{cycle_type} 独有: {unique_cols}")

        # 3. 用交集 set.intersection 求三类共有的字段并打印
        common_cols = sorted(set.intersection(*col_sets.values()))
        print(f"三类共有: {common_cols}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
