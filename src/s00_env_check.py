"""Stage 0: 服务器本地 PySpark 环境与原始数据连通性检查脚本。

运行方式：
    bash scripts/run_stage.sh s00_env_check
或：
    python3 src/s00_env_check.py --config config/config.yaml
"""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.config_loader import load_config, to_local_uri
from src.common.dq_utils import save_dq_report
from src.common.spark_utils import create_spark_session


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 0: PySpark 环境与本地数据检查")
    parser.add_argument(
        "--config", default="config/config.yaml", help="配置文件路径"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    raw_dir = Path(cfg["resolved_paths"]["raw_dataset_dir"])
    meta_path = raw_dir / "metadata.csv"
    data_dir = raw_dir / "data"

    if not meta_path.exists():
        raise FileNotFoundError(
            f"找不到原始目录卡 metadata.csv: {meta_path}\n"
            f"请检查 config/config.yaml 中的 paths.raw_dataset_dir 配置。"
        )

    csv_count = len(list(data_dir.glob("*.csv"))) if data_dir.exists() else 0

    spark = create_spark_session(cfg, app_name_suffix="s00_env_check")
    try:
        meta_df = (
            spark.read.option("header", True)
            .option("inferSchema", False)
            .csv(to_local_uri(meta_path))
        )

        total_rows = meta_df.count()
        battery_count = meta_df.select("battery_id").distinct().count()
        type_counts = {
            row["type"]: row["count"]
            for row in meta_df.groupBy("type").count().collect()
        }

        print("=== Stage 0 环境检查通过 ===")
        print(f"Spark Version : {spark.version}")
        print(f"Raw Dataset   : {raw_dir}")
        meta_df.show(5, truncate=False)

        save_dq_report(
            stage_name="s00_env_check",
            metrics={
                "spark_version": spark.version,
                "metadata_rows": total_rows,
                "expected_metadata_rows": 7565,
                "local_csv_files": csv_count,
                "distinct_batteries": battery_count,
                "type_counts": type_counts,
                "debug_mode": cfg.get("run_mode", {}).get("debug_mode", True),
            },
            logs_dir=cfg["resolved_paths"]["logs_dir"],
        )
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
