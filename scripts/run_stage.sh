#!/usr/bin/env bash
# BatteryProject 服务器阶段运行脚本（本地模式，不使用 HDFS）
# 用法示例：
#   bash scripts/run_stage.sh s00_env_check
#   bash scripts/run_stage.sh s01_ingest_to_parquet --config config/config.yaml

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

if [ $# -lt 1 ]; then
  echo "用法: bash scripts/run_stage.sh <stage_module_name> [extra_args...]"
  echo "示例: bash scripts/run_stage.sh s00_env_check"
  exit 1
fi

STAGE_NAME="$1"
shift

SCRIPT_PATH="src/${STAGE_NAME}.py"
if [ ! -f "${SCRIPT_PATH}" ]; then
  echo "[ERROR] 找不到脚本: ${SCRIPT_PATH}"
  exit 1
fi

export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"

echo "============================================================"
echo "[BatteryProject] Running stage: ${STAGE_NAME}"
echo "[BatteryProject] Project root : ${PROJECT_ROOT}"
echo "[BatteryProject] Start time   : $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================================"

if command -v spark-submit >/dev/null 2>&1; then
  spark-submit \
    --master "local[*]" \
    --conf "spark.hadoop.fs.defaultFS=file:///" \
    "${SCRIPT_PATH}" "$@"
else
  echo "[WARN] 未检测到 spark-submit，改用 python 直接运行（需已安装 pyspark）"
  python3 "${SCRIPT_PATH}" "$@"
fi

echo "[BatteryProject] Finished ${STAGE_NAME} at $(date '+%Y-%m-%d %H:%M:%S')"
