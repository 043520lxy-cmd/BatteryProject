"""数据质检（Data Quality）日志记录与打印工具。"""

from datetime import datetime
import json
from pathlib import Path
from typing import Any, Dict


def save_dq_report(
    stage_name: str, metrics: Dict[str, Any], logs_dir: str
) -> Path:
    """将某阶段的数据质检指标保存为 JSON 文件，并打印可读摘要。"""
    out_dir = Path(logs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "stage": stage_name,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "metrics": metrics,
    }

    report_path = out_dir / f"dq_{stage_name}.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"\n[DQ Summary - {stage_name}]")
    for k, v in metrics.items():
        print(f"  - {k}: {v}")
    print(f"  - saved_to: {report_path}\n")
    return report_path
