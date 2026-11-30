"""配置加载与本地路径解析工具（不使用 HDFS）。"""

from pathlib import Path
from typing import Any, Dict, Union
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_path(path_str: Union[str, Path], base_dir: Path = PROJECT_ROOT) -> Path:
    """将配置中的相对路径解析为绝对路径；若已是绝对路径则直接返回。"""
    p = Path(path_str)
    if not p.is_absolute():
        p = (base_dir / p).resolve()
    return p


def to_local_uri(path: Union[str, Path]) -> str:
    """将本地路径转为 file:// URI，避免 Spark 在有 Hadoop 配置的服务器上误连 HDFS。"""
    return Path(path).resolve().as_uri()


def load_config(config_path: Union[str, Path] = "config/config.yaml") -> Dict[str, Any]:
    """加载 YAML 配置并补充解析后的绝对路径字典 `resolved_paths`。"""
    cfg_file = resolve_path(config_path)
    if not cfg_file.exists():
        raise FileNotFoundError(f"配置文件不存在: {cfg_file}")

    with cfg_file.open("r", encoding="utf-8") as f:
        cfg: Dict[str, Any] = yaml.safe_load(f)

    raw_paths = cfg.get("paths", {})
    cfg["resolved_paths"] = {
        key: str(resolve_path(val)) for key, val in raw_paths.items()
    }
    cfg["project_root"] = str(PROJECT_ROOT)
    return cfg
