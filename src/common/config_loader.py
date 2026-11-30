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
    """将本地路径转为 Hadoop/Spark 兼容的 file:/// 路径。

    注意：不能使用 Path.as_uri()，因为它会把空格编码成 %20，
    而 Hadoop Path 会将 %20 当作字面字符查找，导致含空格目录报 PATH_NOT_FOUND。
    """
    posix_path = Path(path).resolve().as_posix().lstrip("/")
    return f"file:///{posix_path}"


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
