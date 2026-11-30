"""PySpark Session 统一管理工具（强制本地文件系统模式，不依赖 HDFS）。"""

from typing import Any, Dict, Optional
from pyspark.sql import SparkSession


def create_spark_session(
    cfg: Dict[str, Any], app_name_suffix: Optional[str] = None
) -> SparkSession:
    """根据 config.yaml 创建本地模式 SparkSession。"""
    spark_cfg = cfg.get("spark", {})
    base_name = spark_cfg.get("app_name", "BatteryProject")
    app_name = f"{base_name}_{app_name_suffix}" if app_name_suffix else base_name

    builder = (
        SparkSession.builder.appName(app_name)
        .master(spark_cfg.get("master", "local[*]"))
        .config("spark.driver.memory", str(spark_cfg.get("driver_memory", "4g")))
        .config(
            "spark.sql.shuffle.partitions",
            str(spark_cfg.get("shuffle_partitions", 16)),
        )
    )

    # 强制使用本地文件系统，防止服务器环境变量指向 HDFS 导致读写失败
    if spark_cfg.get("local_fs_only", True):
        builder = builder.config("spark.hadoop.fs.defaultFS", "file:///")

    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel(spark_cfg.get("log_level", "WARN"))
    return spark
