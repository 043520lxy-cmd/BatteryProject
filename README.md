# BatteryProject

基于 **PySpark（本地文件系统模式，不使用 HDFS）** 的 NASA 锂电池老化数据集端到端分析与建模工程。

## 1. 目录结构说明

```text
BatteryProject/
├── config/
│   └── config.yaml                  # 统一配置（本地路径、Spark参数、清洗阈值、调试开关）
├── data/                            # 本地分层数据存储（不提交到 Git）
│   ├── bronze/                      # 只读原始数据（NASA Battery Dataset）
│   ├── silver/                      # 清洗并按工况合并后的 Parquet 中间表
│   └── gold/                        # 聚合特征 + SOH/EOL 标签的建模宽表（Parquet）
├── docx/                            # 项目进度、验收清单与分析文档
│   └── 00-项目里程碑与验收清单.md
├── logs/                            # 每个阶段自动生成的数据质检日志（dq_*.json）
├── notebooks/                       # 探索性分析与画图 Notebook
├── outputs/                         # 模型文件、指标与可视化图表（不提交到 Git）
│   ├── figures/
│   ├── metrics/
│   └── models/
├── scripts/
│   └── run_stage.sh                 # 服务器一键运行各阶段的 Shell 入口
├── src/                             # 按阶段编号的 PySpark 流水线源码
│   ├── common/
│   │   ├── config_loader.py         # 配置加载 + 本地 file:// URI 转换
│   │   ├── spark_utils.py           # 本地模式 SparkSession（强制 fs.defaultFS=file:///）
│   │   └── dq_utils.py              # 统一数据质检摘要记录
│   └── s00_env_check.py             # Stage 0：环境与原始数据连通性自检
├── .gitignore
├── requirements.txt
└── README.md
```

## 2. 服务器快速开始（Stage 0）

1. **确认数据路径**：`config/config.yaml` 中 `paths.raw_dataset_dir` 已默认指向 `data/bronze/NASA Battery Dataset/cleaned_dataset`（若服务器上数据放在其他本地目录，修改该路径即可）。
2. **安装轻量依赖**（如服务器尚未安装 `pyyaml` 等）：
   ```bash
   pip install -r requirements.txt
   ```
3. **运行 Stage 0 环境自检**：
   ```bash
   cd BatteryProject
   bash scripts/run_stage.sh s00_env_check
   ```
   若终端打印出 `metadata_rows: 7565`、`distinct_batteries: 34`，并在 `logs/dq_s00_env_check.json` 生成质检报告，即表示本地 PySpark 环境完全连通。

## 3. 调试模式与全量模式切换

在 `config/config.yaml` 中：
- `run_mode.debug_mode: true`：仅处理 4 块经典室温电池（`B0005 / B0006 / B0007 / B0018`），用于快速开发和联调。
- `run_mode.debug_mode: false`：处理全部 34 块电池、7,565 个时序文件。

## 4. 开发阶段规划

详见 [00-项目里程碑与验收清单.md](docx/00-项目里程碑与验收清单.md)。
