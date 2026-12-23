
## 目录结构

```text
NetSemantic/
├── run.py                  # 主命令行入口
├── run.bat                 # Windows 一键离线运行脚本（自动检测/创建 .venv）
├── run_llm.bat             # Windows 一键 LLM 单样本测试脚本
├── settings.json           # 默认配置（路径、滑窗、阈值、模型参数等）
├── requirements.txt        # 基础运行依赖
├── requirements-paper.txt  # 可选扩展依赖（SBERT / Word2Vec / Z3）
├── netsemantic/
│   ├── sources.py          # 数据发现与多格式解析（NS-3 CSV、拓扑、设备、历史存档）
│   ├── diagnosis.py        # 滑窗统计、符号条件求值、知识子图与离线规则基线
│   ├── model.py            # OpenAI 兼容 API 客户端、本地缓存、提示词集成与消融流程
│   ├── experiments.py      # NS-3、合成自检（demo）及历史复算编排
│   ├── extensions.py       # 扩展数据集适配（NF-UNSW-NB15、PCIe、FUSD）
│   ├── evaluation.py       # 异常检测与多分类指标统计及结果输出
│   └── report.py           # 独立静态 HTML 实验报告生成
└── tests/
    └── test_runner.py      # 离线单元测试
```

## 环境与安装

- **Python 版本**：支持 Python 3.7+，推荐 **Python 3.11**（CI 与可选扩展依赖验证环境）。
- **基础依赖**：仅需 `numpy>=1.21` 和 `openpyxl>=3.0`，离线模式无需 GPU、外网或外部数据库。

```bash
# 安装基础依赖
python -m pip install -r requirements.txt

# 可选：启用 Sentence-BERT 摘要筛选、Word2Vec 图谱检索和 Z3 符号验证
python -m pip install -r requirements-paper.txt
```

## 快速开始

### 1. 环境自检（无需外部数据）

使用内置 7 类合成信号验证安装与输出流程，并运行离线单元测试：

```bash
python run.py --task demo --export
python -m unittest discover -s tests -v
```

### 2. 运行本地离线实验

```bash
# 自动发现 settings.json 中可用的本地数据集并运行（若均不存在则回退至 demo）
python run.py
```

### 3. Windows 一键脚本

- **`run.bat`**：离线运行入口。自动优先使用 `.venv\Scripts\python.exe`（缺少依赖时自动创建 `.venv` 并安装 `requirements.txt`）；无参执行完成后自动打开 `outputs/index.html`。
- **`run_llm.bat`**：LLM 单样本测试入口，等价于：
  ```bash
  run.bat --task ns3 --scale 13to16 --label appdown --limit 1 --engine llm --export
  ```
- 如需在自动化脚本中禁用自动打开浏览器和失败暂停，可设置环境变量 `NETSEMANTIC_NO_OPEN=1`。

## 数据目录与格式规范

默认从 `settings.json` 的 `paths` 中按顺序匹配首个存在的路径，建议将外部数据统一放置于 `data/`（已加入 `.gitignore`）：

```text
data/
├── fault_data_c/                                  # NS-3 时序数据（也兼容 fault_data_<scale>/[time/]<label>/）
│   ├── fault_data_c9to12/<label>/<label>_<sid>_<node>.csv
│   ├── fault_data_c13to16/<label>/<label>_<sid>_<node>.csv
│   └── fault_data_c17to20/<label>/<label>_<sid>_<node>.csv
├── context/                                       # 可选：拓扑、设备清单与节点日志
│   └── fault_data_<scale>/
│       ├── device.csv                             # 设备背景指标范围
│       ├── topology/<label>/<label>_<sid>.csv     # 对称 0/1 邻接矩阵
│       └── log/<label>/<label>_<sid>_<node>.csv   # 节点日志（需 --logs 显式启用，支持 UTF-8 / GB18030）
├── pkl/                                           # history 历史预测存档
│   └── <label>_fault_data_c<scale>.pkl
├── NF-UNSW-NB15.csv                               # nb15 流量数据集
├── ali/                                           # pcie 链路错误工作簿
│   ├── normal/*.xlsx
│   └── fault/
│       ├── fault_1/*.xlsx
│       └── fault_2/*.xlsx
└── fusd/                                          # fusd 分段数值飞行遥测 CSV
    └── {normal,impact,short_circuit,scale,drift,noise}/*.csv
```

### 各任务数据说明

| 任务 | 类别与统计单位 | 数据格式与处理说明 |
| --- | --- | --- |
| `ns3` | 3 种规模（`9to12` / `13to16` / `17to20`）、7 类状态（`normal`, `appdown`, `congest`, `malicious`, `nodedown`, `obstacle`, `out`）；同规模、同类别、同实验编号 `<sid>` 下所有观测节点合为 1 个样本 | 默认 `--layout raw` 接受无表头 48 列（截取第 6–41 列共 36 列）或 36 列非负数值 CSV，每 `rows_per_second`（默认 5）行求和聚合为 1 秒（3 邻位 × 本端/对端 × 6 KPI：发送字节、发送包、接收字节、接收包、延迟、接收间隔），末尾不足 1 秒的余行不计入持续时长。另支持 `seconds`（无表头 36 列秒级）、`legacy`（含首行表头 36 列原频率）和 `legacy-seconds`（含首行表头 36 列秒级）。 |
| `history` | 与 `ns3` 同 7 类；每条存档预测为 1 个样本 | 仅支持 `--engine local`。按文件名识别真实类别，使用 `pickletools` 直接提取特定协议 3 双整型 DataFrame 的预测缓冲区，不执行 `pickle.load`。 |
| `pcie` | 3 类（`normal`, `fault_1`, `fault_2`）；每个 `.xlsx` 工作簿为 1 个样本 | 读取 `baddllperrors`、`badtlperrors`、`portreceivererrors`、`recoverydiagnosticserrors` 四列。离线规则检测 `recoverydiagnosticserrors` 连续 `65535`（≥2 次判 `fault_2`）及非饱和状态下的断崖降幅（≥100 判 `fault_1`）。 |
| `nb15` | 10 类 NetFlow 流量（`Benign` 及 9 类攻击）；每条测试流为 1 个样本 | 仅保留 10 个数值流特征（自动排除 IP、`Label`、`Attack`），按类别固定种子分层水库抽样。离线模式使用 `log1p` + 对角 GaussianNB 基线；LLM 模式仅发送测试特征。 |
| `fusd` | 6 类（`normal`, `impact`, `short_circuit`, `scale`, `drift`, `noise`）；每份 CSV 为 1 个样本 | 仅支持 `--engine llm`。需为含列名的已分段数值遥测 CSV，且不能包含 `label`、`fault`、`class`、`target`、`id` 等列。 |
| `demo` | 7 类合成网络信号 | 内置构造样本，用于环境验证与 CI 测试。 |

## 命令行参数与常用命令

### 参数列表

```text
python run.py [OPTIONS]
```

| 参数 | 可选值 / 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--task` | `all`, `ns3`, `history`, `nb15`, `pcie`, `fusd`, `demo` | `all` | 执行任务；`all` 自动运行可用任务并开启 `--export` |
| `--engine` | `local`, `llm` | `local` | 推理引擎：本地离线基线或在线大模型接口 |
| `--limit` | 非负整数 | `local` 为 `0`，`llm` 为 `1` | 各规模每类样本上限（`0` 为全量；NB15 本地 `0` 取 `nb15_test_per_class`；`history` 始终读完整文件） |
| `--scale` | `9to12`, `13to16`, `17to20` | 全部 | 限定 `ns3` / `history` 的节点规模 |
| `--label` | `normal`, `appdown`, `congest`, `malicious`, `nodedown`, `obstacle`, `out` | 全部 | 限定 `ns3` / `history` 的故障类别 |
| `--data` | 路径 | 无 | 覆盖单项任务的数据根目录（或 `nb15` 的 CSV 文件）；不可与 `all`/`demo` 同用，指定时默认不加载 `context` |
| `--context` | 路径 | 配置路径 | 指定拓扑与设备清单根目录（含 `fault_data_<scale>` 子目录） |
| `--logs` | 路径 | 无 | 附加节点日志根目录；日志摘录会拼入语义描述并在 `llm` 模式下发送 |
| `--layout` | `raw`, `seconds`, `legacy`, `legacy-seconds` | `raw` | NS-3 节点 CSV 的列与表头布局 |
| `--export` | 开关 | `false`（`all` 为 `true`） | 导出指令微调数据集 `all.json` 和 `instructions.jsonl` |
| `--variant` | `full`, `no-kg`, `no-symbol`, `net`, `ablation` | `full` | 仅 `--engine llm`。消融配置，`ablation` 对同批样本依次执行全部 4 种变体 |
| `--prompt` | `ensemble`, `zero-shot`, `general-info`, `expertise`, `self-heuristic` | `ensemble` | 仅 `--engine llm`。摘要提示策略，`ensemble` 生成 4 路候选并按中心性择优 |
| `--model` | 字符串 | `settings.json` 中的 `model` | 仅 `--engine llm`。覆盖请求模型名 |
| `--workers` | `1`–`32` | `6` | 文件并行读取线程数（不影响模型请求并发） |
| `--output` | 路径 | `./outputs` | 实验结果输出根目录 |

> **约束说明**：`--variant`（非 `full`）、`--prompt`（非 `ensemble`）、`--model` 以及 `--task fusd` 必须配合 `--engine llm`；`--task history` 仅支持 `--engine local`。

### 常用示例

```bash
# 1. 抽查 NS-3 各规模各类别第 1 例并导出指令数据
python run.py --task ns3 --limit 1 --export

# 2. 指定规模、类别与自定义数据/拓扑路径
python run.py --task ns3 --scale 13to16 --label appdown \
  --data data/fault_data_c --context data/context --export

# 3. 读取含表头的秒级 36 列 CSV
python run.py --task ns3 --data data/fault_data_c --layout legacy-seconds

# 4. 单独运行扩展数据集或历史复算
python run.py --task history
python run.py --task pcie
python run.py --task nb15 --limit 50
```
