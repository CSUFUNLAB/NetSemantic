# NetSemantic

将分散的网络故障实验整理成一个 Python 项目。支持从原始节点 CSV 开始，生成时序描述、拓扑符号、候选故障和诊断报告，导出指令数据，计算异常检测与多分类指标。每次运行写入单独的目录，不修改原始脚本和数据。

## Windows 一键运行

使用 GPT 模型诊断时，双击 **run_llm.bat**。核对窗口显示的服务地址和模型，按提示在本机输入 API Key 后按回车。首次运行按一个样本测试，可能产生费用。已设置 OPENAI_API_KEY 时会直接使用该环境变量。

仅运行本地基线和历史复算时，双击 **run.bat**。两种入口完成后都会打开 **outputs/index.html**。以下命令用于离线运行。

~~~powershell
python run.py
~~~

默认不调用在线模型，不需要密钥、GPU 或 Neo4j。当前机器已具备基本依赖。换电脑时建议使用 Python 3.11。Windows 脚本会优先使用项目内的 .venv，缺少 NumPy 或 openpyxl 时会尝试创建本地虚拟环境并从 Python 包源安装。手动安装可运行以下命令。

~~~powershell
python -m pip install -r requirements.txt
python run.py --task demo
python -m unittest discover -s tests -v
~~~

若没有任何外部数据，默认只运行七种合成信号自检，报告会标明来源。只复制本项目即可独立检查环境。数据、历史输出、模型、密钥和论文均不在源码包内。

## 默认会运行什么

| 任务 | 本地处理方式 | 统计单位 |
| --- | --- | --- |
| ns3 | 三种规模、七类故障状态，规则诊断和指令数据导出 | 同规模、同类别、同实验编号下的全部观测节点合成一个样本 |
| history | 读取原绘图脚本使用的 pkl 子目录，独立复算 | 每条存档预测 |
| pcie | 读取三个目录的 Excel 工作簿，检查恢复计数的突降与连续饱和 | 每个工作簿 |
| nb15 | 读取 NF-UNSW-NB15.csv，按类别固定种子抽样，计算 GaussianNB 基线 | 每条测试流，默认每类 100 条 |
| fusd | 需自行提供已分段、有标签的数值飞行记录并启用模型模式 | 每段记录 |

默认 all 处理本机可找到的数据，列出跳过的项目。显式指定单个任务时，若数据不存在会报错。**本地基线、历史复算和新模型推理分别统计。它们不保证复现论文表格中的数字。** 旧目录的部分图表直接使用常量，项目不把这些常量当成新测量值。

## 常用命令

~~~powershell
# 只抽查三种规模的七类网络，每组各取第一例，同时导出指令集
python run.py --task ns3 --limit 1 --export

# 只运行 13–16 节点组中的应用层中断实验
python run.py --task ns3 --scale 13to16 --label appdown --export

# 如果已有 36 列、按秒合并、带 pandas 表头的数据，使用相应布局
python run.py --task ns3 --data data/fault_data_c --layout legacy-seconds

# 独立运行历史复算、PCIe、流量基线
python run.py --task history
python run.py --task pcie
python run.py --task nb15 --limit 50
~~~

参数 --limit 对 NS-3 的每个规模和类别分别生效，按数值编号取前 N 个。0 表示全量，历史按整个文件复算，本地 NB15 的 0 使用配置文件的测试集大小。只需运行一次 all 即可生成合并指令数据。单任务加 --export 可获得相同格式。

## 使用模型

双击 **run_llm.bat** 只处理原主脚本对应的 13–16 节点组 appdown 的第一例。它会发送统计描述、规则、拓扑及设备摘要，默认包含 4 次摘要、1 次检查计划和 1 次诊断请求，可能产生费用。只有显式传入 --logs 时才会附加原日志片段。

没有配置环境变量时，在交互终端中输入密钥，屏幕不回显，程序不会将它写入文件。直接回车取消。非交互运行需提前设置 OPENAI_API_KEY。成功完成后可在网页顶部和 api_usage.json 看到调用尝试次数（含重试）、通过校验的响应数及缓存命中数。重复运行同一例可能全部命中缓存，不会再次请求模型。

~~~powershell
# 单样本，读取环境变量或提示隐藏输入
.\run_llm.bat

# 相同样本执行完整、去知识图谱、去符号、纯语义四种配置
python run.py --task ns3 --engine llm --scale 13to16 --label appdown --limit 1 --variant ablation

# 更换提示或模型，模型名可用 --model 指定
python run.py --task ns3 --engine llm --prompt expertise --limit 1
python run.py --task nb15 --engine llm --limit 1
python run.py --task pcie --engine llm --limit 1
python run.py --task fusd --engine llm --limit 1
~~~

模型接口使用 Chat Completions，默认模型名沿用原脚本的 gpt-4o。可用 OPENAI_BASE_URL 指定兼容服务的 API 根地址，支持 HTTPS 或本机 HTTP。请先核对服务地址和计费。不要把密钥写在代码、命令参数或配置文件里。先前写入旧脚本的密钥和数据库密码应在发布前更换。

模型模式默认每规模、每类别仅一例。不要随意将 --engine llm 与 --limit 0 合用，尤其 NB15 的全量请求可能超过百万次。成功响应按模型、端点和请求内容缓存于 outputs/.cache。中断后重跑同一命令会复用缓存。如需独立重采样，用 --output 指向新目录。无效响应、接口错误不会自动归为正常或替换成本地预测。

提示可选 ensemble、zero-shot、general-info、expertise、self-heuristic。用 --variant full、no-kg、no-symbol、net 可单独复核某种配置。论文的模型替换实验需要另行指定服务支持的模型名。

## 数据与配置

settings.json 记录窗口、阈值和候选路径，按顺序选取首个存在的路径。配置内的相对路径从本文件所在目录解析。命令行传入的相对路径从终端工作目录解析。settings.local.json 可覆盖同名配置项，paths 和 thresholds 按键合并。可在项目下自行放置如下数据。

~~~text
data/
  fault_data_c/
    fault_data_c9to12/normal/normal_1_0.csv
    fault_data_c13to16/appdown/appdown_1_0.csv
    fault_data_c17to20/out/out_1_0.csv
  context/
    fault_data_13to16/device.csv
    fault_data_13to16/topology/appdown/appdown_1.csv
    fault_data_13to16/log/appdown/appdown_1_0.csv
  pkl/appdown_fault_data_c13to16.pkl
  NF-UNSW-NB15.csv
  ali/normal/*.xlsx
  ali/fault/fault_1/*.xlsx
  ali/fault/fault_2/*.xlsx
  fusd/{normal,impact,short_circuit,scale,drift,noise}/*.csv
~~~

- 七类顺序为 normal、appdown、congest、malicious、nodedown、obstacle、out，编号 0–6。命令行 --data 选取指定任务的根目录，NB15 传入 CSV 文件。自定义数据集不会自动混用默认拓扑，可额外指定 --context data/context 和 --logs data/context。
- 原始 CSV 无表头，48 列中取第 6–41 列。每个邻位有本端、对端两组指标，顺序为发送字节、发送包、接收字节、接收包、延迟、最后接收间隔。沿用 2.py 的 5 行求和，每 5 行对应 1 秒，包括延迟和间隔。96 行得到 19 个完整秒，末尾 1 行不足一秒，不计入持续时间，在报告中记录数量。直接保留首行数值，和旧版将首行当成标题的边界不同。
- --layout raw 接受无表头的 48 或 36 列原频率数据。seconds 接受无表头的 36 列秒级数据。legacy、legacy-seconds 分别处理旧 pandas 导出含首行表头的 36 列原频率、秒级数据。目录也支持 fault_data_13to16/time/appdown 等布局。
- 原拓扑和设备生成代码包含随机过程。邻接矩阵维度可能超出目录所示节点规模，且邻位与实际邻居编号无对应表。程序保留矩阵作为背景并提示差异，缺失时仅标记观测节点。不会捏造邻居编号或将设备清单强制分配给节点。
- 历史适配器只解析原 pkl 子目录特定的双整数列 DataFrame 布局，不执行 pickle 反序列化。其 y_true 不能区分七类，沿用原绘图脚本从文件名识别类别。历史行号不是原始实验编号。旧 pkl.py 中存在随机改写预测的逻辑，本项目不执行它。
- PCIe 工作簿使用四项错误计数。离线规则将连续至少两次 65535 判为 fault_2，否则在峰值不是 65535 且最大单步降幅达到 100 时判为 fault_1。阈值是对旧提示的工程实现。数据中可能混有旧程序生成的样本。
- NB15 排除地址和标签，只保留十个数值流特征。按行做分层水库抽样，默认每类最多 5000 条训练记录、100 条测试记录，训练与测试行号不重合。基线对特征取 log1p 后采用独立高斯似然和训练先验。模型分支只发送测试特征，不用训练集。
- FUSD 接口接受有列名的数值 CSV，需预先对齐并按样本分段，文件中不应含标签、样本 ID 或泄漏类别的列。当前未提供完整数据和标注，不自动推测飞行日志的真实类别。

## 与论文和旧代码的对应

| 原步骤 | 新实现 |
| --- | --- |
| 1.py、2.py、3.生成数据.py 和按编号合并 | sources.py 读取节点、聚合，并按自然数排序 |
| timetotext.py、论文 IV-A | diagnosis.py 输出均值、极值与时刻、标准差、连续异常区间、双窗口均值与趋势 |
| topologytosymbol.py、device.py、netinfo.py | 按实验读取邻接矩阵、设备范围，按可配置阈值生成符号与判定 |
| 知识图谱.py、nkg.py 和 nkg1.py | 根据专家规则构建“指标、故障、原因、检查项”关系，每个样本单独检索，避免跨样本污染 |
| netsemitic-to-result.py、论文 IV-C | model.py 汇总候选文本，筛选、生成检查计划、给出结构化诊断 |
| 5–8 号合并与转换脚本 | experiments.py 一次生成 JSON 和 JSONL，不在推理输入中附带真实类别 |
| picture/ 下的指标和混淆矩阵 | evaluation.py 和 report.py 从本次预测重新计算并输出报告 |

本地规则取自 netinfo.py、device.py 和故障提示。冲突时优先采用均值 5000、峰值 10000、平均延迟 1500、接收间隔 10000 的一组阈值。流量下降比例、间隔上升比例与短长窗口是可调实现选择。多项命中时按异常高流量、拥塞、应用中断、节点失联、部分链路失联、无线受阻依次判定。未命中时归入 normal。规则模式使用 KPI 判定，拓扑和设备信息保存在证据中，供模型模式使用。

论文没有随脚本提供完整的原始知识库、模型采样记录、动态更新及实体对齐程序，也未提供所有对比模型的训练流程。当前项目实现按样本检索的本地图谱和可选模型推理，不能声称完整复现论文的动态知识图谱、全部对比实验或原始分数。未配置额外组件时，候选摘要按字符二元组余弦中心性筛选，图谱按规则匹配检索，数值约束直接求值。

如需启用 Sentence-BERT、Word2Vec 和 Z3，请在 Python 3.11 独立环境中安装 requirements-paper.txt 的依赖，准备本地模型，在 settings.local.json 填入类似配置。嵌入模型和词表需与输入语言匹配。

~~~json
{
  "sbert_path": "models/sentence-bert",
  "word2vec_path": "models/vectors.txt",
  "use_z3": true
}
~~~

SBERT 使用本地 SentenceTransformer 模型，Word2Vec 使用带词表大小和维度头的文本格式。Z3 检查已计算的数值条件。模型或依赖缺失时会明确报错。

## 查看结果

每次运行创建 outputs/时间戳/，输出根目录的 index.html 是最近一次完成的报告。建议将 --output 指向专用目录。每个任务分别保存下列文件。

| 文件 | 用途 |
| --- | --- |
| index.html | 浏览器查看分组指标、混淆矩阵和诊断示例 |
| run.json、warnings.json | 复查参数、数据路径和异常提示 |
| all.json、instructions.jsonl | 相同指令数据的数组版与逐行版，output 是监督标签 |
| predictions.csv | 样本编号、真实类别、预测类别及是否正确 |
| reports.jsonl、example.json | 逐例证据、候选项和诊断，历史复算没有诊断文本 |
| metrics.csv、metrics.json | 总体、分组、逐类指标和混淆矩阵原始计数 |
| nb15/split.json | 流量数据各类可用、训练和测试数量 |

准确率为全部样本中预测正确的比例。异常检测将所有故障合为正类。多分类按一对其余计算各类精确率、召回率、漏报率和误报率，再求宏平均。分母为零时写 null 或空值，宏平均忽略未定义项。CSV 和 JSON 中比率为 0–1，网页按百分比显示。

如需发布到 GitHub，请只提交这一项目目录内的源码、依赖清单、配置模板、测试和文档。默认忽略原始数据、输出、缓存和本地设置。
