# 第一题：Agentic Workflow 工作流复现

负责人：陆亦帆（学号：2353549）。

小组账号：`xiong504`；小组仓库：https://github.com/xiong504/Wanxiang
所属分支：`1-q1-workflow-reproduction`。

## 实验目标

使用路线 B（`packages/energy-expert`）及其自带的 `station00.csv`，复现 SeasonalNaive 和 AutoRidge 的滚动评测，说明训练内调参、验证选型和测试评估的关系，保存验证排名、测试误差及一个测试窗口的功率对比图。

本目录位于仓库根目录下的 `coursework/q1/`，与第二、三题并列，参照第二题的 `README.md`、`REPORT.md`、`run_experiment.py`、`results/` 组织方式。完整报告见 [REPORT.md](REPORT.md)，排版版见 [REPORT.pdf](report/REPORT.pdf)。

## 实验设置

- 官方原始代码版本：`065315cc5542dcdc6963332a47c5f21e691dbae8`；使用原有模型、数据清洗和评测流程。
- 清洗后 15,802 点，2018-12-31 01:30 至 2019-06-13 15:45，15 分钟采样。
- 按时间 60%/20%/20% 划分，预测长度与步长均为 96；验证、测试各 32 窗，每种方法各 3,072 个测试点。
- AutoRidge 仅使用历史功率，搜索 3 次，训练内自动生成 91 个滚动窗口；验证排名指标为 MAE，`top-k=2`。
- 测试前使用固定配置在训练与验证历史上重新拟合，阶段内权重冻结，允许后续起点读取已经发生的历史功率。
- 沿用官方默认，不额外截断负预测值。第二题设置 `min_train_size=7000`、`bounds=(0,None)`，与本题的内层调参与后处理有所不同；本目录不改变第二题。
- 搜索种子 0（MLForecast 默认），绘图种子 42，`PYTHONHASHSEED=0`，数值计算线程数 1。

## 运行方法

在小组仓库根目录执行；推荐 Python 3.11。首次安装可新建虚拟环境，下面为 Windows PowerShell 命令：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r coursework/q1/requirements.txt
.\.venv\Scripts\python.exe coursework/q1/run_experiment.py
```

已安装项目依赖的环境可直接执行：

```bash
python coursework/q1/run_experiment.py
```

脚本通过自身路径定位 `packages/energy-expert`，由 `coursework/q1/` 向上两级定位仓库根目录，不要求配置 LLM API；它调用未修改的官方 `pvod_models_pipeline.py`，之后自动运行本题的结果核验。完整官方命令见报告与 `results/environment.json`。

自定义输入文件、输出目录，以及独立复核：

```bash
python coursework/q1/run_experiment.py packages/energy-expert/dataset/PVOD/station00.csv --output coursework/q1/results
python coursework/q1/check_results.py --output coursework/q1/results
```

本题依赖清单是实际运行的精确版本集合，采用最小安装方式，并非完整 `uv sync --locked --group dev` 环境。没有修改项目包代码。

## 当前结果

| 验证排名 | 方法 | 验证 MAE | 验证 RMSE | 测试 MAE | 测试 RMSE |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | AutoRidge | 0.499290 | 0.961381 | 0.350358 | 0.697265 |
| 2 | SeasonalNaive | 0.508167 | 1.031854 | 0.372719 | 0.775818 |

AutoRidge 测试 MAE 相对 SeasonalNaive 降低约 6.00%，RMSE 降低约 10.13%。误差保留原始功率单位；数据未明确装机容量与时区，不将误差解释为 MW 或容量归一化百分比。

## 输出文件

| 文件 | 内容 |
| --- | --- |
| `validation_ranking.csv` | 按验证 MAE 排名，与第二题命名一致 |
| `test_overall.csv` | 两种指定方法的总体测试误差 |
| `run_metadata.json` | 小组仓库、原始源版本、数据、窗口、参数、环境和种子 |
| `q1_metrics.csv` | 两种方法的验证与测试指标合并表 |
| `q1_power_comparison.png`、`q1_plot_data.csv` | 一个固定抽样测试窗口的功率图与逐点数据 |
| `selection.json`、`run.log` | 最优参数、调参得分及官方运行原始日志 |
| `validation_*.csv`、`test_comparison_forecasts.csv` | 逐点预测，可复算汇总误差 |
| `verification.json` | 共同真值、窗口长度、预测时序及复算指标的检查结果 |
| `environment.json` | 完整命令、数据 SHA-256、关键包版本与种子 |

## 重新生成报告

结果已附在目录中，阅读报告无需重跑。若要重新生成 PDF，另需报告绘制依赖和 Windows 微软雅黑字体：

```bash
python -m pip install -r coursework/q1/requirements-report.txt
python coursework/q1/build_report.py
```

生成器读取本目录已保存的结果，写入 `coursework/q1/REPORT.md`、`coursework/q1/report/REPORT.pdf` 及图表，不会再次训练模型。第一题负责人为陆亦帆（2353549）。

版本追溯：`source_commit`（兼容字段 `commit`、`git_commit`）标识被复现的官方基线；`q1_commit` 标识运行时的第一题代码提交。`q1_code_worktree_dirty` 和 `q1_code_sha256` 记录代码是否存在未提交修改及脚本/依赖文件哈希，结果文件在运行后另行提交。

本实验按 `coursework/q1/requirements.txt` 锁定版本复现，未使用 `uv.lock`。结论限定于所记录的依赖版本；与 Q2 比较时保留依赖、训练窗口和截断设置的差异，不假定跨环境数值完全等价。
