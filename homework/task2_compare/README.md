# Task 2：SeasonalNaive、AutoRidge 与 NWP–SVR

## 文件结构

```text
task2_compare/
├── run_task2_nwp_svr.py     # 三模型实验入口
├── analyze_task2.py         # 场景分析入口
├── task2_config.py          # 路径、参数、模型名和文献
├── task2_data.py            # 复用原仓库的数据加载与清洗
├── task2_features.py        # SVR特征、缺失值处理与标准化
├── task2_svr.py             # SVR训练内选参及冻结预测
├── task2_models.py          # 三种模型的构建
├── task2_reporting.py       # 实验结果保存
├── task2_scenarios.py       # NWP变化场景划分
├── task2_metrics.py         # 带浮点容差的负功率统计
├── task2_plots.py           # 大误差案例绘图
├── outputs_nwp_svr/         # 正式实验结果与逐点预测
├── analysis_nwp_svr/        # 正式场景统计与案例图
├── task2_report.md          # 第二题报告
├── requirements-task2.txt   # 关键依赖固定版本
├── environment.txt         # 实际环境依赖记录
└── base_commit.txt          # 原仓库基础版本
```

数据位于仓库已有的 `packages/energy-expert/dataset/PVOD/station00.csv`，不重复复制。

## 环境

使用 Python 3.10。在本目录安装原项目及关键依赖：

```bat
python -m pip install -e ../../packages/energy-expert -r requirements-task2.txt
```

`requirements-task2.txt`固定关键运行包版本，不是完整传递依赖锁文件。`environment.txt`保留本次实际环境记录，其中的本机editable项目路径不适合作为跨机器安装路径直接复用。

## 复现实验

在本目录执行：

```bat
python run_task2_nwp_svr.py --output outputs_nwp_svr_reproduction
python analyze_task2.py --input outputs_nwp_svr_reproduction/test_comparison_forecasts.csv --output analysis_nwp_svr_reproduction
```

默认训练输出目录为 `outputs_nwp_svr`，其中已经保存正式结果；训练入口拒绝覆盖非空目录，因此复现命令使用新的目录。若只需重新分析现有预测，不必训练：

```bat
python analyze_task2.py --input outputs_nwp_svr/test_comparison_forecasts.csv --output analysis_nwp_svr_reproduction
```

所有相对路径以当前终端目录为准，入口会自行定位原仓库源码，不需要手动设置 `PYTHONPATH`。

## 实验设置

- 原仓库清洗，60%/20%/20%按时间切分；每次预测96点、起点推进96点；训练内选参，验证排名，测试报告。
- SeasonalNaive和AutoRidge沿用原有实现，只使用历史功率。AutoRidge原生搜索3次。
- NWP–SVR使用总/直接辐照度、温度和湿度预报，以及目标时刻的日内sin/cos编码，不使用未来实测气象。
- SVR固定6组候选：C为1、10、100；gamma为scale、0.1；epsilon为标准化目标单位的0.05。每组使用相同的91个训练内滚动窗口。
- 每次SVR拟合最多使用该起点以前最近2688点（28天），各次缺失值处理和输入/目标标准化仅在相应训练子集拟合。验证、测试区间内模型冻结，不在预测日更新。
- `--num-samples`只控制AutoRidge试验次数；SVR候选在 `task2_config.py` 中固定。
- Python/NumPy种子42；原生AutoRidge使用本机库默认采样器，SVR使用确定的网格。
- 方案间的输入、训练样本上限和搜索预算不同，不能把结果差异只归因于算法。按作业示例假定NWP在起点已可用，CSV未提供预报发布时间信息供独立审核。

## 正式结果

| 方法 | 测试MAE | 测试RMSE |
| --- | ---: | ---: |
| SeasonalNaive | 0.372719 | 0.775818 |
| AutoRidge | 0.350358 | 0.697265 |
| NWP–SVR | 0.259999 | 0.504516 |

每模型32个完整测试窗口、3072点。指标沿用源功率单位，不标作容量归一化百分比。完整方法、场景表、案例解释和文献见 `task2_report.md`。

## 场景与负功率统计

主场景按相邻96点窗口的预报总辐照度变化划分：

```text
change = sum(abs(next96_nwp - previous96_nwp)) / max(sum(abs(previous96_nwp)), 1)
```

阈值只由训练区间97个窗口的中位数确定，为0.07718307468499574。测试中预报变化较小12个窗口，较大20个；它们不是晴/阴标签。实测气象仅用于案例的事后诊断。

实质性负预测定义为 `y_pred < -1e-10`，原始 `<0` 及容差内负值另列。Ridge原635个极小负值均在容差内，实质性负值为0；SVR实质性负值498个。该统计规则不截断预测，不改变MAE/RMSE。

`analysis_nwp_svr` 中保留场景表、训练阈值、窗口分类、逐窗口误差、案例预测与气象数据及图片。正式原始预测和指标保持原状。