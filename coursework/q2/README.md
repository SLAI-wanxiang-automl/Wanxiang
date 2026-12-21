# 第二题：不同天气条件下的光伏预测误差比较

负责人：2453743 周昕毅

## 研究问题

在相同的数据划分和滚动预测窗口下，天气预报变化程度是否会影响不同预测方法的误差？加入 NWP 预报特征的模型在天气变化较明显的窗口中是否更有优势？

本实验比较三种方法：

- `SeasonalNaive`：直接使用前一天同一时刻的功率，是日周期基线。
- `AutoRidge`：仅使用历史功率滞后项，由训练集内部搜索 Ridge 参数。
- `DirectRidgeNWP`：使用历史功率、实测气象和未来 NWP，分别拟合 96 个预测步长，并在训练集内部选择滞后阶数和正则化系数。

三种方法使用完全相同的 60%/20%/20% 时间顺序划分、96 步预测窗口、96 步滚动间隔及 MAE、RMSE 指标。验证集只用于方法排名，测试集只用于最终结果和场景分析。

## 场景划分

场景只使用预测时已知的 `nwp_globalirrad`，不使用预测日真实功率或实测天气。

对每个滚动窗口，先计算 NWP 总辐照度与五点中心滑动均值的平均绝对偏差，再除以该窗口的辐照度峰值，得到无量纲波动分数。阈值只根据验证窗口的波动分数中位数确定，测试窗口不高于该阈值的记为 `stable`，高于该阈值的记为 `variable`。测试期的场景划分不读取真实功率，也不会根据测试期分布重新调整阈值。

## 运行方法

在 `packages/energy-expert` 目录中执行：

```bash
uv sync --locked --group dev
uv run python ../../coursework/q2/run_experiment.py \
  dataset/PVOD/station00.csv \
  --output ../../coursework/q2/results
```

本次结果在 Python 3.10.6 下按 `uv.lock` 中对应的关键依赖版本重跑，实际版本为：

| 包 | 版本 |
| --- | --- |
| numpy | 1.26.4 |
| pandas | 2.1.4 |
| matplotlib | 3.10.6 |
| scipy | 1.15.3 |
| scikit-learn | 1.6.1 |
| statsforecast | 2.0.2 |
| mlforecast | 1.0.2 |
| optuna | 4.5.0 |

这些版本也记录在 `results/run_metadata.json` 中。锁版本重跑后的误差结果与原结果一致。

本机若使用普通虚拟环境，也可以在安装项目及脚本所需依赖后执行同一条 Python 命令。完整参数如下：

```text
--h 96
--step 96
--season-length 96
--num-samples 3
--inner-min-history 7000
```

其中 `inner-min-history=7000` 表示训练集内部先保留 7000 个连续观测作为初始拟合历史，再用其后的完整日窗口做统一调参。它不会改变外层训练、验证和测试的 60%/20%/20% 划分。

## 输出文件

- `validation_ranking.csv`：三种方法的验证集排名。
- `test_overall.csv`：测试集总体 MAE 和 RMSE。
- `scenario_metrics.csv`：稳定和变化天气下的分方法误差。
- `weather_scenarios.csv`：每个测试窗口的波动分数和场景标签。
- `window_metrics.csv`：逐窗口误差，便于复核典型日期。
- `robustness_checks.csv`：逐窗口配对置换检验和 10% 双侧缩尾结果。
- `highest_error_window.csv`：三种方法在典型高误差窗口的逐点预测。
- `highest_error_window.png`：典型窗口功率曲线和 NWP 总辐照度。
- `run_metadata.json`：代码版本、数据范围、参数、环境版本和场景阈值。

## 复核要点

1. 三种方法的验证和测试窗口必须一致。
2. 场景标签只能由 NWP 预报计算，不能读取预测日实测气象或功率。
3. 结论只适用于当前单场站和当前测试时段，不能直接外推到其他场站或季节。
