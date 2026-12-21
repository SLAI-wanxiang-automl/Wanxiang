"""Build the first-question report as matching Markdown and a paginated PDF."""
from pathlib import Path
import csv
import json
import re
from html import escape

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.font_manager import FontProperties
import pandas as pd

from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPORT = HERE / 'report'
FIGURES = REPORT / 'figures'
REPOSITORY_LAYOUT = (ROOT / 'packages/energy-expert').is_dir()
PDF_DIR = REPORT if REPOSITORY_LAYOUT else ROOT / 'output/pdf'
TITLE = '随机过程期末作业_第一题实验报告'
for folder in (REPORT, FIGURES, PDF_DIR):
    folder.mkdir(parents=True, exist_ok=True)

pdfmetrics.registerFont(TTFont('CN', r'C:\Windows\Fonts\msyh.ttc'))
pdfmetrics.registerFont(TTFont('CNBold', r'C:\Windows\Fonts\msyhbd.ttc'))
pdfmetrics.registerFontFamily('CN', normal='CN', bold='CNBold', italic='CN', boldItalic='CNBold')
font = FontProperties(fname=r'C:\Windows\Fonts\msyh.ttc')
plt.rcParams.update({'font.family': font.get_name(), 'axes.unicode_minus': False})

metrics = pd.read_csv(HERE / 'results/q1_metrics.csv').set_index('model')
selection = json.loads((HERE / 'results/selection.json').read_text(encoding='utf-8'))
environment = json.loads((HERE / 'results/environment.json').read_text(encoding='utf-8'))
window = pd.read_csv(HERE / 'results/q1_plot_data.csv', parse_dates=['ds', 'origin'])
improve_mae = 100 * (1 - metrics.loc['AutoRidge', 'test_mae'] / metrics.loc['SeasonalNaive', 'test_mae'])
improve_rmse = 100 * (1 - metrics.loc['AutoRidge', 'test_rmse'] / metrics.loc['SeasonalNaive', 'test_rmse'])

# Plot directly from saved numeric results, preserving the dataset's time labels.
fig, ax = plt.subplots(figsize=(10.6, 4.1), layout='constrained')
observed = window[window.model == 'SeasonalNaive'].sort_values('ds')
ax.plot(observed.ds, observed.y, color='#161616', lw=2, label='实测功率')
for model, color, style in [('SeasonalNaive', '#B46A18', '--'), ('AutoRidge', '#24699E', '-')]:
    group = window[window.model == model].sort_values('ds')
    ax.plot(group.ds, group.y_pred, color=color, linestyle=style, lw=1.7, label=model)
ax.set_ylabel('功率（数据原始单位）', fontproperties=font)
ax.set_xlabel('数据原始时间', fontproperties=font)
ax.xaxis.set_major_locator(mdates.HourLocator(interval=4))
ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d\n%H:%M'))
ax.legend(prop=font, ncol=3, frameon=False, loc='upper right')
ax.grid(alpha=.18)
ax.spines[['top', 'right']].set_visible(False)
chart = FIGURES / 'power_comparison.png'
fig.savefig(chart, dpi=200)
plt.close(fig)

pages = []
def page():
    blocks = []
    pages.append(blocks)
    return blocks
def add(blocks, kind, value, **kwargs):
    blocks.append(dict(kind=kind, value=value, **kwargs))
def para(blocks, text): add(blocks, 'p', text)
def heading(blocks, text): add(blocks, 'h', text)
def sub(blocks, text): add(blocks, 'sub', text)
def table(blocks, headers, rows, widths): add(blocks, 'table', rows, headers=headers, widths=widths)
def eq(blocks, expression): add(blocks, 'eq', expression)

p = page()
add(p, 'title', '《随机过程》期末作业实验报告')
add(p, 'subtitle', '第一题：Agentic Workflow 复现')
para(p, '**实验对象：** PVOD station00；SeasonalNaive 与 AutoRidge。')
para(p, '**小组信息：** GitHub 账号 xiong504；小组 Fork 仓库 https://github.com/xiong504/Wanxiang；第一题分支 1-q1-workflow-reproduction。第一题负责人：陆亦帆，学号 2353549。')
heading(p, '一、实验目的与问题描述')
para(p, '光伏功率随时间变化，可将固定间隔记录的功率序列视为离散时间随机过程的一条样本路径。本实验依据明月·万象项目路线 B，复现历史功率驱动的滚动预测流程，比较季节性朴素预测与自动调参岭回归，重点核对预测信息边界、训练内调参、验证选型与测试评估之间的关系。')
para(p, '设 Y(t) 为第 t 个采样点的功率，采样间隔为 15 分钟。在预测起点 t 一次性给出未来 96 点预测，即未来 24 小时的功率曲线。每次预测结束后，起点向前移动 96 点。本题复现的是连续 24 小时窗口，窗口不必从零点开始。')
heading(p, '二、数据处理与可用信息')
sub(p, '1. 数据来源与清洗')
para(p, '使用指定项目自带的 station00.csv [1]。原始数据共 28,896 行，覆盖 2018-08-15 16:00 至 2019-06-13 15:45，存在 1 个重复时间戳和 2 处缺口。沿用官方 load_station()：按时间排序、重复时间戳保留第一条、截取最后一个缺口之后的连续区间，不插值、不补造功率值。')
para(p, '清洗后保留 15,802 点，覆盖 2018-12-31 01:30 至 2019-06-13 15:45。date_time 映射为 ds，power 映射为 y，场站标识为 PVOD。数据未提供可核实的功率单位、时区与装机容量，因此保留原始单位和时间，不将误差标为 MW，也不计算容量归一化误差。')
table(p, ['区间', '开始时间', '结束时间', '点数'], [
    ['训练集', '2018-12-31 01:30', '2019-04-08 19:30', '9,481'],
    ['验证集', '2019-04-08 19:45', '2019-05-11 17:30', '3,160'],
    ['测试集', '2019-05-11 17:45', '2019-06-13 15:45', '3,161'],
], [54, 159, 159, 55])
sub(p, '2. 信息边界')
para(p, '预测时可使用起点及以前的实测功率、历史气象，以及起点时已发布并可获得的未来气象预报；预测窗口内的真实功率与实测气象仅供事后评分。文件中的 lmd_* 表示实测气象，nwp_* 表示气象预报。本次两种模型的官方适配器都只读取历史功率，未使用这些气象协变量。')

p = page()
heading(p, '三、预测方法与滚动评测流程')
sub(p, '1. SeasonalNaive：季节性朴素基线')
para(p, '取日周期 s=96，将前一天相同位置的实测功率直接用作预测。对未来第 ℓ 点（1≤ℓ≤96），预测为：')
eq(p, r'\widehat{Y}_{t+\ell\mid t}=Y_{t+\ell-96},\qquad \ell=1,\ldots,96.')
para(p, '该方法无需搜索超参数，能够保留上一日的功率轮廓。其有效性依赖相邻日期的形态具有延续性；当功率轮廓或峰值发生变化时，复制上一日可能产生系统偏差。')
sub(p, '2. AutoRidge：训练内自动选择岭回归配置')
para(p, 'AutoRidge 通过 MLForecast 原生搜索选择岭回归参数及目标变换、滞后特征配置。岭回归在变换后的目标 z 与特征 x 上最小化平方误差和正则项：')
eq(p, r'\widehat{\beta}=\arg\min_{\beta}\left\{\sum_i(z_i-x_i^{\mathsf{T}}\beta)^2+\alpha\|\beta\|_2^2\right\}.')
para(p, '正则项约束回归系数，α 越大惩罚越强。本次搜索仅使用训练段，通过 91 个内层滚动窗口的 MAE 比较 3 组候选配置。num_samples=3 指搜索试验数，并非内层窗口数。context=672 表示适配器的预测上下文长度；拟合默认使用该阶段开始前的完整可用历史。')
sub(p, '3. 三阶段流程及信息使用')
table(p, ['阶段', '执行内容', '允许使用的信息'], [
    ['训练内调参', '3 次原生搜索；91 个滚动窗口；内层逐窗重新拟合', '只使用训练段；每窗预测只能见到该起点之前的数据'],
    ['验证集选型', '配置固定；阶段开始时用训练集拟合；按验证 MAE 排名', '滚动更新已发生的功率输入；阶段内权重冻结'],
    ['测试集评估', 'top-k=2；固定配置在训练＋验证历史上重新拟合一次', '测试前固定选择；测试阶段更新历史输入，权重冻结'],
], [66, 179, 182])
para(p, '自动计算内层窗口数：训练长度为 9,481 点，初始训练长度至少为 672 点，预测长度和步长均为 96 点，可形成 floor((9481−672−96)/96)+1=91 个完整内层窗口。验证与测试各形成 32 个窗口、3,072 个评分点；末尾不足完整窗口的 88 点和 89 点分别舍弃。')
para(p, '后续起点可以使用此前已经发生的验证或测试期功率更新滞后输入，这是滚动预测的信息条件；模型不会在当前 96 点预测过程中逐点读取真实功率。测试前重新拟合与阶段内权重冻结是两个不同操作，不能将“冻结”理解为全流程从不重新训练。')
sub(p, '4. 评价指标')
eq(p, r'\mathrm{MAE}=\frac{1}{N}\sum_{i=1}^{N}|y_i-\widehat{y}_i|,\qquad \mathrm{RMSE}=\sqrt{\frac{1}{N}\sum_{i=1}^{N}(y_i-\widehat{y}_i)^2}.')
para(p, 'MAE 是主要选择指标，RMSE 用于观察较大偏差的影响。两者在相同预测点上计算，数值越低越好，单位与原始功率一致；评分包含窗口内的全部采样点。')

p = page()
heading(p, '四、运行环境、参数与复现记录')
sub(p, '1. 代码版本与依赖')
para(p, '使用官方路线 B 的 packages/energy-expert/examples/pvod_models_pipeline.py，保持其模型实现和评测程序不变。官方源版本为：')
add(p, 'code', environment['source_commit'])
table(p, ['项目', '本次实际配置', '项目', '版本'], [
    ['Python', '3.11.9', 'matplotlib', '3.10.5'],
    ['numpy', '1.26.2', 'pandas', '2.3.1'],
    ['scikit-learn', '1.7.1', 'scipy', '1.15.3'],
    ['statsforecast', '2.0.3', 'mlforecast', '1.0.2'],
    ['optuna', '4.5.0', 'utilsforecast', '0.2.15'],
], [87, 145, 104, 91])
para(p, '运行于 Windows CPU，Python 3.11 虚拟环境，单线程。按 coursework/q1/requirements.txt 锁定版本复现，未使用 uv.lock。结论限定于本次依赖环境；与 Q2 比较时保留依赖及评测设置差异，未验证跨版本数值等价。不需要 LLM API。')
para(p, f'本次 Q1 代码提交：{environment["q1_commit"][:12]}；代码工作树未提交修改：{environment["q1_code_worktree_dirty"]}。完整提交号与代码哈希见 results/environment.json；结果在运行后提交。')
sub(p, '2. 官方运行命令与随机性控制')
para(p, '工作目录为 Wanxiang/packages/energy-expert；PYTHONPATH 指向该目录。官方运行命令如下，输出目录可改为本机绝对路径：')
add(p, 'code', 'python examples/pvod_models_pipeline.py dataset/PVOD/station00.csv `\n  --models SeasonalNaive AutoRidge --h 96 --step 96 --context 672 `\n  --season-length 96 --num-samples 3 --top-k 2 `\n  --plot --plot-windows 1 --plot-seed 42 --plot-context 96 `\n  --output <作业目录>/coursework/q1/results')
para(p, '命令按 PowerShell 续行展示；由 coursework/q1/run_experiment.py 调用并自动核验，日志写入 run.log。沿用 MLForecast 1.0.2 默认 TPESampler(seed=0)，绘图 seed=42，PYTHONHASHSEED=0，OMP、MKL 和 OpenBLAS 线程均设为 1。')
sub(p, '3. 搜索记录及最优配置')
table(p, ['试验编号（从 0 开始）', '训练内滚动 MAE', '是否采用'], [
    ['0', '0.2238749544', '否'], ['1', 'inf（无效得分）', '否'], ['2', '0.2136698768', '是'],
], [154, 155, 118])
para(p, '最优配置：alpha=4.562047171833269，fit_intercept=False，lags=[96]；目标依次经过 Differences([1,96]) 与 LocalStandardScaler()，未附加日历特征或滞后变换。变换细节由日志配置索引及 MLForecast 1.0.2 搜索空间核对。保留了返回 inf 的试验记录，最终选择以有限训练内误差为依据；训练内得分与验证、测试误差来自不同时间段，不作同样本比较。')

p = page()
heading(p, '五、实验结果与功率对比')
sub(p, '1. 验证集排名与测试误差')
rows = []
for model in ['AutoRidge', 'SeasonalNaive']:
    m = metrics.loc[model]
    rows.append([model, str(int(m.validation_rank)), f'{m.validation_mae:.6f}', f'{m.validation_rmse:.6f}', f'{m.test_mae:.6f}', f'{m.test_rmse:.6f}'])
table(p, ['方法', '验证排名', '验证 MAE', '验证 RMSE', '测试 MAE', '测试 RMSE'], rows, [102, 54, 66, 72, 66, 67])
para(p, f'AutoRidge 按验证 MAE 排名第一，测试集 MAE 相对 SeasonalNaive 降低 {improve_mae:.2f}%，RMSE 降低 {improve_rmse:.2f}%。top-k=2 使两种方法均被测试，第一名由验证集决定，没有利用测试误差重新选型。官方同时输出集成结果，本题仅报告指定的两种方法。')
sub(p, '2. 一个测试窗口的实测与预测曲线')
para(p, '使用随机种子 42 从共同测试窗口中选取一窗，预测起点为 2019-05-13 17:30，预测区间为 2019-05-13 17:45 至 2019-05-14 17:30，共 96 点。保持数据原始时间，未推断其时区。')
add(p, 'figure', chart, caption='图 1  一个测试窗口内的实测功率、SeasonalNaive 与 AutoRidge 预测功率')
wm = window.groupby('model').absolute_error.mean()
para(p, f'图 1 中，SeasonalNaive 复制的上一日曲线在较高功率时段明显高于实测值；AutoRidge 部分减小了峰值附近的偏差，但在功率下降阶段仍有高估。该窗口 MAE 分别为 AutoRidge {wm["AutoRidge"]:.6f}、SeasonalNaive {wm["SeasonalNaive"]:.6f}。这是单窗口现象，不能代替上表的整体测试评价，也不能仅凭曲线确定天气成因。')
sub(p, '3. 核验与结果边界')
para(p, '已核验两种方法的测试时间戳与真实功率一致，每个窗口均有 96 个有限预测值，预测目标严格晚于起点；从保存的逐点预测重新计算验证 MAE、测试 MAE 和 RMSE，与官方汇总一致。详细记录保存在 verification.json。')
para(p, '本实验只涉及单场站、一次时间划分和 3 次搜索预算，未做显著性检验。验证误差高于测试误差可能与两个时段的功率变化特征不同有关，现有实验不能确认具体原因。两种方法均未使用气象预报，因此也不能据此判断气象输入的增益或对突变天气的适应性。')

p = page()
heading(p, '六、知识点总结与课程关联')
para(p, '本实验将每 15 分钟记录一次的光伏功率视为离散时间随机过程的一条样本路径。相邻功率与相隔一天的功率往往存在时间依赖，因此样本不能简单视为独立同分布；按时间划分数据并滚动评测，更符合根据过去预测未来的实际条件。SeasonalNaive 利用日周期延续性，AutoRidge 则用滞后特征学习功率变化。模型只使用预测起点已经获得的信息，体现了随机过程中过去信息与未来随机量的区别。若以平方误差为目标，条件均值是理想预测量；若以绝对误差为目标，则对应条件中位数。本实验用 MAE 选型、用 RMSE 辅助观察较大偏差，但模型拟合本身仍采用带正则项的平方损失。功率受到季节、天气等因素影响，不能仅凭一条序列就假定严格平稳，也不能将季节性等同于平稳性。训练内调参、验证选择和独立测试的分工，使预测规则的确定与最终表现评价相互区分。')
heading(p, '七、结论与材料说明')
para(p, f'本次完成了指定 station00.csv 上 SeasonalNaive 与 AutoRidge 的滚动评测复现。AutoRidge 在验证集排名第一，在 32 个测试窗口上的 MAE 为 {metrics.loc["AutoRidge", "test_mae"]:.6f}，相对 SeasonalNaive 降低约 {improve_mae:.2f}%。结果表明，当前数据划分下，经过训练内搜索的滞后岭回归优于直接复制上一日的基线；结论限定于本次实验设置。')
table(p, ['材料', '位置与用途'], [
    ['本题实验入口', 'coursework/q1/run_experiment.py：调用官方示例并自动核验、保存证据'],
    ['核验程序', 'coursework/q1/check_results.py：复算指标、核对窗口并作图'],
    ['运行说明与依赖', 'coursework/q1/README.md；coursework/q1/requirements.txt'],
    ['指标与逐点预测', 'coursework/q1/results/q1_metrics.csv；validation_*.csv；test_comparison_forecasts.csv'],
    ['调参与环境证据', 'coursework/q1/results/selection.json、environment.json、run.log'],
    ['报告与绘图数据', 'coursework/q1/report/；coursework/q1/results/q1_plot_data.csv'],
], [108, 319])
para(p, '在小组仓库根目录执行 python coursework/q1/run_experiment.py 即可复现实验并自动核验；脚本不依赖终端当前目录推断仓库位置。新机器需先按 README 安装依赖。报告可由 python coursework/q1/build_report.py 重新生成，生成器另需 reportlab 与中文字体。')
para(p, '**本部分工作记录：** 数据质量核对，官方评测流程复现，运行配置与调参结果记录，指标核验、图表绘制及第一题报告整理。第一题沿用官方默认的 91 个内层窗口、不附加非负截断；第二题采用初始历史 7000 点和非负截断，比较两题结果时应保留此设置差异。第一题负责人：陆亦帆（2353549）。')
heading(p, '参考资料')
para(p, '[1] SLAI-wanxiang-automl 项目团队. 明月·万象 Wanxiang [软件]. 提交版本 065315cc5542dcdc6963332a47c5f21e691dbae8. https://github.com/SLAI-wanxiang-automl/Wanxiang. 本文复用其数据加载、模型适配器和滚动评测实现。')
para(p, '[2] 本次复现实验原始记录. coursework/q1/results/run.log、selection.json、environment.json 及逐点预测 CSV. 运行日期：2026-12-21。')
para(p, '[3] 《随机过程期末作业》课程说明，第一题“复现 Agentic Workflow”。本报告范围与评价要求据此确定。')

# The same content blocks generate both deliverables.
styles = {
    'p': ParagraphStyle('body', fontName='CN', fontSize=9.65, leading=16.6, spaceAfter=7, wordWrap='CJK'),
    'h': ParagraphStyle('heading', fontName='CNBold', fontSize=15, leading=21, spaceBefore=7, spaceAfter=10, keepWithNext=True, wordWrap='CJK'),
    'sub': ParagraphStyle('sub', fontName='CNBold', fontSize=10.7, leading=17, spaceBefore=4, spaceAfter=6, keepWithNext=True, wordWrap='CJK'),
    'title': ParagraphStyle('title', fontName='CNBold', fontSize=20, leading=30, spaceAfter=9, wordWrap='CJK'),
    'subtitle': ParagraphStyle('subtitle', fontName='CNBold', fontSize=15.5, leading=24, spaceAfter=14, wordWrap='CJK'),
    'cell': ParagraphStyle('cell', fontName='CN', fontSize=8.5, leading=13.7, wordWrap='CJK'),
    'th': ParagraphStyle('th', fontName='CNBold', fontSize=8.5, leading=13.7, wordWrap='CJK'),
    'caption': ParagraphStyle('caption', fontName='CN', fontSize=8.8, leading=14, alignment=1, spaceAfter=10, wordWrap='CJK'),
    'code': ParagraphStyle('code', fontName='CN', fontSize=8.2, leading=13.2, backColor=colors.HexColor('#f5f5f5'), borderPadding=7, spaceBefore=4, spaceAfter=11, wordWrap='CJK'),
}
def formatted(text):
    text = escape(str(text))
    return re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', text)

story, markdown = [], []
for page_no, blocks in enumerate(pages):
    if page_no:
        story.append(PageBreak())
    for index, block in enumerate(blocks):
        kind, value = block['kind'], block['value']
        if kind in styles and kind not in ('cell', 'th', 'caption', 'code'):
            story.append(Paragraph(formatted(value), styles[kind]))
            prefix = {'title': '# ', 'subtitle': '## ', 'h': '## ', 'sub': '### ', 'p': ''}[kind]
            markdown.append(prefix + value + '\n')
        elif kind == 'table':
            cells = [[Paragraph(formatted(x), styles['th']) for x in block['headers']]]
            cells.extend([Paragraph(formatted(x), styles['cell']) for x in row] for row in value)
            t = Table(cells, colWidths=block['widths'], repeatRows=1, hAlign='LEFT')
            t.setStyle(TableStyle([
                ('VALIGN', (0,0), (-1,-1), 'TOP'),
                ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#f4f4f4')),
                ('GRID', (0,0), (-1,-1), .4, colors.HexColor('#cccccc')),
                ('LEFTPADDING', (0,0), (-1,-1), 7), ('RIGHTPADDING', (0,0), (-1,-1), 7),
                ('TOPPADDING', (0,0), (-1,-1), 6), ('BOTTOMPADDING', (0,0), (-1,-1), 6),
            ]))
            story.extend([t, Spacer(1, 10)])
            markdown.append('| ' + ' | '.join(block['headers']) + ' |')
            markdown.append('| ' + ' | '.join('---' for _ in block['headers']) + ' |')
            markdown.extend('| ' + ' | '.join(map(str, row)) + ' |' for row in value)
            markdown.append('')
        elif kind == 'code':
            story.append(Paragraph(escape(value).replace('\n', '<br/>'), styles['code']))
            markdown.append('```text\n' + value + '\n```\n')
        elif kind == 'eq':
            fig = plt.figure(figsize=(7.5, .48))
            fig.text(.5, .5, '$' + value + '$', ha='center', va='center', fontsize=13.5)
            path = FIGURES / f'equation_{page_no+1}_{index}.png'
            fig.savefig(path, dpi=200, bbox_inches='tight', pad_inches=.07)
            plt.close(fig)
            from PIL import Image as PILImage
            with PILImage.open(path) as im: width, height = im.size
            scale = min(427 / width, .35)
            story.extend([Image(str(path), width=width*scale, height=height*scale), Spacer(1, 9)])
            markdown.append('$$\n' + value + '\n$$\n')
        elif kind == 'figure':
            story.append(Image(str(value), width=427, height=427*4.1/10.6))
            story.append(Paragraph(formatted(block['caption']), styles['caption']))
            prefix = 'report/figures/' if REPOSITORY_LAYOUT else 'figures/'
            markdown.append('![' + block['caption'] + '](' + prefix + value.name + ')\n')

markdown_path = HERE / 'REPORT.md' if REPOSITORY_LAYOUT else REPORT / (TITLE + '.md')
markdown_path.write_text('\n'.join(markdown), encoding='utf-8')
def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont('CN', 8)
    canvas.setFillColor(colors.HexColor('#777777'))
    canvas.drawString(57, 30, '随机过程期末作业 · 第一题')
    canvas.drawRightString(A4[0]-57, 30, str(doc.page))
    canvas.restoreState()

pdf_path = PDF_DIR / ('REPORT.pdf' if REPOSITORY_LAYOUT else TITLE + '.pdf')
doc = SimpleDocTemplate(str(pdf_path), pagesize=A4, leftMargin=57, rightMargin=57,
                        topMargin=43, bottomMargin=48, title=TITLE,
                        author='陆亦帆（2353549）', subject='SeasonalNaive 与 AutoRidge 滚动评测复现')
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print(pdf_path)
print(markdown_path)
