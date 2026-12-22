"""Analyze NWP-change scenarios after the three-model experiment; no training."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from task2_config import MODEL_NAMES, REPO_ROOT, configure_source_paths, NEGATIVE_POWER_TOLERANCE
from task2_metrics import negative_prediction_stats

KEYS = ['unique_id', 'origin', 'ds', 'lead']


def read_predictions(path, models):
    df = pd.read_csv(path, parse_dates=['origin', 'ds'])
    required = set(KEYS + ['model', 'y', 'y_pred'])
    if not required.issubset(df.columns):
        raise ValueError(f'Missing columns: {required - set(df.columns)}')
    if len(models) != len(set(models)) or len(models) < 3:
        raise ValueError('Provide at least three distinct method names')
    df = df.loc[df.model.isin(models)].copy()
    if set(df.model.unique()) != set(models):
        raise ValueError(f'Required models not found: {models}. Check input and --models.')
    reference = None
    for model in models:
        part = df.loc[df.model == model].sort_values(KEYS)
        if part.duplicated(KEYS).any() or part[KEYS].isna().any().any():
            raise ValueError(f'Duplicate or missing prediction keys: {model}')
        current = part[KEYS + ['y']].reset_index(drop=True)
        if reference is None:
            reference = current
        elif not current.equals(reference):
            raise ValueError('Models must have identical evaluation points and actuals')
        if not np.isfinite(part[['y', 'y_pred']].to_numpy(dtype=float)).all():
            raise ValueError(f'Nonfinite predictions or actuals: {model}')
        for _, group in part.groupby(['unique_id', 'origin']):
            if sorted(group.lead.tolist()) != list(range(1, 97)):
                raise ValueError('Every window must contain leads 1 through 96')
            expected = group.origin + pd.to_timedelta(group.lead * 15, unit='min')
            if not expected.equals(group.ds):
                raise ValueError('Prediction leads do not match target timestamps')
    df['absolute_error'] = (df.y - df.y_pred).abs()
    df['squared_error'] = (df.y - df.y_pred) ** 2
    return df


def summarize(df, scenario_column):
    rows = []
    for scenario, subset in [('overall', df), *df.groupby(scenario_column)]:
        for model, group in subset.groupby('model'):
            rows.append({
                'scenario': scenario, 'model': model, 'n_points': len(group),
                'n_windows': len(group[['unique_id', 'origin']].drop_duplicates()),
                'mae': group.absolute_error.mean(),
                'rmse': np.sqrt(group.squared_error.mean()),
                'mean_actual_power': group.y.mean(),
                'zero_actual_fraction': (group.y == 0).mean(),
                **negative_prediction_stats(group.y_pred.to_numpy()),
            })
    return pd.DataFrame(rows)


def analyze(input_path, output, models, repo, selection_path=None, overwrite=False):
    if output.exists() and (not output.is_dir() or (any(output.iterdir()) and not overwrite)):
        raise ValueError(f'Use a new/empty analysis directory, or explicitly --overwrite after backing up: {output}')
    df = read_predictions(input_path, models)
    selection_path = selection_path or input_path.parent / 'selection.json'
    selection = json.loads(selection_path.read_text(encoding='utf-8'))
    train_end = pd.Timestamp(selection['boundaries']['train_end'])
    if df.ds.min() <= train_end:
        raise ValueError('Analysis input includes outer training targets')
    configure_source_paths(repo)
    from task2_data import load_pvod
    from task2_plots import plot_error_case
    from task2_scenarios import classify_windows

    history = load_pvod(repo).history
    keys = df[['unique_id', 'origin']].drop_duplicates()
    cases, thresholds = classify_windows(history, keys, train_end)
    df = df.merge(cases, on=['unique_id', 'origin'], validate='many_to_one', how='left')
    if df.scenario.isna().any():
        raise ValueError('Some forecast windows lack weather classifications')
    scores = summarize(df, 'scenario')
    df['lead_scenario'] = np.where(df.lead <= 48, 'lead_01_48', 'lead_49_96')
    window_scores = df.groupby(['unique_id', 'origin', 'model'], as_index=False).agg(mae=('absolute_error', 'mean'))
    worst = window_scores.groupby(['unique_id', 'origin']).mae.mean().idxmax()
    window = df.loc[(df.unique_id == worst[0]) & (df.origin == worst[1])].sort_values('ds')
    weather = history.loc[(history.unique_id == worst[0]) & history.ds.isin(window.ds)].sort_values('ds')
    weather_columns = ['unique_id', 'ds'] + [
        c for c in ('nwp_globalirrad', 'nwp_directirrad', 'nwp_temperature', 'lmd_totalirrad', 'lmd_temperature')
        if c in weather
    ]
    weather = weather[weather_columns]
    output.mkdir(parents=True, exist_ok=True)
    (output / 'analysis_metadata.json').write_text(json.dumps({
        'negative_power_tolerance': NEGATIVE_POWER_TOLERANCE,
        'negative_rule': 'y_pred < -tolerance; raw negatives and roundoff are also reported',
        'prediction_clipping': False,
        'input': str(input_path),
        'train_end': str(train_end),
        'models': list(models),
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    scores.to_csv(output / 'scenario_scores.csv', index=False)
    scores.pivot(index='scenario', columns='model', values='mae').reindex(columns=models).to_csv(output / 'mae_comparison.csv')
    summarize(df, 'lead_scenario').to_csv(output / 'lead_scenario_scores.csv', index=False)
    cases.to_csv(output / 'window_scenarios.csv', index=False)
    (output / 'scenario_thresholds.json').write_text(json.dumps(thresholds, ensure_ascii=False, indent=2), encoding='utf-8')
    window_scores.to_csv(output / 'window_scores.csv', index=False)
    window.to_csv(output / 'worst_window_predictions.csv', index=False)
    weather.to_csv(output / 'worst_window_weather.csv', index=False)
    plot_error_case(window, weather, models, output)
    notes = (
        '# Task 2 分析规则\n\n'
        '实质性负预测按 y_pred < -1e-10 统计；原始负值和阈值内浮点负值另列，预测本身不修改。\n'
        '完整实测结果与解释见 ../task2_report.md。\n\n'
        '主场景为预报辐照度变化较小 nwp_stable / 较大 nwp_changed，不等同于实测晴天/阴天。\n'
        '变化指标 = sum(abs(未来96点NWP - 前96点NWP)) / max(sum(abs(前96点NWP)), 1)。\n'
        '逐站阈值是训练区间内完整窗口指标的中位数，未使用测试误差或测试分布定阈值。\n'
        '次要分析保留前48点/后48点分组，其误差差异混合了日内时段和功率水平的影响。\n\n'
        f'案例是所选模型平均窗口 MAE 最大者：{worst[0]}，预测起点 {worst[1]}。\n'
        '图中的实测气象只用于事后误差诊断，未用于预测。预报与实测辐照度字段的测量平面等定义仍需原始数据说明确认。\n\n'
        '报告已在 ../task2_report.md 回答以下问题，复核清单：\n'
        '- 哪种方法在各场景下表现最好？差距多大？\n'
        '- 零功率占比和平均功率是否能解释部分场景差异？\n'
        '- 大误差案例是否有峰值偏差、天气预报偏差或时序变化？\n'
        '- NWP-SVR 与基线的差异还包括输入信息、训练样本上限和搜索预算，不能只归因于回归算法。\n'
        '- 已查看旧实验测试结果，应披露探索过程；不能宣称测试集从未被查看。\n'
    )
    (output / 'analysis_notes.md').write_text(notes, encoding='utf-8')
    print(scores.to_string(index=False))
    print('Saved analysis to', output.resolve())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--overwrite', action='store_true', help='Replace analysis files only; back them up first.')
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repo', type=Path, default=REPO_ROOT)
    parser.add_argument('--selection', type=Path)
    parser.add_argument('--models', nargs='+', default=list(MODEL_NAMES))
    args = parser.parse_args()
    analyze(args.input.resolve(), args.output.resolve(), args.models,
            args.repo.resolve(), args.selection, args.overwrite)