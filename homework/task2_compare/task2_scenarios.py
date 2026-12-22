"""NWP-change scenarios with thresholds learned from training forecasts only."""
import numpy as np
import pandas as pd

IRRADIANCE = 'nwp_globalirrad'


def change_score(series, origin, h=96):
    previous_times = pd.date_range(end=origin, periods=h, freq='15min')
    next_times = pd.date_range(start=origin, periods=h + 1, freq='15min')[1:]
    previous = series.reindex(previous_times).to_numpy(dtype=float)
    following = series.reindex(next_times).to_numpy(dtype=float)
    if not np.isfinite(previous).all() or not np.isfinite(following).all():
        raise ValueError(f'Incomplete NWP windows around {origin}')
    return float(np.abs(following - previous).sum() / max(np.abs(previous).sum(), 1.0))


def classify_windows(history, forecast_keys, train_end, h=96, step=96):
    """Use no actual power or test-distribution statistics in classification."""
    rows, thresholds = [], []
    for uid, group in history.groupby('unique_id', sort=False):
        group = group.sort_values('ds')
        series = group.set_index('ds')[IRRADIANCE]
        training_dates = pd.DatetimeIndex(group.loc[group.ds <= train_end, 'ds'])
        positions = range(len(training_dates) - h - 1, h - 2, -step)
        train_scores = [change_score(series, training_dates[pos], h) for pos in positions]
        if not train_scores:
            raise ValueError('Insufficient training records for the weather threshold')
        threshold = float(np.median(train_scores))
        thresholds.append({
            'unique_id': uid, 'threshold': threshold,
            'training_window_count': len(train_scores), 'train_end': str(train_end),
            'rule': 'training-window median of normalized L1 NWP irradiance change',
        })
        origins = forecast_keys.loc[forecast_keys.unique_id == uid, 'origin'].unique()
        for origin in origins:
            origin = pd.Timestamp(origin)
            score = change_score(series, origin, h)
            rows.append({
                'unique_id': uid, 'origin': origin, 'nwp_change_score': score,
                'scenario': 'nwp_stable' if score <= threshold else 'nwp_changed',
            })
    cases = pd.DataFrame(rows)
    if cases.empty:
        raise ValueError('No matching forecast windows for scenario analysis')
    if not {'nwp_stable', 'nwp_changed'}.issubset(set(cases.scenario)):
        raise ValueError('Only one NWP scenario occurs in this sample; two-scene requirement is not yet satisfied. Do not retune the threshold on test errors.')
    return cases, thresholds