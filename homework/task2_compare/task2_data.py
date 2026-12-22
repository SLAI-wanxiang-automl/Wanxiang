"""Reuse the route B PVOD loader and its data contract."""
from eneygyexpert.data import ForecastData
from pvod_split_pipeline import load_station


def load_pvod(repo):
    """Deduplicate and retain the last continuous segment via the original loader."""
    csv_path = repo / 'packages' / 'energy-expert' / 'dataset' / 'PVOD' / 'station00.csv'
    frame = load_station(str(csv_path))
    frame['unique_id'] = 'PVOD'
    historical = tuple(c for c in frame if c.startswith('lmd_'))
    future = tuple(c for c in frame if c.startswith('nwp_'))
    return ForecastData(
        frame,
        '15min',
        historical_covariate_cols=historical + future,
        future_covariate_cols=future,
        future_covariates=frame[['unique_id', 'ds', *future]] if future else None,
    )