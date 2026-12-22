"""Features and preprocessing for NWP-SVR. No measured future weather is used."""
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from task2_config import NWP_COLUMNS

FEATURE_NAMES = (*NWP_COLUMNS, 'clock_sin', 'clock_cos')


def make_features(frame):
    missing = set((*NWP_COLUMNS, 'ds')) - set(frame.columns)
    if missing:
        raise ValueError(f'Missing NWP-SVR inputs: {sorted(missing)}')
    weather = frame[list(NWP_COLUMNS)].to_numpy(dtype=float)
    if np.isinf(weather).any():
        raise ValueError('NWP features contain infinity')
    times = pd.to_datetime(frame['ds'])
    phase = 2.0 * np.pi * (times.dt.hour * 60 + times.dt.minute) / 1440.0
    # Clock encodings are not solar-position estimates; timezone is not inferred.
    return np.column_stack((weather, np.sin(phase), np.cos(phase)))


def make_regressor(params):
    features_to_power = Pipeline([
        ('imputer', SimpleImputer(strategy='median', keep_empty_features=True)),
        ('feature_scaler', StandardScaler()),
        ('svr', SVR(**params, cache_size=256)),
    ])
    # Both X and y scalers are fitted only by fit() on the supplied past records.
    return TransformedTargetRegressor(
        regressor=features_to_power, transformer=StandardScaler()
    )