"""Shared settings for the NWP-SVR comparison; importing this file does not run experiments."""
from dataclasses import dataclass
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_NAMES = ('SeasonalNaive', 'AutoRidge', 'NWPSVR')
# Absolute diagnostic tolerance in source power units; not physical clipping.
NEGATIVE_POWER_TOLERANCE = 1e-10
NWP_COLUMNS = (
    'nwp_globalirrad', 'nwp_directirrad', 'nwp_temperature', 'nwp_humidity',
)
# epsilon is in standardized target units. These six candidates are fixed in advance.
SVR_CANDIDATES = tuple(
    {'C': c, 'gamma': gamma, 'epsilon': 0.05, 'kernel': 'rbf'}
    for c in (1.0, 10.0, 100.0)
    for gamma in ('scale', 0.1)
)


@dataclass(frozen=True)
class ExperimentConfig:
    h: int = 96
    step: int = 96
    context: int = 672
    season_length: int = 96
    num_samples: int = 3  # Original AutoRidge search budget only.
    train_fraction: float = 0.6
    validation_fraction: float = 0.2
    seed: int = 42
    svr_max_train_points: int = 2688  # 28 days at 15-minute resolution per series.


def configure_source_paths(repo):
    package = Path(repo) / 'packages' / 'energy-expert'
    sys.path.insert(0, str(package))
    sys.path.insert(0, str(package / 'examples'))


REFERENCES = [
    {
        'authors': 'R. De Leone; M. Pietrini; A. Giovannelli', 'year': 2015,
        'title': 'Photovoltaic energy production forecast using support vector regression',
        'publication': 'Neural Computing and Applications, 26, 1955-1962',
        'doi': '10.1007/s00521-015-1842-y',
    },
    {
        'authors': 'H. T. Yang; C. M. Huang; Y. C. Huang; Y. S. Pai', 'year': 2014,
        'title': 'A weather-based hybrid method for 1-day ahead hourly forecasting of PV power output',
        'publication': 'IEEE Transactions on Sustainable Energy, 5(3), 917-926',
        'doi': '10.1109/TSTE.2014.2313600',
    },
    {
        'authors': 'D. Markovics; M. J. Mayer', 'year': 2022,
        'title': 'Comparison of machine learning methods for photovoltaic power forecasting based on numerical weather prediction',
        'publication': 'Renewable and Sustainable Energy Reviews, 161, 112364',
        'doi': '10.1016/j.rser.2022.112364',
    },
]