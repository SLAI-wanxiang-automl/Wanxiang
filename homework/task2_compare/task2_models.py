"""Three distinct routes: seasonal persistence, historical linear, NWP nonlinear."""
from eneygyexpert.rolling_models import create_model
from task2_config import SVR_CANDIDATES
from task2_svr import NWPSVRWindowModel


def build_models(config):
    return [
        create_model('SeasonalNaive', h=config.h, season_length=config.season_length),
        create_model(
            'AutoRidge', h=config.h, season_length=config.season_length,
            context_length=config.context, num_samples=config.num_samples,
        ),
        NWPSVRWindowModel(
            SVR_CANDIDATES, max_train_points=config.svr_max_train_points,
            min_history=config.context,
        ),
    ]