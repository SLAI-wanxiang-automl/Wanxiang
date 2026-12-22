"""Save pipeline results and disclose information / fitting-budget differences."""
import json
from dataclasses import asdict
import pandas as pd
from eneygyexpert.rolling_models.report import save_pipeline_result
from task2_config import MODEL_NAMES, NWP_COLUMNS, REFERENCES, SVR_CANDIDATES


def save_results(result, output, config, repo):
    output = save_pipeline_result(result, output)
    manifest = {
        'methods': list(MODEL_NAMES), 'settings': asdict(config),
        'repository_path': str(repo), 'svr_candidates': list(SVR_CANDIDATES),
        'information_by_method': {
            'SeasonalNaive': 'Recent power cycle only',
            'AutoRidge': 'Historical power and native lag/target transforms only',
            'NWPSVR': {'nwp_columns': list(NWP_COLUMNS), 'time': ['clock_sin', 'clock_cos']},
        },
        'svr_preprocessing': 'Median imputation, X StandardScaler and y StandardScaler; fitted on each past training subset only.',
        'svr_training_policy': f'Use at most the most recent {config.svr_max_train_points} rows per series at each fit; shared regressor for all leads.',
        'tuning_budget': {'AutoRidge_native_trials': config.num_samples, 'SVR_fixed_candidates': len(SVR_CANDIDATES)},
        'seed_note': 'Python/NumPy seed=42; native AutoRidge sampler uses library defaults. The SVR grid and regressor are deterministic.',
        'postprocessing': 'No additional clipping or correction for any method.',
        'interpretation': 'Compares complete forecasting routes, including different predictors and training sample policies; not an isolated estimator-only experiment.',
        'nwp_availability': 'Assumes NWP was available at forecast origin as in the course example; CSV does not provide forecast issue/version metadata for independent audit.',
        'references': REFERENCES,
        'scope': 'Borrows NWP-to-power SVR modeling; does not reproduce nu-SVR, weather classification or fuzzy hybrid frameworks in full.',
        'prior_exploration': 'LightGBM and Elastic Net experiments were already inspected. Disclose this; test results are not an untouched confirmatory benchmark.',
    }
    (output / 'experiment_design.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    return output


def print_summary(result, output):
    print('\nValidation comparison:')
    print(result.leaderboard.sort_values('mae').to_string(index=False))
    comparison = pd.concat([result.test_results[name].summary for name in MODEL_NAMES], ignore_index=True)
    print('\nTest comparison - three individual methods:')
    print(comparison.to_string(index=False))
    print('\nBoundaries:', result.boundaries)
    print('Inner windows:', result.inner_n_windows)
    print('Reports:', output.resolve())