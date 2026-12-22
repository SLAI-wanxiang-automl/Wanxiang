"""Run the NWP-SVR comparison; helper modules are not separate entry points."""
import argparse
import random
from pathlib import Path
from task2_config import (
    ExperimentConfig, MODEL_NAMES, REPO_ROOT, SVR_CANDIDATES, configure_source_paths,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=REPO_ROOT)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--num-samples', type=int, default=3, help='Native AutoRidge trial count only.')
    args = parser.parse_args()
    if args.num_samples < 1:
        parser.error('--num-samples must be positive')
    args.repo = args.repo.resolve()
    args.output = (args.output.resolve() if args.output is not None
                   else args.repo / 'homework' / 'task2_compare' / 'outputs_nwp_svr')
    csv_path = args.repo / 'packages' / 'energy-expert' / 'dataset' / 'PVOD' / 'station00.csv'
    if not csv_path.is_file():
        parser.error('Cannot locate station00.csv; check --repo or script location.')
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error(f'Output path must be a new/empty directory: {args.output}')
    return args


def main():
    args = parse_args()
    configure_source_paths(args.repo)
    import numpy as np
    from eneygyexpert.pipeline import train_validation_test
    from task2_data import load_pvod
    from task2_models import build_models
    from task2_reporting import print_summary, save_results

    config = ExperimentConfig(num_samples=args.num_samples)
    random.seed(config.seed)
    np.random.seed(config.seed)
    print('Models:', ', '.join(MODEL_NAMES), flush=True)
    print('Chronological split: 60/20/20; h=96; step=96', flush=True)
    print(f'Ridge trials={config.num_samples}; SVR candidates={len(SVR_CANDIDATES)}', flush=True)
    print(f'SVR fit cap: {config.svr_max_train_points} points per series (28 days).', flush=True)
    print('All tuning uses outer training data only; no additional power clipping.', flush=True)
    result = train_validation_test(
        load_pvod(args.repo), build_models(config),
        h=config.h, step_size=config.step, seasonality=config.season_length,
        train_fraction=config.train_fraction,
        validation_fraction=config.validation_fraction,
        top_k=len(MODEL_NAMES),
    )
    output = save_results(result, args.output, config, args.repo)
    print_summary(result, output)


if __name__ == '__main__':
    main()