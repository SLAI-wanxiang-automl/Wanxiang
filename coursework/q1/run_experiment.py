"""Q1: reproduce the unchanged official SeasonalNaive/AutoRidge example."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPOSITORY_ROOT = HERE.parents[1]
PROJECT = REPOSITORY_ROOT / "packages/energy-expert"
SOURCE_COMMIT = "065315cc5542dcdc6963332a47c5f21e691dbae8"


def current_commit():
    return subprocess.check_output(
        ["git", "-c", "safe.directory=" + REPOSITORY_ROOT.as_posix(), "rev-parse", "HEAD"],
        cwd=REPOSITORY_ROOT, text=True,
    ).strip()


def q1_code_provenance():
    """Identify committed Q1 code separately from the reproduced upstream version."""
    names = ("run_experiment.py", "check_results.py", "requirements.txt")
    paths = [(HERE / name).relative_to(REPOSITORY_ROOT).as_posix() for name in names]
    status = subprocess.check_output(
        ["git", "-c", "safe.directory=" + REPOSITORY_ROOT.as_posix(),
         "status", "--porcelain", "--", *paths],
        cwd=REPOSITORY_ROOT, text=True,
    ).strip()
    return dict(
        q1_commit=current_commit(), q1_code_worktree_dirty=bool(status),
        q1_code_worktree_status=status,
        q1_code_sha256={name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() for name in names},
        q1_commit_note="Q1 code commit at run start; result files are committed after the run. Check worktree status and file hashes for local edits.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=PROJECT / "dataset/PVOD/station00.csv")
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    csv_path, output = args.csv.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if not csv_path.is_file():
        parser.error(f"CSV not found: {csv_path}")
    command = [
        sys.executable, "examples/pvod_models_pipeline.py", str(csv_path),
        "--models", "SeasonalNaive", "AutoRidge", "--h", "96", "--step", "96",
        "--context", "672", "--season-length", "96", "--num-samples", "3", "--top-k", "2",
        "--plot", "--plot-windows", "1", "--plot-seed", "42", "--plot-context", "96",
        "--output", str(output),
    ]
    controlled = dict(PYTHONPATH=str(PROJECT), PYTHONUTF8="1", MPLBACKEND="Agg",
                      PYTHONHASHSEED="0", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    env = os.environ.copy()
    env.update(controlled)
    packages = {name: metadata.version(name) for name in (
        "numpy", "pandas", "scikit-learn", "scipy", "statsforecast", "mlforecast",
        "optuna", "utilsforecast", "matplotlib", "numba", "coreforecast", "pyarrow",
    )}
    evidence = dict(
        commit=SOURCE_COMMIT, git_commit=SOURCE_COMMIT, source_commit=SOURCE_COMMIT,
        **q1_code_provenance(),
        run_started_at=datetime.now(timezone.utc).isoformat(),
        group_repository="https://github.com/xiong504/Wanxiang",
        group_branch="1-q1-workflow-reproduction", python=sys.version, platform=platform.platform(),
        data_sha256=hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        command=command, cwd=str(PROJECT), environment=controlled, packages=packages,
        seeds=dict(mlforecast_default_TPESampler=0, plot_seed=42, PYTHONHASHSEED=0),
        installation="Minimal Q1 dependency set; exact versions in coursework/q1/requirements.txt; not full uv.lock environment",
    )
    (output / "environment.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
    with (output / "run.log").open("w", encoding="utf-8") as log:
        process = subprocess.run(command, cwd=PROJECT, env=env, stdout=log, stderr=subprocess.STDOUT)
    print((output / "run.log").read_text(encoding="utf-8")[-5000:])
    if process.returncode:
        raise SystemExit(process.returncode)
    subprocess.run([sys.executable, str(HERE / "check_results.py"), "--output", str(output)], env=env, check=True)

    import pandas as pd
    selection = json.loads((output / "selection.json").read_text(encoding="utf-8"))
    raw = pd.read_csv(csv_path)
    clean_times = pd.to_datetime(raw.date_time).sort_values().drop_duplicates()
    gap_ends = clean_times.loc[clean_times.diff() > pd.Timedelta('15min')]
    if not gap_ends.empty:
        clean_times = clean_times.loc[clean_times >= gap_ends.iloc[-1]]
    prediction = pd.read_csv(output / "test_comparison_forecasts.csv")
    metadata_record = {
        **evidence,
        "data_rows_original": len(raw), "data_rows_after_cleaning": len(clean_times),
        "boundaries": selection["boundaries"], "inner_windows": selection["inner_n_windows"],
        "h": 96, "step": 96, "season_length": 96, "context": 672, "num_samples": 3,
        "inner_min_history_policy": "official automatic minimum (672 points for these candidates)",
        "bounds": None, "top_k": 2, "validation_winner": selection["selected_model"],
        "model_parameters": selection["models"],
        "test_windows_per_model": int(prediction.loc[prediction.model == "AutoRidge", "origin"].nunique()),
        "q2_comparison": "Q2 uses min_train_size=7000 and nonnegative clipping; Q1 retains official quickstart defaults.",
    }
    (output / "run_metadata.json").write_text(json.dumps(metadata_record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Q1 outputs: {output}")


if __name__ == "__main__":
    main()
