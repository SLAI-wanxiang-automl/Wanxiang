# Q1: Agentic Workflow reproduction

Group repository: https://github.com/xiong504/Wanxiang
Branch: `1-q1-workflow-reproduction`. Q1 author: 陆亦帆 (student ID: 2353549).

This directory is `coursework/q1/`, alongside Q2 and Q3, and follows Q2's `README.md`, `REPORT.md`, `run_experiment.py` and `results/` layout. Read [REPORT.md](REPORT.md) or [REPORT.pdf](report/REPORT.pdf) for the full report.

## Settings

The unchanged official example compares SeasonalNaive and AutoRidge on the bundled `station00.csv`. The source version is `065315cc5542dcdc6963332a47c5f21e691dbae8`. Cleaning retains 15,802 regular 15-minute observations; the chronological split is 60%/20%/20%. Forecast horizon and step are 96. Validation and test each contain 32 complete windows, or 3,072 predictions per model.

AutoRidge uses historical power only, three search trials, and 91 automatically determined inner windows. Models are ranked by validation MAE; both are tested (`top-k=2`). Fixed configurations are refitted before the test, with weights frozen within each phase and observed lag inputs updated at subsequent origins. Search seed is 0, plot seed is 42, `PYTHONHASHSEED=0`, and numerical thread counts are 1.

Q1 retains the official defaults and adds no nonnegative clipping. Q2 uses `min_train_size=7000` and `bounds=(0,None)`; these differences must be retained when comparing the two experiments. Q2 files are not changed.

## Run

From the repository root, using Python 3.11 (Windows PowerShell):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r coursework/q1/requirements.txt
.\.venv\Scripts\python.exe coursework/q1/run_experiment.py
```

With dependencies already installed:

```bash
python coursework/q1/run_experiment.py
python coursework/q1/run_experiment.py packages/energy-expert/dataset/PVOD/station00.csv --output coursework/q1/results
python coursework/q1/check_results.py --output coursework/q1/results
```

The entry point locates the package from its own path, invokes the unchanged official example, and checks the saved forecasts automatically. It resolves the repository root two levels above `coursework/q1/`; no LLM API is needed. `requirements.txt` pins the minimal dependency set used here, rather than the full `uv.lock` environment.

## Results and outputs

AutoRidge ranks first on validation MAE. Test MAE/RMSE are 0.350358/0.697265 for AutoRidge and 0.372719/0.775818 for SeasonalNaive: relative reductions of 6.00% and 10.13%. Errors retain dataset power units; capacity and timezone are not inferred.

`results/validation_ranking.csv`, `test_overall.csv` and `run_metadata.json` follow Q2's naming. `q1_metrics.csv` combines validation and test metrics. `q1_power_comparison.png` and `q1_plot_data.csv` contain one fixed sampled window. Full forecasts, `selection.json`, `run.log`, `environment.json` and `verification.json` preserve the underlying evidence and checks.

To rebuild the report from saved results (requires the Windows Microsoft YaHei font):

```bash
python -m pip install -r coursework/q1/requirements-report.txt
python coursework/q1/build_report.py
```

This writes `coursework/q1/REPORT.md`, `coursework/q1/report/REPORT.pdf` and report figures without retraining.

Provenance: `source_commit` (also `commit` and `git_commit` for compatibility) identifies the official baseline. `q1_commit` identifies the Q1 code at run start; `q1_code_worktree_dirty` and `q1_code_sha256` expose local code edits and file hashes. Outputs are committed after execution.

Reproduce with the pinned `coursework/q1/requirements.txt`, not `uv.lock`. Conclusions apply to the recorded environment; retain dependency, inner-window and clipping differences when comparing Q1 with Q2. Numerical equivalence across dependency versions has not been tested.
