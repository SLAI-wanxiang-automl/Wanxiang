"""成员 B：PVOD 多方法、分天气场景滚动评测。"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import subprocess
import sys
from dataclasses import asdict, is_dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
ENERGY_EXPERT_ROOT = REPOSITORY_ROOT / "packages" / "energy-expert"
if str(ENERGY_EXPERT_ROOT) not in sys.path:
    sys.path.insert(0, str(ENERGY_EXPERT_ROOT))

from eneygyexpert.data import ForecastData
from eneygyexpert.pipeline import train_validation_test
from eneygyexpert.rolling_models import create_model
from eneygyexpert.tuning import GridTunedWindowModel, direct_ridge_grid


BASE_MODELS = ("SeasonalNaive", "AutoRidge", "DirectRidgeNWP")


def load_station(csv_path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(csv_path).rename(
        columns={"date_time": "ds", "power": "y"}
    )
    frame["ds"] = pd.to_datetime(frame["ds"])
    frame = frame.sort_values("ds").drop_duplicates("ds", keep="first")

    step = pd.Timedelta("15min")
    gap_ends = frame.loc[frame["ds"].diff() > step, "ds"]
    if not gap_ends.empty:
        frame = frame.loc[frame["ds"] >= gap_ends.iloc[-1]].copy()
    frame = frame.reset_index(drop=True)

    expected = pd.date_range(frame["ds"].min(), frame["ds"].max(), freq="15min")
    if not pd.DatetimeIndex(frame["ds"]).equals(expected):
        raise ValueError("清洗后时间轴仍不连续")
    frame["unique_id"] = "PVOD"
    return frame


def build_data(frame: pd.DataFrame) -> ForecastData:
    historical = tuple(c for c in frame if c.startswith("lmd_"))
    future = tuple(c for c in frame if c.startswith("nwp_"))
    return ForecastData(
        frame,
        freq="15min",
        historical_covariate_cols=historical + future,
        future_covariate_cols=future,
        future_covariates=frame[["unique_id", "ds", *future]],
    )


def build_models(h: int, season_length: int, num_samples: int):
    seasonal_naive = create_model(
        "SeasonalNaive", h=h, season_length=season_length
    )
    auto_ridge = create_model(
        "AutoRidge",
        h=h,
        season_length=season_length,
        context_length=7 * season_length,
        num_samples=num_samples,
    )

    historical = (
        "lmd_totalirrad",
        "lmd_diffuseirrad",
        "lmd_temperature",
        "lmd_windspeed",
    )
    future = (
        "nwp_globalirrad",
        "nwp_directirrad",
        "nwp_temperature",
        "nwp_humidity",
        "nwp_windspeed",
    )
    direct_ridge = GridTunedWindowModel(
        direct_ridge_grid(
            historical_covariate_cols=historical,
            future_covariate_cols=future,
            lags=(4, 8),
            context_lengths=(7 * season_length,),
            alphas=(0.1, 1.0),
            lower_bound=0.0,
        ),
        alias="DirectRidgeNWP",
        inner_h=h,
        inner_step_size=h,
        seasonality=season_length,
    )
    return [seasonal_naive, auto_ridge, direct_ridge]


def irradiance_roughness(values: pd.Series) -> float:
    irradiance = values.to_numpy(dtype=float)
    peak = float(np.max(irradiance))
    if peak <= 0:
        return 0.0
    smooth = (
        pd.Series(irradiance)
        .rolling(window=5, center=True, min_periods=1)
        .mean()
        .to_numpy()
    )
    return float(np.mean(np.abs(irradiance - smooth)) / peak)


def classify_weather(
    forecasts: pd.DataFrame,
    frame: pd.DataFrame,
    threshold: float | None = None,
) -> tuple[pd.DataFrame, float]:
    origins = pd.DataFrame({"origin": sorted(forecasts["origin"].unique())})
    nwp = frame.set_index("ds")["nwp_globalirrad"]
    rows = []
    for origin in origins["origin"]:
        timestamps = forecasts.loc[forecasts["origin"] == origin, "ds"].unique()
        rows.append(
            {
                "origin": pd.Timestamp(origin),
                "irradiance_roughness": irradiance_roughness(nwp.loc[timestamps]),
            }
        )
    weather = pd.DataFrame(rows)
    if threshold is None:
        threshold = float(weather["irradiance_roughness"].median())
    weather["scenario"] = np.where(
        weather["irradiance_roughness"] <= threshold,
        "stable",
        "variable",
    )
    return weather, threshold


def summarize_results(
    result, frame: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, float]:
    forecasts = pd.concat(
        [result.test_results[name].forecasts for name in BASE_MODELS],
        ignore_index=True,
    )
    _, threshold = classify_weather(
        result.validation[BASE_MODELS[0]].forecasts, frame
    )
    weather, threshold = classify_weather(
        result.test_results[BASE_MODELS[0]].forecasts, frame, threshold
    )
    forecasts = forecasts.merge(weather, on="origin", validate="many_to_one")

    scenario = (
        forecasts.groupby(["scenario", "model"], as_index=False)
        .agg(
            n_origins=("origin", "nunique"),
            n_predictions=("y", "size"),
            mae=("absolute_error", "mean"),
            mse=("squared_error", "mean"),
        )
        .sort_values(["scenario", "mae", "model"])
    )
    scenario["rmse"] = np.sqrt(scenario.pop("mse"))
    scenario["rank_in_scenario"] = scenario.groupby("scenario")["mae"].rank(
        method="min"
    ).astype(int)

    windows = (
        forecasts.groupby(
            ["model", "origin", "scenario", "irradiance_roughness"],
            as_index=False,
        )
        .agg(mae=("absolute_error", "mean"), mse=("squared_error", "mean"))
    )
    windows["rmse"] = np.sqrt(windows.pop("mse"))
    return forecasts, weather, scenario, windows, threshold


def choose_error_window(windows: pd.DataFrame) -> pd.Timestamp:
    variable = windows.loc[windows["scenario"] == "variable"]
    source = variable if not variable.empty else windows
    average = source.groupby("origin")["mae"].mean()
    return pd.Timestamp(average.idxmax())


def paired_robustness_checks(
    windows: pd.DataFrame,
    num_permutations: int = 20_000,
    seed: int = 2_453_743,
) -> pd.DataFrame:
    pairs = (
        ("AutoRidge", "SeasonalNaive"),
        ("DirectRidgeNWP", "SeasonalNaive"),
        ("DirectRidgeNWP", "AutoRidge"),
    )
    rows = []
    rng = np.random.default_rng(seed)
    for scenario in ("all", "stable", "variable"):
        source = windows if scenario == "all" else windows.loc[
            windows["scenario"] == scenario
        ]
        pivot = source.pivot(index="origin", columns="model", values="mae")
        for model_a, model_b in pairs:
            differences = (pivot[model_a] - pivot[model_b]).dropna().to_numpy()
            observed = float(np.mean(differences))
            signs = rng.choice(
                (-1.0, 1.0), size=(num_permutations, len(differences))
            )
            simulated = np.mean(signs * differences, axis=1)
            p_value = (np.count_nonzero(np.abs(simulated) >= abs(observed)) + 1) / (
                num_permutations + 1
            )
            lower, upper = np.quantile(differences, [0.1, 0.9])
            rows.append(
                {
                    "scenario": scenario,
                    "model_a": model_a,
                    "model_b": model_b,
                    "n_paired_windows": len(differences),
                    "mean_mae_difference_a_minus_b": observed,
                    "median_mae_difference_a_minus_b": float(
                        np.median(differences)
                    ),
                    "wins_a": int(np.count_nonzero(differences < 0)),
                    "wins_b": int(np.count_nonzero(differences > 0)),
                    "ties": int(np.count_nonzero(differences == 0)),
                    "paired_sign_flip_p_value": p_value,
                    "winsorized_10pct_mean_difference": float(
                        np.mean(np.clip(differences, lower, upper))
                    ),
                }
            )
    return pd.DataFrame(rows)


def plot_error_window(
    forecasts: pd.DataFrame,
    frame: pd.DataFrame,
    origin: pd.Timestamp,
    output_path: Path,
) -> None:
    selected = forecasts.loc[forecasts["origin"] == origin].copy()
    actual = selected.loc[selected["model"] == BASE_MODELS[0], ["ds", "y"]]
    nwp = frame.set_index("ds").loc[actual["ds"], "nwp_globalirrad"]

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(11, 7),
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
    )
    axes[0].plot(actual["ds"], actual["y"], color="black", lw=2, label="Actual")
    for model in BASE_MODELS:
        part = selected.loc[selected["model"] == model]
        axes[0].plot(part["ds"], part["y_pred"], lw=1.4, label=model)
    axes[0].set_ylabel("Power")
    axes[0].set_title(f"Highest-error variable-weather window (origin: {origin})")
    axes[0].grid(alpha=0.25)
    axes[0].legend(ncol=2)

    axes[1].plot(actual["ds"], nwp.to_numpy(), color="tab:orange")
    axes[1].set_ylabel("NWP GHI")
    axes[1].set_xlabel("Forecast time")
    axes[1].grid(alpha=0.25)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def package_versions() -> dict[str, str]:
    names = (
        "eneygyexpert",
        "pandas",
        "numpy",
        "matplotlib",
        "statsforecast",
        "mlforecast",
        "optuna",
        "scikit-learn",
        "scipy",
    )
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def plain_value(value):
    if is_dataclass(value):
        return plain_value(asdict(value))
    if isinstance(value, dict):
        return {str(key): plain_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain_value(item) for item in value]
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return f"{value.__class__.__module__}.{value.__class__.__name__}"


def current_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
            cwd=REPOSITORY_ROOT,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def save_outputs(result, frame: pd.DataFrame, output: Path, args) -> None:
    output.mkdir(parents=True, exist_ok=True)
    forecasts, weather, scenario, windows, threshold = summarize_results(result, frame)

    ranking = result.leaderboard.loc[
        result.leaderboard["model"].isin(BASE_MODELS)
    ].sort_values(["mae", "model"])
    ranking.insert(0, "validation_rank", range(1, len(ranking) + 1))
    overall = pd.concat(
        [result.test_results[name].summary for name in BASE_MODELS],
        ignore_index=True,
    ).sort_values(["mae", "model"])

    error_origin = choose_error_window(windows)
    error_forecasts = forecasts.loc[forecasts["origin"] == error_origin]
    robustness = paired_robustness_checks(windows)
    ranking.to_csv(output / "validation_ranking.csv", index=False)
    overall.to_csv(output / "test_overall.csv", index=False)
    weather.to_csv(output / "weather_scenarios.csv", index=False)
    scenario.to_csv(output / "scenario_metrics.csv", index=False)
    windows.to_csv(output / "window_metrics.csv", index=False)
    robustness.to_csv(output / "robustness_checks.csv", index=False)
    error_forecasts.to_csv(output / "highest_error_window.csv", index=False)
    plot_error_window(
        forecasts,
        frame,
        error_origin,
        output / "highest_error_window.png",
    )

    metadata = {
        "author": "2453743 周昕毅",
        "git_commit": current_commit(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "data_rows_after_cleaning": len(frame),
        "data_start": frame["ds"].min().isoformat(),
        "data_end": frame["ds"].max().isoformat(),
        "boundaries": {k: v.isoformat() for k, v in result.boundaries.items()},
        "inner_windows": result.inner_n_windows,
        "h": args.h,
        "step": args.step,
        "season_length": args.season_length,
        "num_samples": args.num_samples,
        "inner_min_history": args.inner_min_history,
        "scenario_rule": (
            "按每个测试窗口 nwp_globalirrad 相对五点中心滑动均值的平均偏差，"
            "再除以窗口峰值；阈值取验证窗口波动分数中位数，测试窗口不高于"
            "该阈值记为 stable，否则为 variable"
        ),
        "validation_roughness_median_threshold": threshold,
        "highest_error_window_origin": error_origin.isoformat(),
        "validation_winner": result.selected_model,
        "robustness_rule": (
            "按同一测试窗口配对比较 MAE；双侧符号翻转置换检验固定随机种子 "
            "2453743、重复 20000 次，另报告差值 10% 双侧缩尾均值"
        ),
        "model_parameters": {
            name: plain_value(model.get_params())
            if hasattr(model, "get_params")
            else {}
            for name, model in result.fixed_models.items()
        },
        "packages": package_versions(),
    }
    (output / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\nValidation ranking")
    print(ranking.to_string(index=False))
    print("\nOverall test metrics")
    print(overall.to_string(index=False))
    print("\nWeather-scenario metrics")
    print(scenario.to_string(index=False))
    print(f"\nOutputs: {output.resolve()}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "csv",
        nargs="?",
        default="dataset/PVOD/station00.csv",
        help="PVOD station CSV",
    )
    parser.add_argument("--output", default="../../coursework/q2/results")
    parser.add_argument("--h", type=int, default=96)
    parser.add_argument("--step", type=int, default=96)
    parser.add_argument("--season-length", type=int, default=96)
    parser.add_argument("--num-samples", type=int, default=3)
    parser.add_argument("--inner-min-history", type=int, default=7000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame = load_station(args.csv)
    data = build_data(frame)
    models = build_models(args.h, args.season_length, args.num_samples)
    result = train_validation_test(
        data,
        models,
        h=args.h,
        step_size=args.step,
        min_train_size=args.inner_min_history,
        seasonality=args.season_length,
        metric="mae",
        top_k=len(models),
        bounds=(0.0, None),
    )
    save_outputs(result, frame, Path(args.output), args)


if __name__ == "__main__":
    main()
