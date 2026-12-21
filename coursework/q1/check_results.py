"""Validate saved forecasts, calculate the requested table and plot one window."""

from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "results"
MODELS = ["SeasonalNaive", "AutoRidge"]


def main():
    validation = pd.read_csv(OUTPUT / "validation_scores.csv")
    testing = pd.read_csv(OUTPUT / "test_comparison_scores.csv")
    forecasts = pd.read_csv(OUTPUT / "test_comparison_forecasts.csv", parse_dates=["ds", "origin"])
    validation = validation.sort_values(["mae", "model"]).reset_index(drop=True)
    validation["validation_rank"] = np.arange(1, len(validation) + 1)
    validation[["validation_rank", *[c for c in validation if c != "validation_rank"]]].to_csv(OUTPUT / "validation_ranking.csv", index=False)
    testing.loc[testing.model.isin(MODELS)].sort_values(["mae", "model"]).to_csv(OUTPUT / "test_overall.csv", index=False)
    rows = []
    indexed = {}
    for model in MODELS:
        group = forecasts[forecasts.model == model].sort_values(["origin", "ds"])
        assert len(group) == 32 * 96
        assert group.groupby("origin").size().eq(96).all()
        assert np.isfinite(group[["y", "y_pred"]].to_numpy()).all()
        assert (group.ds > group.origin).all()
        assert not group.duplicated(["unique_id", "origin", "ds"]).any()
        indexed[model] = group.set_index(["unique_id", "origin", "ds"])
        score = testing[testing.model == model].iloc[0]
        mae = (group.y - group.y_pred).abs().mean()
        rmse = np.sqrt(((group.y - group.y_pred) ** 2).mean())
        np.testing.assert_allclose([mae, rmse], [score.mae, score.rmse], rtol=1e-10)
        val_forecast = pd.read_csv(OUTPUT / f"validation_{model}.csv")
        val = validation[validation.model == model].iloc[0]
        np.testing.assert_allclose((val_forecast.y - val_forecast.y_pred).abs().mean(), val.mae, rtol=1e-10)
        rows.append(dict(model=model, validation_rank=int(val.validation_rank),
                         validation_mae=val.mae, validation_rmse=val.rmse,
                         test_mae=mae, test_rmse=rmse,
                         test_mean_mase=score.mean_mase,
                         test_windows=int(score.n_origins), test_points=len(group)))
    pd.testing.assert_index_equal(indexed[MODELS[0]].index, indexed[MODELS[1]].index)
    np.testing.assert_allclose(indexed[MODELS[0]].y, indexed[MODELS[1]].y)
    table = pd.DataFrame(rows).sort_values("validation_rank")
    table.to_csv(OUTPUT / "q1_metrics.csv", index=False)

    origin = pd.Timestamp(pd.read_csv(OUTPUT / "plotted_test_windows.csv").origin.iloc[0])
    figure, ax = plt.subplots(figsize=(11, 4.3), layout="constrained")
    colors = {"SeasonalNaive": "#D27A20", "AutoRidge": "#2676B8"}
    window = forecasts[(forecasts.origin == origin) & forecasts.model.isin(MODELS)]
    actual = window[window.model == MODELS[0]].sort_values("ds")
    ax.plot(actual.ds, actual.y, label="Observed", color="#20252B", linewidth=2.1)
    for model in MODELS:
        pred = window[window.model == model].sort_values("ds")
        ax.plot(pred.ds, pred.y_pred, label=model, color=colors[model], linewidth=1.6, linestyle="--" if model == "SeasonalNaive" else "-")
    ax.set(title=f"PVOD station00 | 96-step forecast | origin: {origin}",
           ylabel="Power (original dataset units)", xlabel="Time (dataset timestamps)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%H:%M"))
    ax.grid(alpha=.2)
    ax.legend(ncol=3, frameon=False)
    figure.savefig(OUTPUT / "q1_power_comparison.png", dpi=180)
    plt.close(figure)
    window.to_csv(OUTPUT / "q1_plot_data.csv", index=False)
    summary = {"status": "passed", "models": MODELS, "checks": [
        "32 complete test windows per model, 96 finite values per window",
        "same timestamps and truth across models", "all target times after origin",
        "validation MAE and test MAE/RMSE recomputed from saved forecasts"],
        "plot_origin": str(origin)}
    (OUTPUT / "verification.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(table.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    OUTPUT = parser.parse_args().output.resolve()
    main()
