"""Plots for the selected error case; measured weather is diagnostic only."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot_error_case(window, weather, models, output):
    actual = window.loc[window.model == models[0]].sort_values('ds')
    fig, (power_ax, weather_ax) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    power_ax.plot(actual.ds, actual.y, color='black', linewidth=2, label='Actual')
    for model in models:
        part = window.loc[window.model == model].sort_values('ds')
        power_ax.plot(part.ds, part.y_pred, label=model, alpha=.85)
    power_ax.set_title(f'Largest mean window MAE | {actual.unique_id.iloc[0]} | origin {actual.origin.iloc[0]}')
    power_ax.set_ylabel('Power (source data unit)')
    power_ax.legend()
    for column in ('nwp_globalirrad', 'lmd_totalirrad'):
        if column in weather:
            weather_ax.plot(weather.ds, weather[column], label=column)
    weather_ax.set_ylabel('Irradiance (source values)')
    weather_ax.set_xlabel('Dataset timestamp; timezone not inferred')
    weather_ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output / 'worst_window.png', dpi=180)
    plt.close(fig)