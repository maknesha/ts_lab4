import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf

from utils import save_table, save_plot, set_plot_style


def analyze_real_timeseries(df: pd.DataFrame) -> pd.DataFrame:
    set_plot_style()

    series_name = df.columns[0]
    s = df[series_name].dropna()

    fig, ax = plt.subplots()
    s.plot(ax=ax)
    ax.set_title(f"Real series: {series_name}")
    save_plot(fig, "real_series.png")

    stats = pd.DataFrame(
        {
            "mean": [s.mean()],
            "std": [s.std(ddof=0)],
            "min": [s.min()],
            "max": [s.max()],
            "skew": [s.skew()],
            "kurtosis": [s.kurtosis()],
        },
        index=[series_name],
    )
    save_table(stats, "real_stats.csv")

    res = adfuller(s, autolag="AIC")
    adf_df = pd.DataFrame(
        {
            "adf_stat": [res[0]],
            "p_value": [res[1]],
            "n_lags": [res[2]],
            "n_obs": [res[3]],
        },
        index=[series_name],
    )
    save_table(adf_df, "adf_stats.csv")

    stl = STL(s, period=12, robust=True)
    stl_res = stl.fit()
    fig = stl_res.plot()
    fig.suptitle(f"STL decomposition: {series_name}")
    save_plot(fig, "stl.png")

    fig_acf, ax_acf = plt.subplots()
    plot_acf(s, ax=ax_acf, lags=24)
    ax_acf.set_title(f"ACF: {series_name}")
    save_plot(fig_acf, "acf.png")

    return pd.concat([stats, adf_df], axis=1)
