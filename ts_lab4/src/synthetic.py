import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from utils import save_table, save_plot, set_plot_style


def generate_synthetic_series(
    real_df: pd.DataFrame, n_steps: int | None = None, random_state: int = 42
) -> pd.DataFrame:
    if n_steps is None:
        n_steps = len(real_df)
    rng = np.random.default_rng(random_state)
    data = {}

    for col in real_df.columns:
        s = real_df[col].dropna()
        mu = s.mean()
        var = s.var(ddof=0)
        acf1 = s.autocorr(lag=1)
        if np.isnan(acf1):
            acf1 = 0.0
        phi = float(np.clip(acf1, -0.99, 0.99))
        sigma2 = float(max(var * (1 - phi**2), 1e-8))
        eps = rng.normal(0.0, np.sqrt(sigma2), size=n_steps)
        x = np.empty(n_steps)
        x[0] = s.iloc[0]
        for t in range(1, n_steps):
            x[t] = mu + phi * (x[t - 1] - mu) + eps[t]
        data[col] = x

    syn_df = pd.DataFrame(data, index=real_df.index[:n_steps])
    return syn_df


def compare_real_synthetic(
    real_df: pd.DataFrame, syn_df: pd.DataFrame
) -> pd.DataFrame:
    set_plot_style()
    rows = []

    for col in real_df.columns:
        r = real_df[col].dropna()
        s = syn_df[col].dropna()
        rows.append(
            {
                "series": col,
                "mean_real": r.mean(),
                "mean_syn": s.mean(),
                "std_real": r.std(ddof=0),
                "std_syn": s.std(ddof=0),
                "acf1_real": r.autocorr(lag=1),
                "acf1_syn": s.autocorr(lag=1),
            }
        )

        fig, ax = plt.subplots()
        r.plot(ax=ax, label="real")
        s.plot(ax=ax, label="synthetic")
        ax.set_title(col)
        ax.legend()
        save_plot(fig, f"real_vs_syn_{col}.png")

    comp_df = pd.DataFrame(rows).set_index("series")
    save_table(comp_df, "real_vs_synthetic_stats.csv")
    return comp_df
