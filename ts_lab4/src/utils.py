from pathlib import Path
from typing import Optional

import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"
PLOTS_DIR = OUTPUT_DIR / "plots"
TABLES_DIR = OUTPUT_DIR / "tables"

for d in [OUTPUT_DIR, PLOTS_DIR, TABLES_DIR]:
    d.mkdir(parents=True, exist_ok=True)


def load_timeseries(
    file_name: str = "Oschadbank_3curr.xlsx",
    date_col: Optional[str] = None,
    sheet_name: int | str | None = 0,
) -> pd.DataFrame:
    path = DATA_DIR / file_name
    df = pd.read_excel(path, sheet_name=sheet_name)
    if date_col is None:
        date_col = df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce", dayfirst=True)
    df = df.dropna(subset=[date_col]).set_index(date_col).sort_index()
    num_df = df.select_dtypes(include="number").copy()
    num_df = num_df.ffill().bfill()
    return num_df


def save_table(df: pd.DataFrame, name: str) -> Path:
    path = TABLES_DIR / name
    df.to_csv(path, index=True)
    print(f"[INFO] saved table: {path}")
    return path


def save_plot(fig: plt.Figure, name: str) -> Path:
    path = PLOTS_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[INFO] saved plot: {path}")
    return path


def standardize(df: pd.DataFrame) -> pd.DataFrame:
    return (df - df.mean()) / df.std(ddof=0)


def set_plot_style() -> None:
    plt.rcParams["figure.figsize"] = (8, 4)
    plt.rcParams["axes.grid"] = True
    plt.rcParams["font.size"] = 10
