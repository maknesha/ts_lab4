from utils import load_timeseries
from analysis import analyze_real_timeseries
from synthetic import generate_synthetic_series, compare_real_synthetic


def main() -> None:
    df = load_timeseries()
    df = df[[df.columns[0]]]

    print("Loaded:", df.shape)

    result = analyze_real_timeseries(df)

    syn_df = generate_synthetic_series(df)
    comp = compare_real_synthetic(df, syn_df)

    print(result)
    print(comp)


if __name__ == "__main__":
    main()
