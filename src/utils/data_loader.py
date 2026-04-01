"""
data_loader.py
--------------
Data loading, cleaning, and preprocessing for EWM project.
Handles 33 macroeconomic variables across the 2004-2022 sample period.
"""

import numpy as np
import pandas as pd
from pathlib import Path

RAW_DATA_DIR = Path(__file__).parents[2] / "data" / "raw"
PROCESSED_DATA_DIR = Path(__file__).parents[2] / "data" / "processed"


# ── 1. LOADING ────────────────────────────────────────────────────────────────

def load_raw(filename: str) -> pd.DataFrame:
    """
    Load a raw CSV from data/raw/.
    Expects a 'date' column parseable as quarterly periods (e.g., '2004Q1').
    """
    path = RAW_DATA_DIR / filename
    df = pd.read_csv(path, parse_dates=["date"])
    df["date"] = pd.PeriodIndex(df["date"].dt.to_period("Q"))
    df = df.set_index("date").sort_index()
    return df


# ── 2. CLEANING ───────────────────────────────────────────────────────────────

def drop_high_missing(df: pd.DataFrame, threshold: float = 0.30) -> pd.DataFrame:
    """Drop columns with more than `threshold` fraction of missing values."""
    missing_frac = df.isnull().mean()
    to_keep = missing_frac[missing_frac <= threshold].index.tolist()
    dropped = missing_frac[missing_frac > threshold].index.tolist()
    if dropped:
        print(f"Dropped {len(dropped)} columns with >{threshold*100:.0f}% missing: {dropped}")
    return df[to_keep]


def fill_missing(df: pd.DataFrame, method: str = "linear") -> pd.DataFrame:
    """
    Interpolate missing values.
    method: 'linear' | 'ffill' | 'bfill'
    """
    if method == "linear":
        return df.interpolate(method="linear", limit_direction="both")
    elif method == "ffill":
        return df.fillna(method="ffill").fillna(method="bfill")
    elif method == "bfill":
        return df.fillna(method="bfill").fillna(method="ffill")
    else:
        raise ValueError(f"Unknown method: {method}")


def remove_outliers(df: pd.DataFrame, z_threshold: float = 4.0) -> pd.DataFrame:
    """
    Winsorize extreme values beyond z_threshold standard deviations.
    Replaces with the boundary value rather than dropping rows.
    """
    df_clean = df.copy()
    for col in df_clean.select_dtypes(include=np.number).columns:
        mean, std = df_clean[col].mean(), df_clean[col].std()
        lower = mean - z_threshold * std
        upper = mean + z_threshold * std
        df_clean[col] = df_clean[col].clip(lower=lower, upper=upper)
    return df_clean


# ── 3. TRANSFORMATIONS ────────────────────────────────────────────────────────

def standardize(df: pd.DataFrame, cols: list = None) -> pd.DataFrame:
    """Z-score standardize selected (or all numeric) columns."""
    df_out = df.copy()
    cols = cols or df_out.select_dtypes(include=np.number).columns.tolist()
    df_out[cols] = (df_out[cols] - df_out[cols].mean()) / df_out[cols].std()
    return df_out


def add_yoy_change(df: pd.DataFrame, cols: list, periods: int = 4) -> pd.DataFrame:
    """Add year-over-year (4-quarter) percentage change columns."""
    df_out = df.copy()
    for col in cols:
        df_out[f"{col}_yoy"] = df_out[col].pct_change(periods=periods) * 100
    return df_out


def add_lag(df: pd.DataFrame, cols: list, lags: list = [1, 2, 4]) -> pd.DataFrame:
    """Add lagged versions of selected columns."""
    df_out = df.copy()
    for col in cols:
        for lag in lags:
            df_out[f"{col}_lag{lag}"] = df_out[col].shift(lag)
    return df_out


def hp_filter_gap(series: pd.Series, lamb: float = 1600) -> pd.Series:
    """
    Compute the HP-filtered cyclical gap of a series.
    Useful for credit-to-GDP gap, house price gap, etc.

    Parameters
    ----------
    series : pd.Series
    lamb   : float — smoothing parameter (1600 for quarterly data)

    Returns
    -------
    pd.Series : cyclical component (actual - trend)
    """
    from statsmodels.tsa.filters.hp_filter import hpfilter
    cycle, trend = hpfilter(series.dropna(), lamb=lamb)
    gap = pd.Series(cycle, index=series.dropna().index, name=f"{series.name}_gap")
    return gap.reindex(series.index)


# ── 4. FULL PIPELINE ──────────────────────────────────────────────────────────

INDICATOR_CATEGORIES = {
    "credit": [
        "credit_to_gdp",
        "private_credit_growth",
        "bank_credit_growth",
    ],
    "banking": [
        "capital_adequacy_ratio",
        "npl_ratio",
        "loan_to_deposit",
        "roa",
        "roe",
        "liquid_assets_ratio",
    ],
    "macro": [
        "gdp_growth",
        "inflation",
        "current_account_gdp",
        "govt_debt_gdp",
        "house_price_growth",
        "equity_price_growth",
        "real_interest_rate",
        "exchange_rate_change",
    ],
    "external": [
        "fdi_gdp",
        "external_debt_gdp",
        "import_growth",
        "export_growth",
    ],
}

ALL_INDICATORS = [ind for group in INDICATOR_CATEGORIES.values() for ind in group]


def run_preprocessing_pipeline(
    filename: str,
    crisis_col: str = "crisis",
    missing_threshold: float = 0.30,
    lag_cols: list = None,
    yoy_cols: list = None,
    hp_cols: list = None,
    save: bool = True,
) -> pd.DataFrame:
    """
    Full preprocessing pipeline:
      load → drop high-missing → interpolate → winsorize
      → add lags → add YoY changes → HP gaps → save

    Parameters
    ----------
    filename         : raw CSV filename
    crisis_col       : name of binary crisis column
    missing_threshold: max allowed missing fraction per column
    lag_cols         : columns to lag (default: all indicators)
    yoy_cols         : columns for YoY % change
    hp_cols          : columns for HP-filter gap
    save             : whether to save processed output to data/processed/

    Returns
    -------
    pd.DataFrame : fully processed dataset
    """
    print(f"Loading {filename}...")
    df = load_raw(filename)

    # Separate crisis column
    crisis = df[[crisis_col]] if crisis_col in df.columns else None
    feature_df = df.drop(columns=[crisis_col], errors="ignore")

    print("Dropping high-missing columns...")
    feature_df = drop_high_missing(feature_df, threshold=missing_threshold)

    print("Interpolating missing values...")
    feature_df = fill_missing(feature_df, method="linear")

    print("Winsorizing outliers...")
    feature_df = remove_outliers(feature_df, z_threshold=4.0)

    # Optional transformations
    if yoy_cols:
        print(f"Adding YoY changes for: {yoy_cols}")
        feature_df = add_yoy_change(feature_df, yoy_cols)

    if hp_cols:
        print(f"Computing HP-filter gaps for: {hp_cols}")
        for col in hp_cols:
            if col in feature_df.columns:
                feature_df[f"{col}_gap"] = hp_filter_gap(feature_df[col])

    if lag_cols:
        print(f"Adding lags for: {lag_cols}")
        feature_df = add_lag(feature_df, lag_cols, lags=[1, 2, 4])

    # Re-attach crisis label
    if crisis is not None:
        feature_df = feature_df.join(crisis, how="left")

    # Drop rows with remaining NaNs (from lags)
    n_before = len(feature_df)
    feature_df = feature_df.dropna()
    print(f"Dropped {n_before - len(feature_df)} rows with NaN after transforms. "
          f"Final shape: {feature_df.shape}")

    if save:
        out_path = PROCESSED_DATA_DIR / filename.replace(".csv", "_processed.csv")
        feature_df.to_csv(out_path)
        print(f"Saved to {out_path}")

    return feature_df


if __name__ == "__main__":
    # Example usage
    df = run_preprocessing_pipeline(
        filename="macro_indicators.csv",
        crisis_col="crisis",
        yoy_cols=["credit_to_gdp", "house_price_growth"],
        hp_cols=["credit_to_gdp"],
        lag_cols=["capital_adequacy_ratio", "npl_ratio", "loan_to_deposit"],
        save=True,
    )
    print(df.head())
