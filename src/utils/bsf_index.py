"""
bsf_index.py
------------
Banking Sector Fragility (BSF) Index construction and crisis dating.
"""

import numpy as np
import pandas as pd


def compute_bsf_index(data: pd.DataFrame, variables: list) -> pd.Series:
    """
    Compute the Banking Sector Fragility (BSF) Index as a standardized
    composite of banking stress variables.

    Parameters
    ----------
    data : pd.DataFrame
    variables : list of column names to include

    Returns
    -------
    pd.Series : BSF Index
    """
    standardized = (data[variables] - data[variables].mean()) / data[variables].std()
    bsf = standardized.mean(axis=1)
    return bsf.rename("bsf_index")


def date_crises(
    bsf: pd.Series,
    method: str = "percentile",
    threshold: float = 0.90,
    window: int = 4,
) -> pd.Series:
    """
    Identify crisis periods from the BSF index.

    Parameters
    ----------
    bsf : pd.Series
        Banking Sector Fragility Index
    method : str
        'percentile' — crisis if BSF > given percentile
        'std'        — crisis if BSF > mean + k*std (set threshold=k)
    threshold : float
        Percentile (0-1) or std multiplier
    window : int
        Minimum quarters to be classified as a crisis episode

    Returns
    -------
    pd.Series : Binary crisis indicator (1 = crisis, 0 = tranquil)
    """
    if method == "percentile":
        cutoff = bsf.quantile(threshold)
    elif method == "std":
        cutoff = bsf.mean() + threshold * bsf.std()
    else:
        raise ValueError("method must be 'percentile' or 'std'")

    raw_crisis = (bsf > cutoff).astype(int)

    # Apply minimum window filter
    crisis = raw_crisis.copy()
    i = 0
    values = raw_crisis.values
    filtered = np.zeros_like(values)
    while i < len(values):
        if values[i] == 1:
            j = i
            while j < len(values) and values[j] == 1:
                j += 1
            if (j - i) >= window:
                filtered[i:j] = 1
            i = j
        else:
            i += 1

    return pd.Series(filtered, index=bsf.index, name="crisis")


def build_precrisis_indicator(crisis: pd.Series, horizon: int = 8) -> pd.Series:
    """
    Build a pre-crisis indicator: equals 1 in the h quarters leading up to a crisis.

    Parameters
    ----------
    crisis : pd.Series — binary crisis dates
    horizon : int      — forecast horizon in quarters

    Returns
    -------
    pd.Series : Binary pre-crisis indicator
    """
    precrisis = crisis.copy().rename("precrisis")
    for i in range(1, horizon + 1):
        precrisis = precrisis | crisis.shift(-i).fillna(0).astype(int)
    # Remove crisis period itself from pre-crisis
    precrisis = (precrisis.astype(int) & (1 - crisis)).astype(int)
    return precrisis
