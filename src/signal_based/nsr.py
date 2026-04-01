"""
nsr.py
------
Noise-to-Signal Ratio (NSR) computation for signal-based early warning models.

Based on: Kaminsky et al. (1998) and Lang et al. (2018)
"""

import numpy as np
import pandas as pd
from typing import Tuple


def compute_contingency(signal: pd.Series, crisis: pd.Series) -> dict:
    """
    Compute the contingency matrix for a binary signal and crisis indicator.

    Parameters
    ----------
    signal : pd.Series
        Binary signal (1 = warning issued, 0 = no warning)
    crisis : pd.Series
        Binary crisis indicator (1 = pre-crisis, 0 = tranquil)

    Returns
    -------
    dict with TP, FP, TN, FN counts
    """
    tp = ((signal == 1) & (crisis == 1)).sum()
    fp = ((signal == 1) & (crisis == 0)).sum()
    tn = ((signal == 0) & (crisis == 0)).sum()
    fn = ((signal == 0) & (crisis == 1)).sum()
    return {"TP": tp, "FP": fp, "TN": tn, "FN": fn}


def noise_to_signal_ratio(signal: pd.Series, crisis: pd.Series) -> float:
    """
    Compute the Noise-to-Signal Ratio (NSR).

    NSR = (FP / (FP + TN)) / (TP / (TP + FN))
        = Type II Error Rate / (1 - Type I Error Rate)

    A lower NSR indicates a better signal.

    Parameters
    ----------
    signal : pd.Series
        Binary signal series
    crisis : pd.Series
        Binary crisis indicator

    Returns
    -------
    float : NSR value (lower is better; NSR < 1 implies useful signal)
    """
    cm = compute_contingency(signal, crisis)
    tp, fp, tn, fn = cm["TP"], cm["FP"], cm["TN"], cm["FN"]

    # Avoid division by zero
    type1 = fn / (tp + fn) if (tp + fn) > 0 else 1.0
    type2 = fp / (fp + tn) if (fp + tn) > 0 else 1.0

    nsr = type2 / (1 - type1) if (1 - type1) > 0 else np.inf
    return nsr


def find_optimal_threshold(
    indicator: pd.Series,
    crisis: pd.Series,
    n_thresholds: int = 100,
    direction: str = "above",
) -> Tuple[float, float]:
    """
    Find the threshold that minimizes NSR for a given indicator.

    Parameters
    ----------
    indicator : pd.Series
        Continuous macroeconomic indicator
    crisis : pd.Series
        Binary crisis indicator
    n_thresholds : int
        Number of threshold candidates to evaluate
    direction : str
        'above' — signal fires when indicator > threshold (e.g., credit growth)
        'below' — signal fires when indicator < threshold (e.g., capital ratio)

    Returns
    -------
    (optimal_threshold, min_nsr)
    """
    thresholds = np.linspace(indicator.quantile(0.1), indicator.quantile(0.9), n_thresholds)
    best_threshold, best_nsr = None, np.inf

    for tau in thresholds:
        if direction == "above":
            signal = (indicator > tau).astype(int)
        else:
            signal = (indicator < tau).astype(int)

        nsr = noise_to_signal_ratio(signal, crisis)
        if nsr < best_nsr:
            best_nsr = nsr
            best_threshold = tau

    return best_threshold, best_nsr


def evaluate_all_indicators(
    data: pd.DataFrame,
    crisis_col: str,
    direction_map: dict = None,
    n_thresholds: int = 100,
) -> pd.DataFrame:
    """
    Evaluate NSR for all indicator columns and rank by NSR.

    Parameters
    ----------
    data : pd.DataFrame
        DataFrame with indicator columns and a crisis column
    crisis_col : str
        Name of the binary crisis column
    direction_map : dict, optional
        {indicator_name: 'above'/'below'} — defaults to 'above' for all
    n_thresholds : int
        Threshold grid size

    Returns
    -------
    pd.DataFrame with columns: indicator, threshold, NSR, type1_error, type2_error
    """
    crisis = data[crisis_col]
    indicators = [c for c in data.columns if c != crisis_col]
    results = []

    for ind in indicators:
        direction = "above"
        if direction_map and ind in direction_map:
            direction = direction_map[ind]

        tau, nsr = find_optimal_threshold(data[ind], crisis, n_thresholds, direction)

        if direction == "above":
            signal = (data[ind] > tau).astype(int)
        else:
            signal = (data[ind] < tau).astype(int)

        cm = compute_contingency(signal, crisis)
        tp, fp, tn, fn = cm["TP"], cm["FP"], cm["TN"], cm["FN"]
        type1 = fn / (tp + fn) if (tp + fn) > 0 else np.nan
        type2 = fp / (fp + tn) if (fp + tn) > 0 else np.nan

        results.append({
            "indicator": ind,
            "threshold": tau,
            "NSR": nsr,
            "type1_error": type1,
            "type2_error": type2,
            "direction": direction,
        })

    df = pd.DataFrame(results).sort_values("NSR").reset_index(drop=True)
    return df
