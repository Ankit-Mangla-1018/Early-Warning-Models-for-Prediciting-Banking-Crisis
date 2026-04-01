"""
composite_index.py
------------------
Constructs the Composite Index (CI) from selected leading indicators.
"""

import numpy as np
import pandas as pd


def build_composite_index(
    data: pd.DataFrame,
    selected_indicators: list,
    thresholds: dict,
    directions: dict,
    weights: dict = None,
) -> pd.Series:
    """
    Build a Composite Index by averaging binary signals from selected indicators.

    Parameters
    ----------
    data : pd.DataFrame
    selected_indicators : list of indicator column names
    thresholds : dict  {indicator: threshold}
    directions : dict  {indicator: 'above' | 'below'}
    weights : dict, optional  {indicator: weight} — equal weights if None

    Returns
    -------
    pd.Series : Composite Index (0 to 1)
    """
    signals = pd.DataFrame(index=data.index)

    for ind in selected_indicators:
        tau = thresholds[ind]
        direction = directions.get(ind, "above")
        if direction == "above":
            signals[ind] = (data[ind] > tau).astype(float)
        else:
            signals[ind] = (data[ind] < tau).astype(float)

    if weights:
        w = pd.Series(weights)[selected_indicators]
        w = w / w.sum()
        ci = signals.multiply(w.values, axis=1).sum(axis=1)
    else:
        ci = signals.mean(axis=1)

    return ci.rename("composite_index")


def ci_signal(ci: pd.Series, threshold: float = 0.5) -> pd.Series:
    """Convert Composite Index to binary crisis signal."""
    return (ci >= threshold).astype(int).rename("ci_signal")
