"""
evaluation.py
-------------
Performance metrics for early warning models.
"""

import numpy as np
import pandas as pd


def classification_report_ewm(y_true: pd.Series, y_pred: pd.Series, proba: np.ndarray = None) -> pd.DataFrame:
    """
    Full performance report for EWM binary predictions.

    Returns accuracy, Type I/II errors, NSR, RMSE (if proba given).
    """
    tp = ((y_pred == 1) & (y_true == 1)).sum()
    fp = ((y_pred == 1) & (y_true == 0)).sum()
    tn = ((y_pred == 0) & (y_true == 0)).sum()
    fn = ((y_pred == 0) & (y_true == 1)).sum()

    accuracy   = (tp + tn) / len(y_true)
    type1      = fn / (tp + fn) if (tp + fn) > 0 else np.nan
    type2      = fp / (fp + tn) if (fp + tn) > 0 else np.nan
    nsr        = type2 / (1 - type1) if (1 - type1) > 0 else np.nan
    precision  = tp / (tp + fp) if (tp + fp) > 0 else np.nan
    recall     = tp / (tp + fn) if (tp + fn) > 0 else np.nan

    metrics = {
        "Accuracy":        accuracy,
        "Type I Error":    type1,
        "Type II Error":   type2,
        "NSR":             nsr,
        "Precision":       precision,
        "Recall (Sensitivity)": recall,
        "True Positives":  tp,
        "False Positives": fp,
        "True Negatives":  tn,
        "False Negatives": fn,
    }

    if proba is not None:
        rmse = np.sqrt(np.mean((proba - y_true.values) ** 2))
        metrics["RMSE"] = rmse

    return pd.DataFrame.from_dict(metrics, orient="index", columns=["Value"])
