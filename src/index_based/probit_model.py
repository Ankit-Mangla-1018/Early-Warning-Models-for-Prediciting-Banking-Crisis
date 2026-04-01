"""
probit_model.py
---------------
Multivariate Probit Regression for crisis probability estimation.
"""

import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score
from typing import Optional


class ProbitModel:
    """
    Multivariate Probit Regression for binary crisis prediction.

    P(Y=1 | X) = Φ(Xβ)  where Φ is the standard normal CDF
    """

    def __init__(self):
        self.coef_ = None
        self.intercept_ = None
        self.feature_names_ = None

    def _log_likelihood(self, beta: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
        xb = X @ beta
        ll = np.sum(y * np.log(norm.cdf(xb) + 1e-12) +
                    (1 - y) * np.log(1 - norm.cdf(xb) + 1e-12))
        return -ll  # negative for minimization

    def fit(self, X: pd.DataFrame, y: pd.Series):
        """
        Fit the probit model using maximum likelihood estimation.

        Parameters
        ----------
        X : pd.DataFrame — feature matrix (indicators)
        y : pd.Series   — binary crisis label (1 = pre-crisis, 0 = tranquil)
        """
        self.feature_names_ = list(X.columns)
        X_arr = np.column_stack([np.ones(len(X)), X.values])
        y_arr = y.values

        beta0 = np.zeros(X_arr.shape[1])
        result = minimize(
            self._log_likelihood,
            beta0,
            args=(X_arr, y_arr),
            method="BFGS",
            options={"maxiter": 1000},
        )
        self.intercept_ = result.x[0]
        self.coef_ = result.x[1:]
        self._result = result
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return P(crisis=1 | X) for each observation."""
        X_arr = np.column_stack([np.ones(len(X)), X.values])
        beta = np.concatenate([[self.intercept_], self.coef_])
        return norm.cdf(X_arr @ beta)

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        """Return binary predictions."""
        return (self.predict_proba(X) >= threshold).astype(int)

    def rmse(self, X: pd.DataFrame, y: pd.Series) -> float:
        """Compute RMSE between predicted probabilities and actual labels."""
        proba = self.predict_proba(X)
        return float(np.sqrt(np.mean((proba - y.values) ** 2)))

    def auroc(self, X: pd.DataFrame, y: pd.Series) -> float:
        """Compute Area Under ROC Curve."""
        proba = self.predict_proba(X)
        return roc_auc_score(y.values, proba)

    def summary(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        """Return a summary table of coefficients."""
        names = ["intercept"] + self.feature_names_
        coefs = np.concatenate([[self.intercept_], self.coef_])
        proba = self.predict_proba(X)

        rmse = self.rmse(X, y)
        auc = self.auroc(X, y)

        print(f"\nProbit Model Summary")
        print(f"{'='*40}")
        print(f"RMSE         : {rmse:.4f}")
        print(f"AUROC        : {auc:.4f}")
        print(f"Observations : {len(y)}")
        print(f"Crisis obs   : {y.sum()} ({100*y.mean():.1f}%)")
        print(f"{'='*40}\n")

        return pd.DataFrame({"variable": names, "coefficient": coefs})
