"""Bitcoin social-media sentiment analysis.

Computes correlations between daily sentiment scores and Bitcoin
price returns using Pearson/Spearman metrics, rolling windows,
and lagged cross-correlation to quantify lead/lag relationships.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

from bia.config import CryptoConfig

logger = logging.getLogger(__name__)


@dataclass
class CorrelationResult:
    """Container for correlation analysis results."""

    pearson_r: float
    pearson_p: float
    spearman_r: float
    spearman_p: float


def compute_correlation(df: pd.DataFrame) -> CorrelationResult:
    """Compute Pearson and Spearman correlation between sentiment and return.

    Returns:
        CorrelationResult with r-values and p-values.
    """
    valid = df.dropna(subset=["sentiment_score", "daily_return"])
    pearson_r, pearson_p = sp_stats.pearsonr(
        valid["sentiment_score"], valid["daily_return"]
    )
    spearman_r, spearman_p = sp_stats.spearmanr(
        valid["sentiment_score"], valid["daily_return"]
    )
    result = CorrelationResult(
        pearson_r=pearson_r,
        pearson_p=pearson_p,
        spearman_r=spearman_r,
        spearman_p=spearman_p,
    )
    logger.info(
        "Correlation — Pearson: %.4f (p=%.4f), Spearman: %.4f (p=%.4f)",
        pearson_r, pearson_p, spearman_r, spearman_p,
    )
    return result


def rolling_correlation(
    df: pd.DataFrame, window: int = 30
) -> pd.DataFrame:
    """Compute rolling Pearson correlation between sentiment and return.

    Returns:
        DataFrame with Date and rolling_corr columns.
    """
    rolling = (
        df[["sentiment_score", "daily_return"]]
        .rolling(window=window)
        .corr()
    )
    # Extract sentiment-return correlation from the rolling matrix
    corr_values = []
    for i in range(len(df)):
        try:
            idx = (i, "sentiment_score")
            val = rolling.loc[idx, "daily_return"]
            corr_values.append(val)
        except (KeyError, IndexError):
            corr_values.append(np.nan)

    result = pd.DataFrame({
        "Date": df["Date"].values,
        "rolling_corr": corr_values,
    })
    logger.info("Rolling %d-day correlation computed", window)
    return result


def lagged_correlation(
    df: pd.DataFrame, max_lag: int = 7
) -> pd.DataFrame:
    """Compute cross-correlation at different lags (sentiment leads price).

    A positive lag means sentiment on day t is correlated with return
    on day t+lag (sentiment leads).

    Returns:
        DataFrame with lag, correlation, p_value columns.
    """
    results = []
    for lag in range(max_lag + 1):
        if lag == 0:
            s = df["sentiment_score"]
            r = df["daily_return"]
        else:
            s = df["sentiment_score"].iloc[:-lag]
            r = df["daily_return"].iloc[lag:]

        valid_mask = s.notna() & r.notna()
        if valid_mask.sum() > 10:
            corr, pval = sp_stats.pearsonr(
                s[valid_mask].values, r[valid_mask].values
            )
        else:
            corr, pval = np.nan, np.nan

        results.append({"lag": lag, "correlation": corr, "p_value": pval})

    result_df = pd.DataFrame(results)
    logger.info("Lagged correlation computed (0 to %d days)", max_lag)
    return result_df


def sentiment_distribution(df: pd.DataFrame) -> dict:
    """Compute summary statistics of sentiment scores."""
    scores = df["sentiment_score"].dropna()
    return {
        "mean": scores.mean(),
        "std": scores.std(),
        "median": scores.median(),
        "min": scores.min(),
        "max": scores.max(),
        "positive_pct": (scores > 0).mean() * 100,
        "negative_pct": (scores < 0).mean() * 100,
    }
