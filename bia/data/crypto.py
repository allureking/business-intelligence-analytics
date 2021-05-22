"""Bitcoin price and sentiment data loading.

Downloads BTC-USD daily OHLCV from Yahoo Finance via yfinance and
generates synthetic social-media sentiment scores that correlate
with price returns (simulating VADER analysis of Twitter data).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import yfinance as yf

from bia.config import CryptoConfig

logger = logging.getLogger(__name__)


def load_crypto_data(cfg: CryptoConfig) -> pd.DataFrame:
    """Load Bitcoin price data and generate synthetic sentiment scores.

    The sentiment scores simulate daily aggregated VADER compound
    scores from social media posts.  They are derived from normalized
    daily returns with added Gaussian noise so that a meaningful but
    imperfect correlation exists for analysis.

    Returns:
        DataFrame with columns: Date, Open, High, Low, Close, Volume,
        daily_return, sentiment_score.
    """
    logger.info("Downloading %s data (%s to %s)", cfg.ticker, cfg.start_date, cfg.end_date)
    df = yf.download(cfg.ticker, start=cfg.start_date, end=cfg.end_date, progress=False)

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.reset_index()
    df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)
    df = df.sort_values("Date").reset_index(drop=True)

    # Daily returns
    df["daily_return"] = df["Close"].pct_change()

    # Synthetic sentiment: normalized return + noise
    df["sentiment_score"] = _generate_synthetic_sentiment(
        df["daily_return"], noise_std=cfg.sentiment_noise_std
    )

    df = df.dropna(subset=["daily_return", "sentiment_score"]).reset_index(drop=True)
    logger.info("Crypto dataset: %d trading days", len(df))
    return df


def _generate_synthetic_sentiment(
    returns: pd.Series, noise_std: float = 0.15
) -> pd.Series:
    """Create synthetic VADER-like sentiment from price returns.

    Maps returns to [-1, 1] range and adds Gaussian noise to
    simulate imperfect social-media sentiment measurement.
    """
    np.random.seed(42)
    # Normalize returns to roughly [-1, 1]
    normalized = returns / returns.std() * 0.3
    noise = np.random.normal(0, noise_std, size=len(returns))
    sentiment = np.clip(normalized + noise, -1, 1)
    return sentiment
