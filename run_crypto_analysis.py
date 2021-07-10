"""Entry point for Bitcoin social-media sentiment analysis.

Usage:
    python run_crypto_analysis.py [--config config/default.yaml]
"""

from __future__ import annotations

import argparse
import logging

from bia.config import load_config
from bia.data.crypto import load_crypto_data
from bia.analysis.sentiment import (
    compute_correlation,
    lagged_correlation,
    rolling_correlation,
    sentiment_distribution,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def main(config_path: str | None = None) -> None:
    _, crypto_cfg, _ = load_config(config_path)
    df = load_crypto_data(crypto_cfg)

    # Sentiment distribution
    logger.info("=== Sentiment Distribution ===")
    dist = sentiment_distribution(df)
    for key, val in dist.items():
        logger.info("  %s: %.4f", key, val)

    # Correlation analysis
    logger.info("\n=== Correlation Analysis ===")
    result = compute_correlation(df)
    logger.info("  Pearson:  r=%.4f, p=%.4f", result.pearson_r, result.pearson_p)
    logger.info("  Spearman: r=%.4f, p=%.4f", result.spearman_r, result.spearman_p)

    # Rolling correlation
    logger.info("\n=== Rolling Correlation ===")
    rolling_df = rolling_correlation(df, window=crypto_cfg.rolling_window)
    valid = rolling_df["rolling_corr"].dropna()
    logger.info(
        "  Mean: %.4f, Std: %.4f, Range: [%.4f, %.4f]",
        valid.mean(), valid.std(), valid.min(), valid.max(),
    )

    # Lagged correlation
    logger.info("\n=== Lagged Cross-Correlation ===")
    lag_df = lagged_correlation(df, max_lag=crypto_cfg.max_lag_days)
    logger.info("Lag results:\n%s", lag_df.to_string(index=False))

    # Price summary
    logger.info("\n=== Price Summary ===")
    logger.info("  Start: $%.2f", df["Close"].iloc[0])
    logger.info("  End:   $%.2f", df["Close"].iloc[-1])
    logger.info("  High:  $%.2f", df["Close"].max())
    logger.info("  Low:   $%.2f", df["Close"].min())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run crypto sentiment analysis")
    parser.add_argument("--config", default=None, help="Path to YAML config")
    args = parser.parse_args()
    main(args.config)
