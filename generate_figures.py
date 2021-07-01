"""Generate all visualization images for portfolio and demo pages.

Usage:
    python generate_figures.py [--output-dir figures]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

from bia.config import load_config
from bia.data.taxi import load_taxi_data
from bia.data.crypto import load_crypto_data
from bia.analysis.geospatial import top_pickup_zones, top_corridors
from bia.analysis.temporal import hourly_profile, weekly_heatmap
from bia.analysis.sentiment import (
    compute_correlation,
    lagged_correlation,
    rolling_correlation,
)
from bia.visualization.plots import (
    plot_correlation_scatter,
    plot_fare_distribution,
    plot_hourly_pattern,
    plot_lagged_correlation,
    plot_price_sentiment,
    plot_rolling_correlation,
    plot_sentiment_distribution,
    plot_top_corridors,
    plot_trip_duration,
    plot_volume_trend,
    plot_weekly_heatmap,
    plot_zone_heatmap,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def main(output_dir: str = "figures") -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    taxi_cfg, crypto_cfg, viz_cfg = load_config()

    # ── Taxi analysis ───────────────────────────────────────────────
    logger.info("=== Taxi Analysis ===")
    taxi_df = load_taxi_data(taxi_cfg)

    zones = top_pickup_zones(taxi_df, n=taxi_cfg.top_n_zones)
    fig = plot_zone_heatmap(zones, viz_cfg)
    fig.savefig(out / "taxi_zone_heatmap.png", dpi=viz_cfg.figure_dpi)

    hourly = hourly_profile(taxi_df)
    fig = plot_hourly_pattern(hourly, viz_cfg)
    fig.savefig(out / "taxi_hourly_pattern.png", dpi=viz_cfg.figure_dpi)

    heatmap = weekly_heatmap(taxi_df)
    fig = plot_weekly_heatmap(heatmap, viz_cfg)
    fig.savefig(out / "taxi_weekly_heatmap.png", dpi=viz_cfg.figure_dpi)

    fig = plot_fare_distribution(taxi_df, viz_cfg)
    fig.savefig(out / "taxi_fare_distribution.png", dpi=viz_cfg.figure_dpi)

    fig = plot_trip_duration(taxi_df, viz_cfg)
    fig.savefig(out / "taxi_trip_duration.png", dpi=viz_cfg.figure_dpi)

    corridors = top_corridors(taxi_df, n=taxi_cfg.top_n_corridors)
    fig = plot_top_corridors(corridors, viz_cfg)
    fig.savefig(out / "taxi_top_corridors.png", dpi=viz_cfg.figure_dpi)

    # ── Crypto analysis ─────────────────────────────────────────────
    logger.info("=== Crypto Analysis ===")
    crypto_df = load_crypto_data(crypto_cfg)

    fig = plot_price_sentiment(crypto_df, viz_cfg)
    fig.savefig(out / "btc_price_sentiment.png", dpi=viz_cfg.figure_dpi)

    fig = plot_sentiment_distribution(crypto_df, viz_cfg)
    fig.savefig(out / "btc_sentiment_distribution.png", dpi=viz_cfg.figure_dpi)

    fig = plot_correlation_scatter(crypto_df, viz_cfg)
    fig.savefig(out / "btc_correlation_scatter.png", dpi=viz_cfg.figure_dpi)

    corr_result = compute_correlation(crypto_df)
    logger.info("Pearson r=%.4f, Spearman r=%.4f", corr_result.pearson_r, corr_result.spearman_r)

    rolling_df = rolling_correlation(crypto_df, window=crypto_cfg.rolling_window)
    fig = plot_rolling_correlation(rolling_df, crypto_cfg.rolling_window, viz_cfg)
    fig.savefig(out / "btc_rolling_correlation.png", dpi=viz_cfg.figure_dpi)

    lag_df = lagged_correlation(crypto_df, max_lag=crypto_cfg.max_lag_days)
    fig = plot_lagged_correlation(lag_df, viz_cfg)
    fig.savefig(out / "btc_lagged_correlation.png", dpi=viz_cfg.figure_dpi)

    fig = plot_volume_trend(crypto_df, viz_cfg)
    fig.savefig(out / "btc_volume_trend.png", dpi=viz_cfg.figure_dpi)

    logger.info("All %d figures saved to %s/", 12, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate analysis figures")
    parser.add_argument("--output-dir", default="figures", help="Output directory")
    args = parser.parse_args()
    main(args.output_dir)
