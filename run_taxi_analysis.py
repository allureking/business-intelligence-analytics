"""Entry point for taxi/ride-hailing geospatial and temporal analysis.

Usage:
    python run_taxi_analysis.py [--config config/default.yaml]
"""

from __future__ import annotations

import argparse
import logging

from bia.config import load_config
from bia.data.taxi import load_taxi_data
from bia.analysis.geospatial import (
    top_pickup_zones,
    top_dropoff_zones,
    top_corridors,
    borough_summary,
)
from bia.analysis.temporal import (
    hourly_profile,
    daily_profile,
    weekly_heatmap,
    peak_hours,
    fare_stats_by_hour,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def main(config_path: str | None = None) -> None:
    taxi_cfg, _, _ = load_config(config_path)
    df = load_taxi_data(taxi_cfg)

    # Geospatial analysis
    logger.info("=== Geospatial Analysis ===")
    pickups = top_pickup_zones(df, n=taxi_cfg.top_n_zones)
    logger.info("Top pickup zones:\n%s", pickups.to_string(index=False))

    dropoffs = top_dropoff_zones(df, n=taxi_cfg.top_n_zones)
    logger.info("Top dropoff zones:\n%s", dropoffs.to_string(index=False))

    corridors = top_corridors(df, n=taxi_cfg.top_n_corridors)
    logger.info("Top corridors:\n%s", corridors.to_string(index=False))

    boroughs = borough_summary(df)
    logger.info("Borough summary:\n%s", boroughs.to_string(index=False))

    # Temporal analysis
    logger.info("\n=== Temporal Analysis ===")
    hourly = hourly_profile(df)
    logger.info("Hourly profile:\n%s", hourly.to_string(index=False))

    daily = daily_profile(df)
    logger.info("Daily profile:\n%s", daily.to_string(index=False))

    peaks = peak_hours(df, top_n=5)
    logger.info("Peak hours:\n%s", peaks.to_string(index=False))

    fare_by_hour = fare_stats_by_hour(df)
    logger.info("Fare stats by hour:\n%s", fare_by_hour.to_string(index=False))

    heatmap = weekly_heatmap(df)
    logger.info("Weekly heatmap shape: %s", heatmap.shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run taxi analysis")
    parser.add_argument("--config", default=None, help="Path to YAML config")
    args = parser.parse_args()
    main(args.config)
