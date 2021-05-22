"""NYC TLC taxi trip data loading and preprocessing.

Loads Yellow Taxi parquet files, filters invalid trips, merges zone
names, and adds derived time features for downstream analysis.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from bia.config import TaxiConfig

logger = logging.getLogger(__name__)


def load_taxi_data(cfg: TaxiConfig) -> pd.DataFrame:
    """Load and preprocess NYC TLC Yellow Taxi trip records.

    Steps:
        1. Read parquet file
        2. Filter trips by distance, fare, and duration
        3. Merge pickup/dropoff zone names from lookup table
        4. Add time-derived columns (hour, day_of_week, date)

    Returns:
        Cleaned DataFrame with zone names and time features.
    """
    logger.info("Loading taxi data from %s", cfg.data_path)
    df = pd.read_parquet(cfg.data_path)
    logger.info("Raw records: %d", len(df))

    # Compute trip duration in seconds
    df["duration_sec"] = (
        df["tpep_dropoff_datetime"] - df["tpep_pickup_datetime"]
    ).dt.total_seconds()

    # Filter invalid trips
    mask = (
        (df["trip_distance"] >= cfg.min_distance)
        & (df["trip_distance"] <= cfg.max_distance)
        & (df["fare_amount"] >= cfg.min_fare)
        & (df["fare_amount"] <= cfg.max_fare)
        & (df["duration_sec"] >= cfg.min_duration_sec)
        & (df["duration_sec"] <= cfg.max_duration_sec)
    )
    df = df[mask].copy()
    logger.info("After filtering: %d records", len(df))

    # Merge zone names
    zones = _load_zone_lookup(cfg.zone_path)
    df = df.merge(
        zones.rename(columns={"Zone": "pickup_zone", "Borough": "pickup_borough"}),
        left_on="PULocationID",
        right_on="LocationID",
        how="left",
    ).drop(columns=["LocationID"])
    df = df.merge(
        zones.rename(columns={"Zone": "dropoff_zone", "Borough": "dropoff_borough"}),
        left_on="DOLocationID",
        right_on="LocationID",
        how="left",
    ).drop(columns=["LocationID"])

    # Add time features
    df["pickup_hour"] = df["tpep_pickup_datetime"].dt.hour
    df["pickup_day"] = df["tpep_pickup_datetime"].dt.day_name()
    df["pickup_date"] = df["tpep_pickup_datetime"].dt.date

    logger.info("Final dataset: %d records, %d columns", len(df), len(df.columns))
    return df


def _load_zone_lookup(path: str) -> pd.DataFrame:
    """Load taxi zone lookup table."""
    zones = pd.read_csv(path)
    return zones[["LocationID", "Borough", "Zone"]]
