"""Geospatial analysis of taxi trip patterns.

Provides zone-level aggregation of pickups and dropoffs, identifies
top corridors (pickup→dropoff pairs), and computes borough-level
summaries for heatmap visualization.
"""

from __future__ import annotations

import logging
from typing import Optional

import pandas as pd

from bia.config import TaxiConfig

logger = logging.getLogger(__name__)


def top_pickup_zones(df: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    """Rank zones by total pickup count.

    Returns:
        DataFrame with columns: pickup_zone, pickup_count, sorted descending.
    """
    counts = (
        df.groupby("pickup_zone")
        .size()
        .reset_index(name="pickup_count")
        .sort_values("pickup_count", ascending=False)
        .head(n)
    )
    logger.info("Top %d pickup zones computed", n)
    return counts


def top_dropoff_zones(df: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    """Rank zones by total dropoff count."""
    counts = (
        df.groupby("dropoff_zone")
        .size()
        .reset_index(name="dropoff_count")
        .sort_values("dropoff_count", ascending=False)
        .head(n)
    )
    return counts


def top_corridors(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Find the most popular pickup→dropoff zone pairs.

    Returns:
        DataFrame with pickup_zone, dropoff_zone, trip_count.
    """
    corridors = (
        df.groupby(["pickup_zone", "dropoff_zone"])
        .size()
        .reset_index(name="trip_count")
        .sort_values("trip_count", ascending=False)
        .head(n)
    )
    corridors["corridor"] = corridors["pickup_zone"] + " → " + corridors["dropoff_zone"]
    logger.info("Top %d corridors computed", n)
    return corridors


def borough_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate trip counts and average fare by pickup borough."""
    summary = (
        df.groupby("pickup_borough")
        .agg(
            trip_count=("pickup_borough", "size"),
            avg_fare=("fare_amount", "mean"),
            avg_distance=("trip_distance", "mean"),
            avg_duration_min=("duration_sec", lambda x: x.mean() / 60),
        )
        .sort_values("trip_count", ascending=False)
        .reset_index()
    )
    return summary


def zone_pair_matrix(
    df: pd.DataFrame, top_n: Optional[int] = 15
) -> pd.DataFrame:
    """Create a pickup×dropoff zone count matrix for heatmap rendering.

    Keeps only the top_n zones by total activity to keep the matrix
    readable.
    """
    zone_activity = (
        df["pickup_zone"].value_counts().head(top_n).index.tolist()
    )
    filtered = df[
        df["pickup_zone"].isin(zone_activity) & df["dropoff_zone"].isin(zone_activity)
    ]
    matrix = pd.crosstab(filtered["pickup_zone"], filtered["dropoff_zone"])
    return matrix
