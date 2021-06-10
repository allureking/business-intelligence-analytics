"""Temporal analysis of taxi demand patterns.

Computes hourly and day-of-week trip distributions, builds a
hour×day heatmap matrix, and identifies peak demand periods.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_DAY_ORDER = [
    "Monday", "Tuesday", "Wednesday", "Thursday",
    "Friday", "Saturday", "Sunday",
]


def hourly_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Average number of trips per hour of day (0-23).

    Returns:
        DataFrame with columns: hour, avg_trips.
    """
    daily_hourly = (
        df.groupby(["pickup_date", "pickup_hour"])
        .size()
        .reset_index(name="trips")
    )
    profile = (
        daily_hourly.groupby("pickup_hour")["trips"]
        .mean()
        .reset_index()
        .rename(columns={"pickup_hour": "hour", "trips": "avg_trips"})
    )
    logger.info("Hourly profile computed (24 bins)")
    return profile


def daily_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Average number of trips per day of week.

    Returns:
        DataFrame with columns: day, avg_trips (Monday first).
    """
    per_date = (
        df.groupby(["pickup_date", "pickup_day"])
        .size()
        .reset_index(name="trips")
    )
    profile = (
        per_date.groupby("pickup_day")["trips"]
        .mean()
        .reset_index()
        .rename(columns={"pickup_day": "day", "trips": "avg_trips"})
    )
    profile["day"] = pd.Categorical(profile["day"], categories=_DAY_ORDER, ordered=True)
    profile = profile.sort_values("day").reset_index(drop=True)
    return profile


def weekly_heatmap(df: pd.DataFrame) -> pd.DataFrame:
    """Create hour × day-of-week heatmap matrix of average trip counts.

    Returns:
        Pivot table with hours as index and days as columns.
    """
    per_slot = (
        df.groupby(["pickup_date", "pickup_day", "pickup_hour"])
        .size()
        .reset_index(name="trips")
    )
    avg_slot = (
        per_slot.groupby(["pickup_day", "pickup_hour"])["trips"]
        .mean()
        .reset_index()
    )
    heatmap = avg_slot.pivot(
        index="pickup_hour", columns="pickup_day", values="trips"
    )
    heatmap = heatmap[_DAY_ORDER]
    logger.info("Weekly heatmap computed (24×7)")
    return heatmap


def peak_hours(df: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    """Identify the top-N busiest hours across all days."""
    profile = hourly_profile(df)
    return profile.nlargest(top_n, "avg_trips")


def fare_stats_by_hour(df: pd.DataFrame) -> pd.DataFrame:
    """Compute average fare and trip distance by hour."""
    stats = (
        df.groupby("pickup_hour")
        .agg(
            avg_fare=("fare_amount", "mean"),
            avg_distance=("trip_distance", "mean"),
            avg_duration_min=("duration_sec", lambda x: x.mean() / 60),
        )
        .reset_index()
        .rename(columns={"pickup_hour": "hour"})
    )
    return stats
