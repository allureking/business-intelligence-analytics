"""Visualization functions for taxi and crypto analyses.

Each function accepts a DataFrame (or analysis result) and returns
a matplotlib Figure so callers can save or display as needed.
"""

from __future__ import annotations

import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from bia.config import VisualizationConfig

logger = logging.getLogger(__name__)


def _apply_style(cfg: VisualizationConfig) -> None:
    """Set global matplotlib style."""
    try:
        plt.style.use(cfg.style)
    except OSError:
        plt.style.use("seaborn-v0_8")
    sns.set_palette(cfg.color_palette)


# ── Taxi plots ──────────────────────────────────────────────────────

def plot_zone_heatmap(
    zone_counts: pd.DataFrame, cfg: VisualizationConfig
) -> plt.Figure:
    """Horizontal bar chart of top pickup zones."""
    _apply_style(cfg)
    fig, ax = plt.subplots(figsize=(cfg.figure_width, cfg.figure_height))
    data = zone_counts.sort_values("pickup_count", ascending=True)
    colors = sns.color_palette("viridis", len(data))
    ax.barh(data["pickup_zone"], data["pickup_count"], color=colors)
    ax.set_xlabel("Number of Pickups")
    ax.set_title("Top Pickup Zones by Trip Volume")
    fig.tight_layout()
    return fig


def plot_hourly_pattern(
    profile: pd.DataFrame, cfg: VisualizationConfig
) -> plt.Figure:
    """Line chart of average trips per hour."""
    _apply_style(cfg)
    fig, ax = plt.subplots(figsize=(cfg.figure_width, cfg.figure_height))
    ax.plot(profile["hour"], profile["avg_trips"], marker="o", linewidth=2, color="#4c72b0")
    ax.fill_between(profile["hour"], profile["avg_trips"], alpha=0.15, color="#4c72b0")
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Average Trips")
    ax.set_title("Hourly Taxi Demand Pattern")
    ax.set_xticks(range(0, 24))
    fig.tight_layout()
    return fig


def plot_weekly_heatmap(
    heatmap: pd.DataFrame, cfg: VisualizationConfig
) -> plt.Figure:
    """Hour × Day-of-week heatmap."""
    _apply_style(cfg)
    fig, ax = plt.subplots(figsize=(cfg.figure_width, cfg.figure_height + 1))
    sns.heatmap(
        heatmap, cmap="YlOrRd", annot=False, fmt=".0f",
        linewidths=0.5, ax=ax, cbar_kws={"label": "Avg Trips"},
    )
    ax.set_xlabel("Day of Week")
    ax.set_ylabel("Hour of Day")
    ax.set_title("Weekly Demand Heatmap (Hour × Day)")
    fig.tight_layout()
    return fig


def plot_fare_distribution(
    df: pd.DataFrame, cfg: VisualizationConfig
) -> plt.Figure:
    """Histogram of fare amounts."""
    _apply_style(cfg)
    fig, ax = plt.subplots(figsize=(cfg.figure_width, cfg.figure_height))
    fares = df["fare_amount"].clip(upper=100)
    ax.hist(fares, bins=50, color="#4c72b0", edgecolor="white", alpha=0.8)
    ax.set_xlabel("Fare Amount ($)")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of Taxi Fares")
    ax.axvline(fares.median(), color="red", linestyle="--", label=f"Median: ${fares.median():.2f}")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_trip_duration(
    df: pd.DataFrame, cfg: VisualizationConfig
) -> plt.Figure:
    """Hexbin plot of trip distance vs duration."""
    _apply_style(cfg)
    fig, ax = plt.subplots(figsize=(cfg.figure_width, cfg.figure_height))
    sample = df.sample(min(50_000, len(df)), random_state=42)
    hb = ax.hexbin(
        sample["trip_distance"],
        sample["duration_sec"] / 60,
        gridsize=40, cmap="YlOrRd", mincnt=1,
    )
    fig.colorbar(hb, ax=ax, label="Count")
    ax.set_xlabel("Trip Distance (miles)")
    ax.set_ylabel("Duration (minutes)")
    ax.set_title("Trip Distance vs Duration")
    ax.set_xlim(0, 30)
    ax.set_ylim(0, 60)
    fig.tight_layout()
    return fig


def plot_top_corridors(
    corridors: pd.DataFrame, cfg: VisualizationConfig
) -> plt.Figure:
    """Bar chart of top pickup→dropoff corridors."""
    _apply_style(cfg)
    fig, ax = plt.subplots(figsize=(cfg.figure_width, cfg.figure_height + 1))
    data = corridors.sort_values("trip_count", ascending=True)
    colors = sns.color_palette("viridis", len(data))
    ax.barh(data["corridor"], data["trip_count"], color=colors)
    ax.set_xlabel("Number of Trips")
    ax.set_title("Top Pickup → Dropoff Corridors")
    fig.tight_layout()
    return fig


# ── Crypto plots ────────────────────────────────────────────────────

def plot_price_sentiment(
    df: pd.DataFrame, cfg: VisualizationConfig
) -> plt.Figure:
    """Dual-axis: BTC price line + sentiment scatter."""
    _apply_style(cfg)
    fig, ax1 = plt.subplots(figsize=(cfg.figure_width, cfg.figure_height))
    ax1.plot(df["Date"], df["Close"], color="#2c7bb6", linewidth=1.5, label="BTC Price")
    ax1.set_xlabel("Date")
    ax1.set_ylabel("Price (USD)", color="#2c7bb6")
    ax1.tick_params(axis="y", labelcolor="#2c7bb6")

    ax2 = ax1.twinx()
    colors = ["#d7191c" if s < 0 else "#1a9641" for s in df["sentiment_score"]]
    ax2.scatter(df["Date"], df["sentiment_score"], c=colors, alpha=0.4, s=12)
    ax2.set_ylabel("Sentiment Score", color="#555")
    ax2.set_ylim(-1.1, 1.1)

    ax1.set_title("Bitcoin Price vs Social Media Sentiment (Jan–Jul 2021)")
    fig.tight_layout()
    return fig


def plot_sentiment_distribution(
    df: pd.DataFrame, cfg: VisualizationConfig
) -> plt.Figure:
    """Histogram of daily sentiment scores."""
    _apply_style(cfg)
    fig, ax = plt.subplots(figsize=(cfg.figure_width, cfg.figure_height))
    ax.hist(df["sentiment_score"], bins=40, color="#4c72b0", edgecolor="white", alpha=0.8)
    ax.axvline(0, color="red", linestyle="--", alpha=0.5)
    ax.set_xlabel("Sentiment Score")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of Daily Sentiment Scores")
    fig.tight_layout()
    return fig


def plot_correlation_scatter(
    df: pd.DataFrame, cfg: VisualizationConfig
) -> plt.Figure:
    """Scatter plot with regression line: sentiment vs daily return."""
    _apply_style(cfg)
    fig, ax = plt.subplots(figsize=(cfg.figure_width, cfg.figure_height))
    ax.scatter(df["sentiment_score"], df["daily_return"], alpha=0.5, s=30, color="#4c72b0")

    # Regression line
    valid = df.dropna(subset=["sentiment_score", "daily_return"])
    z = np.polyfit(valid["sentiment_score"], valid["daily_return"], 1)
    p = np.poly1d(z)
    x_line = np.linspace(valid["sentiment_score"].min(), valid["sentiment_score"].max(), 100)
    ax.plot(x_line, p(x_line), "r--", linewidth=2, label=f"y = {z[0]:.4f}x + {z[1]:.4f}")

    ax.set_xlabel("Sentiment Score")
    ax.set_ylabel("Daily Return")
    ax.set_title("Sentiment vs Price Return (with Regression)")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_rolling_correlation(
    rolling_df: pd.DataFrame, window: int, cfg: VisualizationConfig
) -> plt.Figure:
    """Rolling correlation time series."""
    _apply_style(cfg)
    fig, ax = plt.subplots(figsize=(cfg.figure_width, cfg.figure_height))
    ax.plot(rolling_df["Date"], rolling_df["rolling_corr"], color="#4c72b0", linewidth=1.5)
    ax.axhline(0, color="gray", linestyle="--", alpha=0.5)
    ax.fill_between(
        rolling_df["Date"], rolling_df["rolling_corr"], alpha=0.15, color="#4c72b0"
    )
    ax.set_xlabel("Date")
    ax.set_ylabel("Correlation")
    ax.set_title(f"Rolling {window}-Day Sentiment–Return Correlation")
    fig.tight_layout()
    return fig


def plot_lagged_correlation(
    lag_df: pd.DataFrame, cfg: VisualizationConfig
) -> plt.Figure:
    """Bar chart of lagged cross-correlation."""
    _apply_style(cfg)
    fig, ax = plt.subplots(figsize=(cfg.figure_width, cfg.figure_height))
    colors = ["#1a9641" if c > 0 else "#d7191c" for c in lag_df["correlation"]]
    ax.bar(lag_df["lag"], lag_df["correlation"], color=colors, edgecolor="white")
    ax.set_xlabel("Lag (days, sentiment leads)")
    ax.set_ylabel("Pearson Correlation")
    ax.set_title("Lagged Cross-Correlation: Sentiment → Price Return")
    ax.set_xticks(lag_df["lag"])
    ax.axhline(0, color="gray", linestyle="--", alpha=0.5)
    fig.tight_layout()
    return fig


def plot_volume_trend(
    df: pd.DataFrame, cfg: VisualizationConfig
) -> plt.Figure:
    """Price with volume bars and 30-day moving average."""
    _apply_style(cfg)
    fig, ax1 = plt.subplots(figsize=(cfg.figure_width, cfg.figure_height))

    # Volume bars
    ax1.bar(df["Date"], df["Volume"], color="#cccccc", alpha=0.4, width=1.0)
    ax1.set_ylabel("Volume", color="#999")
    ax1.tick_params(axis="y", labelcolor="#999")

    # Price + MA
    ax2 = ax1.twinx()
    ax2.plot(df["Date"], df["Close"], color="#2c7bb6", linewidth=1.5, label="Close")
    ma30 = df["Close"].rolling(30).mean()
    ax2.plot(df["Date"], ma30, color="#d7191c", linewidth=1.5, linestyle="--", label="30-day MA")
    ax2.set_ylabel("Price (USD)", color="#2c7bb6")
    ax2.tick_params(axis="y", labelcolor="#2c7bb6")
    ax2.legend(loc="upper left")

    ax1.set_title("Bitcoin Price, Volume & 30-Day Moving Average")
    fig.tight_layout()
    return fig
