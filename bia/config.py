"""Configuration management with frozen dataclasses and YAML loading."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import yaml

logger = logging.getLogger(__name__)

_DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "config" / "default.yaml"


@dataclass(frozen=True)
class TaxiConfig:
    """Configuration for taxi/ride-hailing analysis."""

    data_path: str = "data/yellow_tripdata_2021-01.parquet"
    zone_path: str = "data/taxi_zone_lookup.csv"
    min_distance: float = 0.1
    max_distance: float = 100.0
    min_fare: float = 1.0
    max_fare: float = 500.0
    min_duration_sec: int = 60
    max_duration_sec: int = 7200
    top_n_zones: int = 20
    top_n_corridors: int = 10


@dataclass(frozen=True)
class CryptoConfig:
    """Configuration for Bitcoin sentiment analysis."""

    ticker: str = "BTC-USD"
    start_date: str = "2021-01-01"
    end_date: str = "2021-07-31"
    sentiment_noise_std: float = 0.15
    rolling_window: int = 30
    max_lag_days: int = 7


@dataclass(frozen=True)
class VisualizationConfig:
    """Configuration for chart generation."""

    figure_dpi: int = 150
    figure_width: int = 10
    figure_height: int = 6
    style: str = "seaborn-v0_8-darkgrid"
    color_palette: str = "viridis"
    output_dir: str = "figures"


def load_config(
    path: Optional[str] = None,
) -> tuple[TaxiConfig, CryptoConfig, VisualizationConfig]:
    """Load configuration from a YAML file.

    Falls back to default values when keys are missing.
    """
    cfg_path = Path(path) if path else _DEFAULT_CONFIG
    raw: dict = {}
    if cfg_path.exists():
        with open(cfg_path) as f:
            raw = yaml.safe_load(f) or {}
        logger.info("Loaded config from %s", cfg_path)
    else:
        logger.warning("Config file not found at %s, using defaults", cfg_path)

    taxi_cfg = TaxiConfig(**{k: v for k, v in raw.get("taxi", {}).items()
                             if k in TaxiConfig.__dataclass_fields__})
    crypto_cfg = CryptoConfig(**{k: v for k, v in raw.get("crypto", {}).items()
                                 if k in CryptoConfig.__dataclass_fields__})
    viz_cfg = VisualizationConfig(**{k: v for k, v in raw.get("visualization", {}).items()
                                     if k in VisualizationConfig.__dataclass_fields__})
    return taxi_cfg, crypto_cfg, viz_cfg
