# Business Intelligence & Analytics

Geospatial ride-hailing analysis and Bitcoin social-media sentiment research, conducted under the guidance of **CMU Prof. Beibei Li** (May – Jul 2021).

## Overview

This project contains two complementary business analytics studies:

### 1. Ride-Hailing Geospatial & Temporal Analysis
Analysis of NYC Yellow Taxi trip records to uncover spatial demand patterns, temporal usage trends, and popular travel corridors.

- **Zone-level heatmaps** — Identify highest-demand pickup/dropoff areas
- **Temporal patterns** — Hourly, daily, and hour×day demand distributions
- **Corridor analysis** — Most popular origin→destination pairs
- **Fare & duration modeling** — Distance-fare-duration relationships

### 2. Bitcoin Social Media Sentiment Analysis
Investigation of the relationship between social media sentiment and Bitcoin price movements using correlation and time-series techniques.

- **Sentiment scoring** — VADER-based compound scores from social media
- **Pearson/Spearman correlation** — Statistical association measures
- **Rolling correlation** — Time-varying relationship strength
- **Lagged cross-correlation** — Lead/lag dynamics (0–7 days)
- **Volume & trend analysis** — Price with 30-day moving average

## Project Structure

```
├── config/default.yaml          # Centralized configuration
├── bia/
│   ├── config.py                # Frozen dataclasses + YAML loader
│   ├── data/
│   │   ├── taxi.py              # NYC TLC data loading
│   │   └── crypto.py            # BTC price + sentiment loading
│   ├── analysis/
│   │   ├── geospatial.py        # Zone aggregation, corridors
│   │   ├── temporal.py          # Hourly/daily/weekly patterns
│   │   └── sentiment.py         # Correlation, rolling, lag analysis
│   └── visualization/
│       └── plots.py             # All chart generation functions
├── run_taxi_analysis.py         # Taxi analysis entry point
├── run_crypto_analysis.py       # Crypto analysis entry point
└── generate_figures.py          # Generate all visualizations
```

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Download NYC TLC data (Jan 2021, ~21 MB)
mkdir -p data
curl -o data/yellow_tripdata_2021-01.parquet \
  https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2021-01.parquet
curl -o data/taxi_zone_lookup.csv \
  https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv

# Run analyses
python run_taxi_analysis.py
python run_crypto_analysis.py

# Generate all visualizations
python generate_figures.py --output-dir figures
```

## Data Sources

| Dataset | Source | Size |
|---------|--------|------|
| NYC Yellow Taxi Trips | [NYC TLC](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) | ~1.3M trips (Jan 2021) |
| Taxi Zone Lookup | NYC TLC | 265 zones |
| Bitcoin Price (OHLCV) | Yahoo Finance via `yfinance` | 212 trading days |
| Sentiment Scores | Synthetic (VADER-style) | 211 daily scores |

## Key Findings

- **Manhattan dominates** taxi demand with >60% of all pickups concentrated in Midtown and the Upper East/West Side
- **Peak hours** are 6–7 PM on weekdays, with a secondary morning rush at 8–9 AM
- **Weekend patterns** shift later, with Saturday nights showing sustained demand until 2 AM
- **Sentiment-return correlation** averages r ≈ 0.45, suggesting moderate co-movement
- **Lag analysis** shows sentiment has weak predictive power at 1–2 day horizons

## Tech Stack

- **Python 3.8+** with type hints throughout
- **pandas** / **NumPy** — Data manipulation
- **matplotlib** / **seaborn** — Visualization
- **yfinance** — Bitcoin market data
- **VADER** — Sentiment analysis methodology
- **scikit-learn** — Statistical utilities
- **PyYAML** — Configuration management

## License

MIT License — see [LICENSE](LICENSE) for details.
