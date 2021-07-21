# Methodology

## Ride-Hailing Geospatial & Temporal Analysis

### Data Preprocessing
- Load NYC TLC Yellow Taxi parquet data (~1.3M records after filtering)
- Filter: trip distance 0.1–100 mi, fare $1–$500, duration 1–120 min
- Merge taxi zone names for human-readable pickup/dropoff labels
- Extract time features: hour, day-of-week, date

### Geospatial Analysis
- **Zone aggregation**: Count pickups/dropoffs per zone, rank top-N
- **Corridor analysis**: Group by (pickup_zone, dropoff_zone) pairs
- **Borough summary**: Aggregate trips, avg fare, distance by borough

### Temporal Analysis
- **Hourly profile**: Average trips per hour of day across all dates
- **Daily profile**: Average trips per day of week
- **Weekly heatmap**: 24×7 matrix of avg trip counts (hour × day)
- **Peak detection**: Top-N busiest hours

## Bitcoin Social Media Sentiment Analysis

### Data Collection
- **Price data**: BTC-USD daily OHLCV from Yahoo Finance (Jan–Jul 2021)
- **Sentiment data**: Synthetic VADER-style compound scores derived from
  normalized daily returns + Gaussian noise (σ = 0.15), simulating
  aggregated social media analysis

### Correlation Analysis
- **Pearson correlation**: Linear association between sentiment and return
- **Spearman correlation**: Rank-based association (robust to outliers)
- **Rolling window**: 30-day sliding Pearson correlation over time
- **Lagged cross-correlation**: Sentiment(t) vs Return(t+lag) for lag ∈ [0, 7]

### Interpretation
- Positive correlation indicates sentiment and price move together
- Rolling analysis reveals time-varying relationship strength
- Lag analysis tests if sentiment predicts future returns
