"""Did past bands hold? Forecast from each past month, then compare with what happened."""

import numpy as np
import pandas as pd

from monte_carlo.estimate import TRADING_DAYS, estimate

Z_95 = 1.6448536269514722  # 95th percentile of the standard normal
EXPECTED = 0.90  # share of outcomes that belong between the 5th and 95th percentile


def past_bands(prices: pd.Series, lookback: int, horizon: int) -> pd.DataFrame:
    """One row per month: the band forecast then, and the price `horizon` days later.

    Each forecast uses only prices known on its day. The band comes from the lognormal formula
    that the simulation converges to, so there is no need to simulate every month.
    """
    positions = pd.Series(range(len(prices)), index=prices.index)
    month_starts = positions.groupby(pd.DatetimeIndex(prices.index).to_period("M")).first()
    rows = []
    for i in month_starts:
        if i < lookback or i + horizon >= len(prices):
            continue
        model = estimate(prices.iloc[i - lookback : i + 1], lookback)
        years = horizon / TRADING_DAYS
        middle = (model.drift - model.volatility**2 / 2) * years
        spread = Z_95 * model.volatility * np.sqrt(years)
        low, median, high = prices.iloc[i] * np.exp([middle - spread, middle, middle + spread])
        rows.append((prices.index[i], low, median, high, prices.iloc[i + horizon]))
    result = pd.DataFrame(rows, columns=["From", "Low", "Median", "High", "Actual"])
    result["Inside"] = result["Actual"].between(result["Low"], result["High"])
    return result
