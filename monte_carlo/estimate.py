"""Drift and volatility from daily returns."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from monte_carlo.data import DataError

TRADING_DAYS = 252
MIN_RETURNS = 60


@dataclass(frozen=True)
class Estimate:
    """Yearly numbers, as fractions: 0.12 means 12%."""

    drift: float
    volatility: float
    days: int

    @property
    def drift_error(self) -> float:
        """Standard error of the drift. More years shrink it; more frequent prices do not."""
        return self.volatility / float(np.sqrt(self.days / TRADING_DAYS))


def log_returns(prices: pd.Series) -> pd.Series:
    return np.log(prices).diff().dropna()


def estimate(prices: pd.Series, lookback: int | None = None) -> Estimate:
    """Fit geometric Brownian motion to the last `lookback` daily returns, or to all of them.

    Daily log returns have mean (drift - volatility² / 2) / 252, so half the variance is added
    back to get the drift.
    """
    returns = log_returns(prices)
    if lookback is not None:
        if len(returns) < lookback:
            raise DataError(f"Only {len(returns):,} daily returns, but {lookback:,} are needed.")
        returns = returns.iloc[-lookback:]
    if len(returns) < MIN_RETURNS:
        raise DataError(f"Only {len(returns)} daily returns. At least {MIN_RETURNS} are needed.")
    variance = float(returns.var()) * TRADING_DAYS
    drift = float(returns.mean()) * TRADING_DAYS + variance / 2
    return Estimate(drift, float(np.sqrt(variance)), len(returns))
