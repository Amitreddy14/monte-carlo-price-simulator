"""Geometric Brownian motion paths, all in one NumPy array."""

import numpy as np
from numpy.typing import NDArray

from monte_carlo.estimate import TRADING_DAYS, Estimate

Floats = NDArray[np.float64]

DEFAULT_PATHS = 5_000
PERCENTILES = (5, 50, 95)


def simulate(
    start: float,
    model: Estimate,
    days: int = TRADING_DAYS,
    paths: int = DEFAULT_PATHS,
    seed: int | None = 42,
) -> Floats:
    """Simulated prices, one row per day and one column per path. Row 0 is `start`.

    This is the exact solution of geometric Brownian motion, so daily steps add no error.
    """
    if start <= 0 or days < 1 or paths < 1:
        raise ValueError("start, days and paths must be positive.")
    rng = np.random.default_rng(seed)
    daily_drift = (model.drift - model.volatility**2 / 2) / TRADING_DAYS
    daily_volatility = model.volatility / np.sqrt(TRADING_DAYS)
    log_growth = np.zeros((days + 1, paths))
    log_growth[1:] = daily_drift + daily_volatility * rng.standard_normal((days, paths))
    result: Floats = start * np.exp(np.cumsum(log_growth, axis=0))
    return result


def band(paths: Floats) -> Floats:
    """The 5th, 50th and 95th percentile price on each day: one row per percentile."""
    result: Floats = np.percentile(paths, PERCENTILES, axis=1)
    return result


def chance_above(paths: Floats, target: float) -> float:
    """Share of paths that finish at or above `target`."""
    return float(np.mean(paths[-1] >= target))
