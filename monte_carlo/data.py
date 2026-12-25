"""Daily closing prices of one stock."""

from datetime import date, timedelta

import numpy as np
import pandas as pd

DEFAULT_STOCK = "RELIANCE"
HISTORY_START = date(2010, 1, 1)


class DataError(ValueError):
    """The requested prices are missing or too short to use."""


def download(stock: str = DEFAULT_STOCK, end: date | None = None) -> pd.Series:
    """Closing prices from Yahoo Finance for a National Stock Exchange name such as RELIANCE.

    Adjusted for splits but not dividends, so the range is for the price you see quoted.
    `end` is inclusive. It defaults to yesterday, because today's bar keeps changing until the
    market closes.
    """
    import yfinance as yf

    name = stock.strip().upper().removesuffix(".NS")
    if not name:
        raise DataError("Enter the name of a stock.")
    end = end or date.today() - timedelta(days=1)
    try:
        raw = yf.download(
            f"{name}.NS",
            start=HISTORY_START.isoformat(),
            end=(end + timedelta(days=1)).isoformat(),  # Yahoo treats `end` as exclusive
            auto_adjust=False,
            progress=False,
            threads=False,  # parallel downloads can fail with "database is locked"
            multi_level_index=False,
        )
    except Exception as exc:
        raise DataError(f"Yahoo Finance request failed: {exc}") from exc
    if raw is None or raw.empty or raw["Close"].isna().all():
        raise DataError(
            f"Yahoo Finance returned no prices for {name}. Check the name, or try again later: "
            "it limits how often one address can ask."
        )
    prices = raw["Close"].dropna().rename(name)
    if (prices <= 0).any():
        raise DataError("Prices must be positive.")
    return prices


def demo_prices(days: int = 3000, seed: int = 7) -> pd.Series:
    """A made-up stock for tests and offline use: true drift 12%, true volatility 25%."""
    rng = np.random.default_rng(seed)
    steps = rng.normal((0.12 - 0.25**2 / 2) / 252, 0.25 / np.sqrt(252), days)
    dates = pd.bdate_range("2015-01-01", periods=days, name="Date")
    return pd.Series(100 * np.exp(np.cumsum(steps)), index=dates, name="DEMO")
