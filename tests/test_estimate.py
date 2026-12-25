import numpy as np
import pandas as pd
import pytest

from monte_carlo.data import DataError, demo_prices
from monte_carlo.estimate import estimate


def test_matches_numbers_worked_out_by_hand():
    # Log returns alternate +3% and -1%: mean 1%, sample variance 0.0004 * 100 / 99.
    returns = np.tile([0.03, -0.01], 50)
    prices = pd.Series(100 * np.exp(np.insert(np.cumsum(returns), 0, 0)))
    model = estimate(prices)
    variance = 252 * 0.0004 * 100 / 99
    assert model.days == 100
    assert model.volatility == pytest.approx(np.sqrt(variance))
    assert model.drift == pytest.approx(252 * 0.01 + variance / 2)
    assert model.drift_error == pytest.approx(np.sqrt(variance) / np.sqrt(100 / 252))


def test_recovers_the_true_values_of_a_known_process():
    model = estimate(demo_prices(days=100_000))
    assert model.volatility == pytest.approx(0.25, abs=0.005)
    assert abs(model.drift - 0.12) < 3 * model.drift_error


def test_lookback_uses_only_the_latest_returns(prices):
    changed = prices.copy()
    changed.iloc[:1000] *= 5
    assert estimate(changed, 500) == estimate(prices, 500)
    assert estimate(prices, 500).days == 500


def test_too_little_history_is_explained(prices):
    with pytest.raises(DataError, match="but 5,000 are needed"):
        estimate(prices, 5000)
    with pytest.raises(DataError, match="At least 60"):
        estimate(prices.iloc[:30])
