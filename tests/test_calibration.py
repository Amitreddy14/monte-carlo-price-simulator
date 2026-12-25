import pandas as pd
import pytest

from monte_carlo.calibration import past_bands
from monte_carlo.data import demo_prices
from monte_carlo.estimate import estimate
from monte_carlo.simulate import band, simulate


def test_a_true_random_walk_lands_inside_about_nine_times_in_ten():
    # Short horizon, so the monthly windows are independent.
    past = past_bands(demo_prices(days=40_000), lookback=1260, horizon=15)
    assert len(past) > 1500
    assert past["Inside"].mean() == pytest.approx(0.90, abs=0.025)


def test_the_formula_agrees_with_the_simulation(prices):
    row = past_bands(prices, 1260, 252).iloc[-1]
    known = prices.loc[: row["From"]]
    paths = simulate(known.iloc[-1], estimate(known, 1260), 252, 50_000)
    assert band(paths)[:, -1] == pytest.approx([row["Low"], row["Median"], row["High"]], rel=0.01)


def test_forecasts_do_not_see_the_future(prices):
    before = past_bands(prices, 500, 100)
    cut = before["From"].iloc[10]
    changed = prices.where(prices.index <= cut, prices * 3)
    after = past_bands(changed, 500, 100)
    columns = ["From", "Low", "Median", "High"]
    pd.testing.assert_frame_equal(before[columns].iloc[:11], after[columns].iloc[:11])
    assert after["Actual"].iloc[10] == pytest.approx(before["Actual"].iloc[10] * 3)


def test_short_history_gives_no_rows(prices):
    assert past_bands(prices.iloc[:300], 252, 252).empty
