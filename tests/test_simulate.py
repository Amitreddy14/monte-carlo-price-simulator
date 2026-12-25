import numpy as np
import pandas as pd
import pytest

from monte_carlo.estimate import Estimate, estimate
from monte_carlo.simulate import band, chance_above, simulate

MODEL = Estimate(drift=0.12, volatility=0.25, days=1260)


def test_one_array_holds_every_path():
    paths = simulate(100, MODEL, days=252, paths=5000)
    assert paths.shape == (253, 5000)
    assert (paths[0] == 100).all()
    assert (paths > 0).all()


def test_no_volatility_gives_plain_compound_growth():
    paths = simulate(100, Estimate(0.12, 0.0, 1260), days=252, paths=3)
    assert paths[-1] == pytest.approx([100 * np.exp(0.12)] * 3)


def test_final_prices_match_the_exact_lognormal_formula():
    paths = simulate(100, MODEL, days=252, paths=100_000)
    # The average grows at the drift; the median grows slower, by half the variance.
    assert paths[-1].mean() == pytest.approx(100 * np.exp(0.12), rel=0.005)
    middle = 0.12 - 0.25**2 / 2
    exact = 100 * np.exp(middle + 0.25 * np.array([-1.644854, 0, 1.644854]))
    assert band(paths)[:, -1] == pytest.approx(exact, rel=0.01)


def test_simulated_returns_give_back_the_model():
    path = pd.Series(simulate(100, MODEL, days=100_000, paths=1)[:, 0])
    assert estimate(path).volatility == pytest.approx(0.25, abs=0.005)


def test_daily_shocks_are_independent():
    steps = np.diff(np.log(simulate(100, MODEL, days=252, paths=2000)), axis=0)
    assert abs(np.corrcoef(steps[:-1].ravel(), steps[1:].ravel())[0, 1]) < 0.01
    assert abs(np.corrcoef(steps[:, :-1].ravel(), steps[:, 1:].ravel())[0, 1]) < 0.01


def test_same_seed_repeats_the_run():
    first = simulate(100, MODEL, 10, 5, seed=1)
    assert (first == simulate(100, MODEL, 10, 5, seed=1)).all()
    assert (first != simulate(100, MODEL, 10, 5, seed=2))[1:].any()


def test_band_is_ordered_and_widens():
    low, median, high = band(simulate(100, MODEL))
    assert (low[1:] < median[1:]).all() and (median[1:] < high[1:]).all()
    assert high[-1] - low[-1] > high[20] - low[20]


def test_chance_above_counts_final_prices():
    paths = np.array([[1.0, 1, 1, 1], [1, 2, 3, 4]])
    assert chance_above(paths, 3) == 0.5
    assert chance_above(paths, 9) == 0


@pytest.mark.parametrize("bad", [(0, 10, 10), (100, 0, 10), (100, 10, 0)])
def test_rejects_impossible_inputs(bad):
    start, days, paths = bad
    with pytest.raises(ValueError, match="positive"):
        simulate(start, MODEL, days, paths)
