import numpy as np
import pytest

from monte_carlo.chart import fan_chart, finish_chart, future_dates, range_table, write_report
from monte_carlo.estimate import estimate
from monte_carlo.simulate import band, simulate


@pytest.fixture
def paths(prices):
    return simulate(prices.iloc[-1], estimate(prices))


def test_one_trading_year_spans_one_calendar_year(prices):
    dates = future_dates(prices.index[-1], 252)
    assert dates[0] == prices.index[-1]
    assert (dates[-1] - dates[0]).days == 365


def test_fan_shows_the_band_and_starts_at_the_last_price(prices, paths):
    lines = {t.name: t for t in fan_chart(prices, paths).data}
    low, median, high = band(paths)
    assert np.allclose(lines["5th percentile"].y, low)
    assert np.allclose(lines["Median (50th)"].y, median)
    assert np.allclose(lines["95th percentile"].y, high)
    assert lines["Median (50th)"].y[0] == pytest.approx(prices.iloc[-1])


def test_histogram_shades_nine_tenths_of_the_paths(paths):
    bars = finish_chart(paths, target=float(np.median(paths[-1]))).data[0]
    dark = np.array(bars.marker.color) == "#257de0"
    assert np.array(bars.y)[dark].sum() == pytest.approx(0.90, abs=0.002)
    assert np.array(bars.y).sum() > 0.995


def test_a_target_off_the_chart_is_not_drawn(paths):
    assert len(finish_chart(paths, target=1e9).layout.shapes) == 3


def test_table_ends_at_the_horizon(paths):
    table = range_table(paths)
    assert list(table.index) == [63, 126, 189, 252]
    assert table.iloc[-1].to_list() == pytest.approx(band(paths)[:, -1])
    assert list(range_table(paths[:2]).index) == [1]


def test_report_works_offline_and_escapes_names(prices, paths, tmp_path):
    output = tmp_path / "report.html"
    write_report(prices.rename("M&M"), estimate(prices), paths, output)
    html = output.read_text(encoding="utf-8")
    assert "M&amp;M: ₹" in html
    assert 'src="https://' not in html
