"""Run the real Streamlit script without a browser or the network."""

import pandas as pd
import pytest
import streamlit as st
import yfinance
from streamlit.testing.v1 import AppTest

from monte_carlo.data import demo_prices


@pytest.fixture
def close() -> pd.DataFrame:
    return demo_prices().to_frame("Close")


@pytest.fixture
def app(monkeypatch, close) -> AppTest:
    monkeypatch.setattr(yfinance, "download", lambda *a, **k: close)
    app = AppTest.from_file("../streamlit_app.py", default_timeout=60)
    st.cache_data.clear()
    return app.run()


def test_app_renders_live_and_made_up_prices(app):
    assert not app.exception
    assert app.subheader[0].value.startswith("RELIANCE: ₹")
    assert len(app.metric) == 3
    assert not app.warning
    app.radio[0].set_value("Made-up stock").run()
    assert not app.exception
    assert app.subheader[0].value.startswith("DEMO: ₹")


def test_target_answers_with_a_share_of_paths(app):
    app.number_input[1].set_value(0.0)
    app.run()
    assert not app.exception
    shares = [m.value for m in app.markdown if "finish at or above" in m.value]
    assert len(shares) == 1


@pytest.mark.parametrize("label", ["3 months", "2 years"])
def test_every_horizon_and_lookback_runs(app, label):
    app.radio[1].set_value(label)
    app.slider[0].set_value(10).run()
    assert not app.exception


def test_big_jump_gets_a_warning(app, close):
    close.iloc[-100:] *= 0.5
    st.cache_data.clear()
    app.run()
    assert "demerger or split" in app.warning[0].value


def test_failure_is_explained(app, monkeypatch):
    st.cache_data.clear()
    monkeypatch.setattr(yfinance, "download", lambda *a, **k: pd.DataFrame())
    app.run()
    assert not app.exception
    assert "returned no prices" in app.error[0].value
    assert "made-up stock" in app.info[0].value
