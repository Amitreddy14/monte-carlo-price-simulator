import pandas as pd
import pytest

from monte_carlo.data import demo_prices


@pytest.fixture
def prices() -> pd.Series:
    return demo_prices()
