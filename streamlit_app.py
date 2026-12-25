"""Web app: `uv run streamlit run streamlit_app.py`."""

from datetime import date, timedelta

import pandas as pd
import streamlit as st

from monte_carlo.calibration import EXPECTED, past_bands
from monte_carlo.chart import fan_chart, finish_chart, headline, range_table
from monte_carlo.data import DEFAULT_STOCK, DataError, demo_prices, download
from monte_carlo.estimate import TRADING_DAYS, estimate, log_returns
from monte_carlo.simulate import DEFAULT_PATHS, band, chance_above, simulate

CHOICES = [
    DEFAULT_STOCK,
    "INFY",
    "ITC",
    "HDFCBANK",
    "ICICIBANK",
    "HINDUNILVR",
    "TCS",
    "SBIN",
    "BHARTIARTL",
    "LT",
    "MARUTI",
    "SUNPHARMA",
    "TITAN",
    "ASIANPAINT",
    "BAJFINANCE",
]
HORIZONS = {"3 months": 63, "6 months": 126, "1 year": 252, "2 years": 504}
NO_TOOLBAR = {"displayModeBar": False}  # on phones it covers the chart titles
BIG_MOVE = 0.25  # NSE stocks rarely move this much in a day without a corporate action


@st.cache_data(ttl="6h", max_entries=100, show_spinner="Fetching prices from Yahoo Finance...")
def yahoo_prices(stock: str, end: date) -> pd.Series:
    return download(stock, end)


@st.cache_data(max_entries=100, show_spinner="Checking past forecasts...")
def past_check(prices: pd.Series, lookback: int, horizon: int) -> pd.DataFrame:
    return past_bands(prices, lookback, horizon)


st.set_page_config(page_title="Monte Carlo Price Simulator", page_icon="🎲", layout="wide")
st.title("Monte Carlo Price Simulator")
st.write(
    "One price target is a guess. A range from thousands of simulations shows what's realistic."
)

with st.sidebar:
    live = st.radio("Prices", ["Yahoo Finance", "Made-up stock"]) == "Yahoo Finance"
    stock = DEFAULT_STOCK
    if live:
        stock = (
            st.selectbox(
                "Stock", CHOICES, accept_new_options=True, help="Type any other NSE symbol."
            )
            or DEFAULT_STOCK
        )
    else:
        st.caption("Works without the internet. Its true drift is 12% and volatility 25%.")
    horizon = HORIZONS[st.radio("Look ahead", list(HORIZONS), index=2)]
    years = st.slider(
        "Years of returns to learn from",
        1,
        10,
        5,
        help="Drift and volatility are measured over this period. Try changing it.",
    )
    count = st.select_slider("Paths", [500, 1_000, 2_000, DEFAULT_PATHS, 10_000], DEFAULT_PATHS)
    seed = st.number_input("Random seed", 0, 1_000_000, 42, help="The same seed repeats a run.")

lookback = years * TRADING_DAYS
try:
    prices = yahoo_prices(stock, date.today() - timedelta(days=1)) if live else demo_prices()
    model = estimate(prices, lookback)
except DataError as exc:
    st.error(str(exc))
    if live:
        st.info("The made-up stock in the sidebar works without Yahoo Finance.")
    st.stop()

last = float(prices.iloc[-1])
paths = simulate(last, model, horizon, count, int(seed))
low, median, high = band(paths)[:, -1]

st.subheader(headline(prices, paths))
st.caption(f"Starting from ₹{last:,.2f}, the close on {prices.index[-1]:%d %b %Y}")
if log_returns(prices).iloc[-lookback:].abs().max() > BIG_MOVE:
    st.warning(
        "One day in this period moved more than 25%. That can be a demerger or split that Yahoo "
        "Finance did not adjust for, which would make the range too wide."
    )

for column, name, value in zip(
    st.columns(3),
    ("5th percentile", "Median", "95th percentile"),
    (low, median, high),
    strict=True,
):
    column.metric(name, f"₹{value:,.0f}", f"{value / last - 1:+.0%} from last close")

st.plotly_chart(fan_chart(prices, paths), theme=None, config=NO_TOOLBAR)

st.subheader("Test a price target")
# The key ties the box to the stock, so a new stock gets a new default.
target = st.number_input(
    "Target price (₹)", min_value=0.0, value=float(round(last * 1.2)), key=f"target-{prices.name}"
)
st.write(
    f"**{chance_above(paths, target):.0%}** of the paths finish at or above ₹{target:,.0f}, "
    f"which is {target / last - 1:+.0%} from the last close."
)
st.plotly_chart(finish_chart(paths, target), theme=None, config=NO_TOOLBAR)
with st.expander("The range as numbers"):
    st.dataframe(range_table(paths).style.format("₹{:,.0f}"))

st.subheader("What the model learned")
st.markdown(
    f"""
| | A year | Think of a boat |
|---|---|---|
| **Drift** | {model.drift:.1%} ± {model.drift_error:.1%} | The current that carries it |
| **Volatility** | {model.volatility:.1%} | The size of the waves |
"""
)
st.caption(
    f"From {model.days:,} daily returns. The ± is one standard error. Volatility is measured well, "
    "but drift is not, even with years of prices, and the band does not include that doubt."
)

st.subheader("Would past ranges have held?")
past = past_check(prices, lookback, horizon)
if len(past) < 12:
    st.write("There is not enough history to check. Try fewer years or a shorter look ahead.")
else:
    above = (past["Actual"] > past["High"]).mean()
    below = (past["Actual"] < past["Low"]).mean()
    st.write(
        f"The same forecast made at the start of each month since "
        f"{past['From'].iloc[0]:%B %Y}, using only prices known then: the real price landed inside "
        f"the band **{past['Inside'].mean():.0%}** of the time, above it {above:.0%} and below it "
        f"{below:.0%}. A perfect model gives about {EXPECTED:.0%}, 5% and 5%. "
        f"These {len(past)} periods overlap, so they are not independent."
    )

with st.expander("How it works"):
    st.markdown(
        r"""
1. Take daily **log returns**, $r_t = \ln(S_t / S_{t-1})$.
2. Estimate yearly **volatility** $\sigma$ and **drift** $\mu$ from their spread and average.
3. Draw a random normal shock $Z$ for every day of every path, in one NumPy array.
4. Turn shocks into prices with **geometric Brownian motion**:
   $S_{t+1} = S_t \, e^{(\mu - \sigma^2/2)\Delta t + \sigma\sqrt{\Delta t}\,Z}$
5. On each day, sort the paths and read off the 5th, 50th and 95th **percentiles**.
        """
    )
st.caption(
    "Prices exclude dividends. Real markets have more sudden jumps than this model. "
    "Not investment advice."
)
