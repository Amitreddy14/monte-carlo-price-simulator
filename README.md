# Monte Carlo Price Simulator

[![CI](https://github.com/Amitreddy14/monte-carlo-price-simulator/actions/workflows/ci.yml/badge.svg)](https://github.com/Amitreddy14/monte-carlo-price-simulator/actions/workflows/ci.yml)

One price target is a guess. A range from 5,000 simulated years tells you what's realistic. This
project estimates drift and volatility from daily returns, simulates geometric Brownian motion paths
in one NumPy array, and plots the 5th, 50th and 95th percentile band.

**[Open the live app](https://monte-carlo-price-simulator-cufdm4luq76oca9vdlhp5p.streamlit.app/)**

![RELIANCE: simulated range for one year](docs/simulation.png)

## Result

RELIANCE closed at ₹1,235 on 23 December 2026. After 252 trading days, 5,000 paths give:

| 5th percentile | Median | 95th percentile |
|---|---|---|
| ₹864 (-30%) | ₹1,257 (+2%) | ₹1,842 (+49%) |

This uses five years of daily returns: drift 4.2% and volatility 22.8% a year.

**Would past ranges have held?** The same forecast was repeated for each month since March 2015,
using only prices known at the time. The real price landed inside the band in 95% of 130 periods. A
perfect model gives about 90%. For ITC it was 82%, so the band can also be too narrow. The periods
overlap, so they are not independent.

## Run it

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```sh
uv sync
uv run streamlit run streamlit_app.py     # web app
uv run monte-carlo                        # range and monte_carlo.html
uv run monte-carlo --demo                 # made-up stock, works offline
uv run monte-carlo --stock INFY --years 3 --days 126 --paths 10000 --target 1500
```

## How it works

1. Daily log returns: $r_t = \ln(S_t / S_{t-1})$
2. Volatility: $\sigma = \sqrt{252} \cdot \text{std}(r)$
3. Drift: $\mu = 252 \cdot \text{mean}(r) + \sigma^2 / 2$
4. Paths, with $Z$ standard normal and $\Delta t = 1/252$:
   $S_{t+1} = S_t \, e^{(\mu - \sigma^2/2)\Delta t + \sigma\sqrt{\Delta t}\,Z}$
5. Band: the 5th, 50th and 95th percentile across all paths on each day

The paths are one array with 253 rows (days) and 5,000 columns (paths). There is no Python loop:

```python
log_growth = np.zeros((days + 1, paths))
log_growth[1:] = daily_drift + daily_volatility * rng.standard_normal((days, paths))
prices = start * np.exp(np.cumsum(log_growth, axis=0))
```

## Limits

- **Drift is mostly noise.** Its standard error here is 10.2%, larger than the 4.2% estimate, and the
  band does not include that doubt. The years you learn from matter more than the number of paths:

  | Years | Drift | Volatility | 5th to 95th percentile |
  |---|---|---|---|
  | 1 | -20% | 24% | ₹657 to ₹1,477 |
  | 3 | 4% | 22% | ₹868 to ₹1,820 |
  | 5 | 4% | 23% | ₹864 to ₹1,842 |
  | 10 | 20% | 27% | ₹928 to ₹2,287 |

- **Real prices jump.** Big daily moves happen far more often than a normal distribution allows, and
  volatility changes over time.
- Prices are adjusted for splits but not dividends. A demerger that Yahoo Finance did not adjust for
  can inflate volatility; the app warns about daily moves over 25%.
- The band holds 90% of *simulations*, not a promise about the market. This is not investment advice.

## Layout

| File | Job |
|---|---|
| `monte_carlo/data.py` | Yahoo Finance prices and a made-up stock |
| `monte_carlo/estimate.py` | Drift and volatility from daily returns |
| `monte_carlo/simulate.py` | The paths, the band and the chance of reaching a target |
| `monte_carlo/calibration.py` | Check of past bands against real prices |
| `monte_carlo/chart.py` | Plotly charts and the HTML report |
| `monte_carlo/cli.py`, `streamlit_app.py` | Command line and web app |

## Checks

GitHub Actions runs these on every pull request and every push to `main`:

```sh
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
```

The tests compare the simulation with the exact lognormal formula. They do not need the network.

## Deploy for free

1. Sign in to [Streamlit Community Cloud](https://share.streamlit.io) with GitHub.
2. Create an app from this repository: branch `main`, file `streamlit_app.py`.
3. Under advanced settings, choose Python 3.13.

Every push to `main` then redeploys the app.
