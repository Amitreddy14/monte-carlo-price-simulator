"""Plotly charts, and a standalone HTML report made from them."""

from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from monte_carlo.estimate import TRADING_DAYS, Estimate
from monte_carlo.simulate import PERCENTILES, Floats, band

INK = "#191919"
MUTED = "#666666"
GRID = "#ececec"
BLUE = "#257de0"
BAND_FILL = "rgba(37, 125, 224, 0.18)"
SAMPLE = "rgba(37, 125, 224, 0.22)"
SAMPLE_PATHS = 25
LABELS = ("5th percentile", "Median (50th)", "95th percentile")


def future_dates(last: pd.Timestamp, days: int) -> pd.DatetimeIndex:
    """Dates for each simulated day, spread evenly so that 252 trading days span one year."""
    return last + pd.to_timedelta(np.round(np.arange(days + 1) * 365.25 / TRADING_DAYS), unit="D")


def fan_chart(prices: pd.Series, paths: Floats) -> go.Figure:
    """The past year, then the simulated band with a few of the paths behind it."""
    dates = future_dates(prices.index[-1], len(paths) - 1)
    low, median, high = band(paths)
    past = prices.iloc[-TRADING_DAYS:]
    fig = go.Figure()
    fig.add_scatter(
        name="Past price",
        x=past.index,
        y=past,
        mode="lines",
        line={"color": INK, "width": 2},
        hovertemplate="₹%{y:,.0f}",
    )
    fig.add_scatter(
        name=LABELS[2],
        x=dates,
        y=high,
        mode="lines",
        line={"color": BLUE, "width": 1},
        showlegend=False,
        hovertemplate="₹%{y:,.0f}",
    )
    fig.add_scatter(
        name=LABELS[0],
        x=dates,
        y=low,
        mode="lines",
        line={"color": BLUE, "width": 1},
        fill="tonexty",
        fillcolor=BAND_FILL,
        showlegend=False,
        hovertemplate="₹%{y:,.0f}",
    )
    sample = paths[:, :SAMPLE_PATHS]
    # One trace with gaps between the paths is much lighter than a trace for each.
    gaps = np.full((1, sample.shape[1]), np.nan)
    fig.add_scatter(
        name=f"{sample.shape[1]} of the simulated paths",
        x=np.tile(np.append(dates.to_numpy(), np.datetime64("NaT", "ns")), sample.shape[1]),
        y=np.vstack([sample, gaps]).ravel(order="F"),
        mode="lines",
        line={"color": SAMPLE, "width": 1},
        hoverinfo="skip",
    )
    fig.add_scatter(
        name=LABELS[1],
        x=dates,
        y=median,
        mode="lines",
        line={"color": BLUE, "width": 3},
        hovertemplate="₹%{y:,.0f}",
    )
    # A swatch, so the legend explains the shading.
    fig.add_scatter(
        name="5th to 95th percentile",
        x=[None],
        y=[None],
        mode="markers",
        marker={"symbol": "square", "size": 14, "color": BAND_FILL},
    )
    for value, label in zip((low[-1], median[-1], high[-1]), ("5th", "50th", "95th"), strict=True):
        fig.add_annotation(
            x=dates[-1],
            y=value,
            text=f"{label}<br><b>₹{value:,.0f}</b>",
            showarrow=False,
            xanchor="left",
            xshift=6,
            align="left",
            font={"color": INK, "size": 13},
        )
    # The band sets the scale; a rare extreme sample path may leave the top.
    top, bottom = max(high.max(), past.max()), min(low.min(), past.min())
    pad = (top - bottom) * 0.12
    fig.update_yaxes(range=[max(bottom - pad, 0), top + pad], tickprefix="₹", tickformat=",.0f")
    fig.update_layout(hovermode="x unified")
    _style(fig, f"{prices.name}: past year and simulated range", 480)
    return fig.update_layout(margin_r=72)


def finish_chart(paths: Floats, target: float | None = None) -> go.Figure:
    """Histogram of the final prices. Bars inside the band are darker."""
    final = paths[-1]
    low, median, high = np.percentile(final, PERCENTILES)
    # Bins line up with the band edges, so every bar is wholly inside or outside.
    step = (high - low) / 24
    first = low - np.ceil((low - final.min()) / step) * step
    last = min(final.max(), np.percentile(final, 99.8))
    edges = np.arange(first, last + step, step)
    counts, _ = np.histogram(final, edges)
    middle = (edges[:-1] + edges[1:]) / 2
    inside = (middle > low) & (middle < high)
    fig = go.Figure(
        go.Bar(
            x=middle,
            y=counts / len(final),
            width=step,
            marker={
                "color": np.where(inside, BLUE, "#a9cbf3").tolist(),
                "line": {"color": "white", "width": 2},
            },
            customdata=np.column_stack([edges[:-1], edges[1:]]),
            hovertemplate="₹%{customdata[0]:,.0f} to ₹%{customdata[1]:,.0f}: %{y:.1%} of paths"
            "<extra></extra>",
        )
    )
    marks = [(low, "5th", 1.0), (median, "50th", 1.0), (high, "95th", 1.0)]
    if target is not None and edges[0] <= target <= edges[-1]:
        marks.append((target, "Your target", 1.09))
    for value, label, height in marks:
        fig.add_shape(
            type="line",
            x0=value,
            x1=value,
            y0=0,
            y1=height,
            yref="paper",
            line={"color": INK, "width": 1, "dash": "dot"},
        )
        fig.add_annotation(
            x=value,
            y=height,
            yref="paper",
            yanchor="bottom",
            text=f"{label} ₹{value:,.0f}" if label == "Your target" else label,
            showarrow=False,
            font={"color": INK, "size": 13},
            bgcolor="white",  # so the target line never crosses another label
        )
    fig.update_xaxes(tickprefix="₹", tickformat=",.0f")
    fig.update_yaxes(tickformat=".0%")
    _style(fig, f"Where the {len(final):,} paths finish", 380)
    return fig.update_layout(showlegend=False, margin_t=88)


def _style(fig: go.Figure, title: str, height: int) -> go.Figure:
    fig.update_xaxes(gridcolor=GRID, color=MUTED, zeroline=False, fixedrange=True)
    fig.update_yaxes(gridcolor=GRID, color=MUTED, zeroline=False, automargin=True, fixedrange=True)
    return fig.update_layout(
        template="plotly_white",
        title={"text": title, "x": 0, "xref": "container", "y": 0.98, "yanchor": "top"},
        title_font={"size": 15, "color": INK},
        font={"family": "Inter, system-ui, sans-serif", "color": INK},
        # Below the plot, where it can wrap on a phone without covering the title.
        legend={"orientation": "h", "yanchor": "top", "y": -0.1, "x": 0},
        height=height,
        margin={"l": 8, "r": 8, "t": 40, "b": 8},
    )


def range_table(paths: Floats) -> pd.DataFrame:
    """The band at each quarter of the horizon, for reading exact numbers."""
    days = sorted({round((len(paths) - 1) * part / 4) for part in range(1, 5)} - {0})
    table = pd.DataFrame(band(paths)[:, days].T, columns=list(LABELS))
    table.index = pd.Index(days, name="Trading days ahead")
    return table


def headline(prices: pd.Series, paths: Floats) -> str:
    low, _, high = band(paths)[:, -1]
    return (
        f"{prices.name}: ₹{low:,.0f} to ₹{high:,.0f} after {len(paths) - 1} trading days "
        "in 90% of simulations"
    )


def write_report(prices: pd.Series, model: Estimate, paths: Floats, path: Path) -> None:
    """Both charts and the table in one HTML file that works offline."""
    blocks = [
        fig.to_html(full_html=False, include_plotlyjs=i == 0, config={"displayModeBar": False})
        for i, fig in enumerate((fan_chart(prices, paths), finish_chart(paths)))
    ]
    table = range_table(paths).to_html(float_format="₹{:,.0f}".format, border=0)
    path.write_text(
        f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width">
<title>Monte Carlo Price Simulator</title>
<style>
body {{ font: 16px/1.5 Inter, system-ui, sans-serif; color: {INK}; max-width: 1080px;
        margin: 0 auto; padding: 24px 16px; }}
p {{ color: {MUTED}; }}
table {{ border-collapse: collapse; }}
th, td {{ padding: 6px 16px 6px 0; text-align: right; border-bottom: 1px solid {GRID}; }}
</style>
<h1>{escape(headline(prices, paths))}</h1>
<p>{paths.shape[1]:,} geometric Brownian motion paths from ₹{prices.iloc[-1]:,.2f} on
{prices.index[-1]:%d %b %Y}. Drift {model.drift:.1%} (standard error {model.drift_error:.1%}) and
volatility {model.volatility:.1%} a year, from {model.days:,} daily returns. A range from a simple
model, not investment advice.</p>
{"".join(blocks)}
{table}
</html>
""",
        encoding="utf-8",
    )
