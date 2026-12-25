"""Command line entry point."""

import argparse
import io
import sys
from collections.abc import Sequence
from pathlib import Path

from monte_carlo.calibration import EXPECTED, past_bands
from monte_carlo.chart import headline, range_table, write_report
from monte_carlo.data import DEFAULT_STOCK, DataError, demo_prices, download
from monte_carlo.estimate import TRADING_DAYS, estimate
from monte_carlo.simulate import DEFAULT_PATHS, chance_above, simulate


def main(argv: Sequence[str] | None = None) -> int:
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="replace")  # some Windows consoles cannot print ₹
    args = _parser().parse_args(argv)
    lookback = round(args.years * TRADING_DAYS)
    try:
        prices = demo_prices() if args.demo else download(args.stock)
        model = estimate(prices, lookback)
    except DataError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    paths = simulate(float(prices.iloc[-1]), model, args.days, args.paths, args.seed)

    print(f"{prices.name} closed at ₹{prices.iloc[-1]:,.2f} on {prices.index[-1]:%Y-%m-%d}")
    print(f"Drift       {model.drift:6.1%} a year, standard error {model.drift_error:.1%}")
    print(f"Volatility  {model.volatility:6.1%} a year, from {model.days:,} daily returns\n")
    print(range_table(paths).to_string(float_format="₹{:,.0f}".format))
    print(f"\n{headline(prices, paths)}")
    if args.target is not None:
        print(f"{chance_above(paths, args.target):.0%} finish at or above ₹{args.target:,.0f}")
    past = past_bands(prices, lookback, args.days)
    if len(past):
        print(
            f"Past check: the real price landed inside {past['Inside'].mean():.0%} of "
            f"{len(past)} earlier bands (a perfect model gives about {EXPECTED:.0%})"
        )
    write_report(prices, model, paths, args.output)
    print(f"Report saved to {args.output}")
    return 0


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="monte-carlo",
        description="Simulate a range of future prices for one NSE stock.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--stock", default=DEFAULT_STOCK, metavar="NAME")
    parser.add_argument("--years", type=float, default=5, help="years of returns to learn from")
    parser.add_argument("--days", type=_positive_int, default=TRADING_DAYS, help="days to simulate")
    parser.add_argument("--paths", type=_positive_int, default=DEFAULT_PATHS)
    parser.add_argument("--target", type=float, help="price to test against the range")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--demo", action="store_true", help="use a made-up stock, offline")
    parser.add_argument("--output", type=Path, default=Path("monte_carlo.html"))
    return parser
