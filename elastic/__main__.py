"""Command line: python -m elastic {simulate,elasticity,backtest} ..."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


def _load(path: str) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date"])


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="elastic", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("simulate", help="write synthetic sales and product tables")
    s.add_argument("--products", type=int, default=16)
    s.add_argument("--stores", type=int, default=4)
    s.add_argument("--days", type=int, default=730)
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--out", default="out")

    e = sub.add_parser("elasticity", help="estimate own-price elasticity per product")
    e.add_argument("--data", default="out")
    e.add_argument("--naive", action="store_true", help="also fit the no-controls model")

    b = sub.add_parser("backtest", help="rolling-origin backtest of the demand models")
    b.add_argument("--data", default="out")
    b.add_argument("--folds", type=int, default=3)

    args = p.parse_args(argv)
    pd.set_option("display.width", 120)

    if args.command == "simulate":
        from .simulate import simulate

        sales, products = simulate(args.products, args.stores, args.days, args.seed)
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        sales.to_csv(out / "sales.csv", index=False)
        products.to_csv(out / "products.csv", index=False)
        print(f"wrote {len(sales)} sales rows for {len(products)} products to {out}")

    elif args.command == "elasticity":
        from .elasticity import compare_to_truth, estimate
        from .features import add_calendar

        sales = add_calendar(_load(f"{args.data}/sales.csv"))
        products = pd.read_csv(f"{args.data}/products.csv")
        for controls in ([False, True] if args.naive else [True]):
            m = compare_to_truth(estimate(sales, controls=controls), products)
            label = "with controls" if controls else "naive (price only)"
            print(f"\n{label}: MAE {m['error'].abs().mean():.3f}, mean error {m['error'].mean():+.3f}, "
                  f"95% CI covers truth for {m['covered'].sum()}/{len(m)} products")
            print(m[["product", "category", "true_elasticity", "elasticity", "se"]].round(3).to_string(index=False))

    elif args.command == "backtest":
        from .backtest import backtest, summarize
        from .features import build

        metrics, _ = backtest(build(_load(f"{args.data}/sales.csv")), n_folds=args.folds)
        print(metrics.round(3).to_string(index=False))
        print("\nmean over folds:")
        print(summarize(metrics).round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
