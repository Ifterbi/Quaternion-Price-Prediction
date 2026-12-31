"""
Draws the expected high and low over the Bitcoin price, as one HTML page.

Each day's band was forecast at the close of the day before (price_bounds.py,
with the weekday).  Two patterns are marked because they looked interesting on
Bitcoin.  They did not hold up on other coins, so they are not signals.

    python bounds_chart.py    # writes visualizations/price_bounds.html
"""

import json
import os

import pandas as pd

from price_bounds import daily_bands

ROOT = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = os.path.join(ROOT, "static", "price_bounds_template.html")
CHART_JS = os.path.join(ROOT, "static", "vendor", "chart.min.js")
OUTPUT = os.path.join(ROOT, "visualizations", "price_bounds.html")


def render(bands: pd.DataFrame) -> str:
    done = bands.dropna(subset=["close"])
    data = {
        "days": bands.index.strftime("%Y-%m-%d").tolist(),
        **{c: [None if pd.isna(v) else round(float(v), 2) for v in bands[c]]
           for c in ("close", "day_high", "day_low", "band_high", "band_low", "width")},
        **{c: bands[c].astype(int).tolist() for c in ("strong", "weak")},
        "inside": round(float(done["close"].between(done["band_low"], done["band_high"]).mean() * 100)),
    }
    with open(TEMPLATE, encoding="utf-8") as template, open(CHART_JS, encoding="utf-8") as library:
        page = template.read()
        return page.replace("/*DATA*/null", json.dumps(data)).replace("/*CHART_JS*/", library.read())


def main() -> None:
    from data_fetcher import fetch_bitcoin_data, get_ohlcv
    from range_verdict import FIRST_DAY, TICKER

    candles = get_ohlcv(fetch_bitcoin_data(ticker_primary=TICKER, ticker_fallback=TICKER, start=FIRST_DAY))
    # Today's candle isn't finished until midnight UTC.
    today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    bands = daily_bands(candles[candles.index < today])
    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    with open(OUTPUT, "w", encoding="utf-8") as page:
        page.write(render(bands))
    print(bands.tail(4).round(2).to_string())
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
