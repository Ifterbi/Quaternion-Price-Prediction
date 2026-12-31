"""
Do three indicators firing close together say anything about the next months?

Ten indicators each have an "up" and a "down" event.  A pattern is three events of
different indicators within one or three months of each other.  It is complete on
the day the last one fires, and is judged by the price over the next three or six
months, compared with that market's own average.  That makes 3,840 patterns, so
many look good by luck.

Fixed before seeing any result:

- Search on early years only (stock indexes before 2000, coins before 2022) and
  keep the ten strongest sets of three that happened at least 15 times.
- Test those ten, in the direction found, on the later years.  A pattern works if
  fewer than 5% of slides do as well, counting the best of the ten, and it points
  the same way in the other group of markets.
- "Persistence" asks the same of all patterns at once: do the ones that were strong
  early tend to be strong later?  It is a rank correlation, 0 if there is no link.

Slides move all markets' prices along by the same number of days against the
patterns, so markets that move together still do.

Whatever passes, or nearly does, is then looked at more closely: do fewer indicators
do as well, does it hold in markets left out of the search, and how many separate
moments is it really based on?

    python long_patterns.py
"""

from itertools import combinations, product

import numpy as np
import pandas as pd

from progress import track
from trading_rules import _measure, rule_position, year_length

GROUPS = {
    "stocks": (["^GSPC", "^IXIC", "^N225", "^FTSE", "^GDAXI", "^HSI", "^RUT"], "1950-01-01", "2000-01-01"),
    "coins": (["BTC-USD", "ETH-USD", "LTC-USD", "XRP-USD", "BNB-USD", "ADA-USD", "DOGE-USD"], "2014-01-01", "2022-01-01"),
}
UNUSED = {  # Kept out of the search, to look closer at what it finds.
    "stocks": ["^FCHI", "^AXJO", "^KS11", "^TWII", "^GSPTSE", "^STI", "^BSESN", "^SSMI", "^AEX", "^IBEX"],
    "coins": ["BCH-USD", "XLM-USD", "TRX-USD", "LINK-USD", "ETC-USD", "XMR-USD", "DASH-USD", "ZEC-USD", "EOS-USD", "NEO-USD"],
}
MONTHS_APART = [1, 3]
MONTHS_AHEAD = [3, 6]
MIN_TIMES = 15
BEST = 10
SLIDES = 1000
CHUNK = 480

# Each indicator's up and down event.
EVENTS = [
    "12-month momentum turns up", "12-month momentum turns down",
    "new 52-week high", "new 52-week low",
    "price crosses above 50-day average", "price crosses below 50-day average",
    "price crosses above 200-day average", "price crosses below 200-day average",
    "50-day average crosses above 200-day", "50-day average crosses below 200-day",
    "RSI overbought (above 70)", "RSI oversold (below 30)",
    "MACD crosses above its signal", "MACD crosses below its signal",
    "price above upper Bollinger band", "price below lower Bollinger band",
    "price regains the 61.8% Fibonacci level", "price loses the 61.8% Fibonacci level",
    "volatility jumps (1.5x usual)", "volatility dries up (0.7x usual)",
]


def patterns(size: int) -> np.ndarray:
    """Every set of *size* events that uses each indicator once."""
    sets = [[2 * i + side for i, side in zip(chosen, sides)]
            for chosen in combinations(range(len(EVENTS) // 2), size) for sides in product((0, 1), repeat=size)]
    return np.array(sets)


def blocks() -> list[tuple[np.ndarray, int, int]]:
    """(sets of events, months apart, months ahead).  Single events need no span."""
    out = []
    for size in (1, 2, 3):
        for apart, ahead in product(MONTHS_APART if size > 1 else [1], MONTHS_AHEAD):
            sets = patterns(size)
            out += [(sets[i:i + CHUNK], apart, ahead) for i in range(0, len(sets), CHUNK)]
    return out


def listing() -> pd.DataFrame:
    """One row per pattern, in the order that evaluate() uses."""
    return pd.DataFrame([(tuple(s), len(s), apart, ahead) for sets, apart, ahead in blocks() for s in sets.tolist()],
                        columns=["events", "size", "apart", "ahead"])


def find_events(close: pd.Series) -> pd.DataFrame:
    """Days on which each event fires.  Empty rows until every indicator is known.

    Only closing prices are used, because old index data has nothing else.
    """
    candles = pd.DataFrame({c: close for c in ("Open", "High", "Low", "Close")}).assign(Volume=1.0)
    m = _measure(candles)
    year = year_length(close.index)
    average = m["average"]
    swing = np.log(close).diff().rolling(20).std()
    swing = swing / swing.rolling(year).median()
    fibonacci = rule_position("fibonacci", m)
    place = (close - average[20]) / m["spread"].clip(lower=1e-12)
    states = [
        m["momentum"] > 0, m["momentum"] <= 0,
        close >= m["top"], close <= m["bottom"],
        close > average[50], close <= average[50],
        close > average[200], close <= average[200],
        average[50] > average[200], average[50] <= average[200],
        m["rsi"] > 70, m["rsi"] < 30,
        m["macd"] > m["macd_signal"], m["macd"] <= m["macd_signal"],
        place > 2, place < -2,
        fibonacci == 1, fibonacci == 0,
        swing > 1.5, swing < 0.7,
    ]
    now = pd.concat(states, axis=1, keys=EVENTS)
    known = pd.concat([m["momentum"], m["top"], fibonacci, swing, m["macd_signal"]], axis=1).notna().all(axis=1)
    fired = now & ~now.shift(1, fill_value=True)
    return fired[known & known.shift(1, fill_value=False)]


def _recent(fired: np.ndarray, days: int) -> np.ndarray:
    """Whether each column was true on any of the last *days* rows, this one included."""
    total = np.cumsum(fired, axis=0, dtype=np.int32)
    total[days:] -= total[:-days].copy()
    return total > 0


def find_complete(fired: np.ndarray, sets: np.ndarray, days: int) -> np.ndarray:
    """Days on which an event of a set fires while the others did in the last *days* rows."""
    recent = _recent(fired, days)
    every, today = np.ones((len(fired), len(sets)), bool), np.zeros((len(fired), len(sets)), bool)
    for column in sets.T:
        every &= recent[:, column]
        today |= fired[:, column]
    return every & today


def prepare(prices: dict[str, pd.Series]) -> dict[str, tuple[pd.DataFrame, pd.Series]]:
    """Events and next-day returns (log) of each market, all on one calendar."""
    out = {}
    for ticker, close in prices.items():
        if year_length(close.index) != 365:  # Holidays differ by country: count weekdays.
            close = close.asfreq("B", method="ffill")
        ahead = np.log(close.shift(-1) / close)
        fired = find_events(close)
        out[ticker] = fired, ahead[fired.index]
    return out


def evaluate(markets: dict, start=None, end=None, slides: int = SLIDES, parts=None) -> tuple[np.ndarray, np.ndarray]:
    """Strength of every pattern from *start* until *end*, and how many times each happened.

    *parts* limits it to some patterns, in the form that blocks() returns.

    Column 0 is the truth and the others are slides.  The strength is the sum of
    the daily returns while a pattern counts, each measured against the market's
    average and usual move, divided by the root of the number of days.  It is then
    scaled so that slides have mean 0 and spread 1.
    """
    calendar = sorted(set().union(*(fired.index for fired, _ in markets.values())))
    calendar = pd.DatetimeIndex(calendar)
    calendar = calendar[(calendar >= (start or calendar[0])) & (calendar < (end or calendar[-1]))]
    n, parts = len(calendar), parts or blocks()
    edge = n // 20
    offsets = np.concatenate([[0], np.random.default_rng(0).integers(edge, n - edge, slides)])
    slid = (np.arange(n)[:, None] - offsets) % n
    total = [np.zeros((len(sets), slides + 1), np.float32) for sets, _, _ in parts]
    days = [t.copy() for t in total]
    times = [np.zeros(len(sets), int) for sets, _, _ in parts]
    for fired, ahead in markets.values():
        month = round(year_length(fired.index) / 12)
        rows = calendar.get_indexer(fired.index)
        inside = rows >= 0
        if inside.sum() < month * 12:
            continue
        r = ahead[inside]
        moves, exists = np.zeros(n, np.float32), np.zeros(n, np.float32)
        moves[rows[inside]] = ((r - r.mean()) / r.std()).fillna(0)
        exists[rows[inside]] = r.notna()
        moves, exists = moves[slid], exists[slid]
        for k, (sets, apart, months) in enumerate(parts):
            held = _recent(find_complete(fired.to_numpy(), sets, apart * month), months * month)[inside]
            times[k] += held[0] + (held[1:] & ~held[:-1]).sum(axis=0)
            full = np.zeros((n, len(sets)), np.float32)
            full[rows[inside]] = held
            total[k] += full.T @ moves
            days[k] += full.T @ exists
    strength = np.concatenate(total) / np.sqrt(np.maximum(np.concatenate(days), 1))
    spread = strength[:, 1:].std(axis=1, keepdims=True)
    strength = (strength - strength[:, 1:].mean(axis=1, keepdims=True)) / np.where(spread > 1e-6, spread, np.inf)
    return strength, np.concatenate(times)


def pick_best(strength: np.ndarray, times: np.ndarray, table: pd.DataFrame) -> list[int]:
    """The strongest sets of three from the search, each set once."""
    usable = table.assign(z=np.abs(strength[:, 0]))[(table["size"] == 3) & (times >= MIN_TIMES)]
    return usable.sort_values("z", ascending=False).drop_duplicates("events").index[:BEST].tolist()


def persistence(early: np.ndarray, late: np.ndarray, usable: np.ndarray) -> tuple[float, float]:
    """Rank correlation of early and late strength, and how often a slide does as well."""
    ranks = lambda values: pd.DataFrame(values).rank().to_numpy()
    a, b = ranks(early[usable, :1]), ranks(late[usable])
    a, b = a - a.mean(axis=0), b - b.mean(axis=0)
    link = (a * b).sum(axis=0) / np.sqrt((a ** 2).sum() * (b ** 2).sum(axis=0))
    return float(link[0]), float((link[1:] >= link[0]).mean())


def after(markets: dict, pattern, start=None, end=None) -> dict:
    """What followed each time, in plain numbers.

    Averages are geometric, or a few huge coin rallies would decide everything.
    "moments" counts times that are further apart than the months looked ahead,
    whichever market they were in: markets that jump together count once.
    """
    moves, usual, rose, dates = [], [], [], []
    for fired, ahead in markets.values():
        month = round(year_length(fired.index) / 12)
        days = pattern.ahead * month
        complete = find_complete(fired.to_numpy(), np.array([pattern.events]), pattern.apart * month)[:, 0]
        future = ahead.rolling(days).sum().shift(1 - days).to_numpy()
        inside = ((fired.index >= (start or fired.index[0])) & (fired.index < (end or fired.index[-1]))
                  & np.isfinite(future))
        if not inside.any():
            continue
        last = -days
        for t in np.flatnonzero(complete & inside):
            if t - last >= days:  # Don't count the same months twice.
                moves.append(future[t])
                usual.append(future[inside].mean())
                rose.append((future[inside] > 0).mean())
                dates.append(fired.index[t])
                last = t
    if not moves:
        return {"times": 0, "moments": 0, "move_%": np.nan, "gap_%": np.nan, "rose_%": np.nan, "usually_rose_%": np.nan}
    moments, last = 0, pd.Timestamp.min
    for date in sorted(dates):
        if date >= last + pd.DateOffset(months=pattern.ahead):
            moments, last = moments + 1, date
    moves, usual = np.array(moves), np.array(usual)
    return {"times": len(moves), "moments": moments, "move_%": np.expm1(moves.mean()) * 100,
            "gap_%": np.expm1((moves - usual).mean()) * 100, "rose_%": (moves > 0).mean() * 100,
            "usually_rose_%": np.mean(rose) * 100}


def describe(pattern) -> str:
    return " + ".join(EVENTS[e] for e in pattern.events) + f" | within {pattern.apart}m, next {pattern.ahead}m"


def look_closer(markets: dict, unused: dict, split: str, pattern, sign: float) -> None:
    """Try to break a pattern: fewer indicators, markets not used so far, and one market at a time."""
    smaller = [c for size in (1, 2) for c in combinations(pattern.events, size)]
    parts = [(np.array([list(c)]), pattern.apart, pattern.ahead) for c in [pattern.events, *smaller]]
    late = evaluate(markets, split, None, parts=parts)[0] * sign
    print(f"\n{describe(pattern)}")
    print(f"  later years: strength {late[0, 0]:+.2f}; " + "; ".join(
        f"{' + '.join(EVENTS[e] for e in c)} {z:+.2f}" for c, z in zip(smaller, late[1:, 0])))
    for name, group, start in (("unused markets, all years", unused, None), ("unused markets, later years", unused, split)):
        z = evaluate(group, start, None, parts=parts[:1])[0][0] * sign
        f = after(group, pattern, start=start)
        print(f"  {name}: strength {z[0]:+.2f} (luck {np.mean(z[1:] >= z[0]):.0%}), {f['times']} times, "
              f"{f['moments']} moments, gap {f['gap_%']:+.1f}%, rose {f['rose_%']:.0f}% (usually {f['usually_rose_%']:.0f}%)")
    alone = {t: after({t: m}, pattern, start=split) for t, m in markets.items()}
    print("  gap per market, later years: " + ", ".join(f"{t} {f['gap_%']:+.0f}% ({f['times']})" for t, f in alone.items()))


def main() -> None:
    from rules_verdict import load

    tickers = {(g, "used"): GROUPS[g][0] for g in GROUPS} | {(g, "unused"): UNUSED[g] for g in GROUPS}
    wanted = [(key, t) for key, names in tickers.items() for t in names]
    prices = {key: {} for key in tickers}
    for key, ticker in track(wanted, len(wanted), "Downloading"):
        prices[key][ticker] = load(ticker, GROUPS[key[0]][1])["Close"].astype(float)
    prepared = {key: prepare(p) for key, p in prices.items()}
    markets = {g: prepared[g, "used"] for g in GROUPS}
    table = listing()
    runs = [(g, part, None if part == "early" else split, split if part == "early" else None)
            for g, (_, _, split) in GROUPS.items() for part in ("early", "late")]
    results = {(g, part): evaluate(markets[g], start, end) for g, part, start, end in track(runs, len(runs), "Searching")}

    for group, (_, _, split) in GROUPS.items():
        (early, times), (late, late_times) = results[group, "early"], results[group, "late"]
        print(f"\n=== {group}: search before {split}, test after ===")
        for size in (1, 2, 3):
            usable = ((table["size"] == size) & (times >= MIN_TIMES) & (late_times > 0)).to_numpy()
            if usable.sum() < 5:
                print(f"{size} at a time: too few patterns happened {MIN_TIMES} times")
                continue
            strongest = np.abs(early[usable]).max(axis=0)
            link, luck = persistence(early, late, usable)
            print(f"{size} at a time: {usable.sum()} patterns, strongest in the search {strongest[0]:.2f} "
                  f"(luck does as well {np.mean(strongest[1:] >= strongest[0]):.0%}), "
                  f"persistence {link:+.2f} (luck {luck:.0%})")
        best = pick_best(early, times, table)
        sign = np.sign(early[best, 0])[:, None]
        signed = late[best] * sign
        other = next(g for g in GROUPS if g != group)
        elsewhere = (results[other, "early"][0][best] + results[other, "late"][0][best]) / 2 ** 0.5 * sign
        rows = []
        for i, k in enumerate(best):
            pattern = table.loc[k]
            found, later = after(markets[group], pattern, end=split), after(markets[group], pattern, start=split)
            of_all = float((signed[:, 1:].max(axis=0) >= signed[i, 0]).mean())
            rows.append({
                "search_n": found["times"], "search_gap": found["gap_%"], "test_n": later["times"],
                "moments": later["moments"], "test_gap": later["gap_%"], "test_rose": later["rose_%"],
                "usually": later["usually_rose_%"],
                "luck_alone": float((signed[i, 1:] >= signed[i, 0]).mean()), "luck_of_10": of_all,
                "elsewhere": elsewhere[i, 0], "works": of_all < 0.05 and elsewhere[i, 0] > 0,
            })
            print(f"{i + 1}. {describe(pattern)}")
        rows = pd.DataFrame(rows, index=range(1, len(best) + 1))
        print(rows.to_string(float_format=lambda v: f"{v:.2f}"))
        same = (signed[:, 0] > 0).sum() if best else 0
        print(f"Pointed the same way later: {same} of {len(best)}")
        works = rows.index[rows["works"].astype(bool)].tolist() if best else []
        print("VERDICT:", f"patterns {works} pass" if works else "none shown to work")
        close = [best[i - 1] for i in rows.index[rows["luck_of_10"] < 0.10]] if best else []
        if close:
            print("\nLooking closer (chosen after seeing the results above, so this can only weaken them):")
        for k in close:
            look_closer(markets[group], prepared[group, "unused"], split, table.loc[k], float(np.sign(early[k, 0])))


if __name__ == "__main__":
    main()
