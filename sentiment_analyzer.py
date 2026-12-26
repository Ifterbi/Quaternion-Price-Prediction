"""
Headline sentiment from a local LLM (Ollama).  Nothing leaves this machine.

Each headline stored by ``news_fetcher.py`` is rated for what it says about
Bitcoin's price: a sentiment from -1 (very bearish) to 1 (very bullish), how
relevant it is, and how confident the model is.

Scores are cached in the news database by headline, model and prompt version, so
an interrupted run carries on where it stopped and nothing is scored twice.

    python sentiment_analyzer.py              # score every unscored headline
    python sentiment_analyzer.py --evaluate   # compare with the labelled sample
"""

import argparse
import hashlib
import json
import re
import sqlite3
import time
from collections.abc import Iterable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing
from datetime import datetime, timezone

import pandas as pd
import requests

from config import (
    OLLAMA_URL,
    SENTIMENT_LABELS_PATH,
    SENTIMENT_MODEL,
    SENTIMENT_WORKERS,
)
from news_fetcher import connect, load_headlines

SENTIMENT_VALUES = {
    "very_bearish": -1.0,
    "bearish": -0.5,
    "neutral": 0.0,
    "bullish": 0.5,
    "very_bullish": 1.0,
}
LEVELS = ["low", "medium", "high"]
LABELS = ["bearish", "neutral", "bullish"]

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "sentiment": {"type": "string", "enum": list(SENTIMENT_VALUES)},
        "relevance": {"type": "string", "enum": LEVELS},
        "confidence": {"type": "string", "enum": LEVELS},
    },
    "required": ["sentiment", "relevance", "confidence"],
}

SYSTEM_PROMPT = """\
You rate one news headline for what it says about the price of Coin A, a \
cryptocurrency. Other coins are called Coin B, Coin C and so on. Use only the \
headline. Do not guess which coin, date or event it is about.

sentiment - how a typical investor holding Coin A would read the headline:
- bullish: rising price, buying or inflows, adoption, favourable regulation, or a \
positive forecast for Coin A.
- bearish: falling price, selling or outflows, hacks, bans or lawsuits, a negative \
forecast, or Coin A losing ground to another coin.
- neutral: no clear direction. This includes price roundups, how-to articles, \
company news with no effect on Coin A, news only about other coins, and open \
questions that do not lean either way.
Use very_bullish or very_bearish only for major, market-moving news.

relevance - how directly the headline is about Coin A's price or demand: high, \
medium or low.

confidence - how sure you are of the sentiment: high, medium or low."""

OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 1024, "num_predict": 60}

# ──────────────────────────────────────────────
# Masking: hide what would let the model recall what happened next
# ──────────────────────────────────────────────
OTHER_COINS = [
    r"ethereum classic|etc", r"ethereum|ether|eth", r"ripple|xrp",
    r"bitcoin[ -]cash(?! app)|bch", r"bitcoin sv|bsv", r"litecoin|ltc",
    r"cardano|ada", r"solana|sol", r"dogecoin|doge", r"shiba inu|shib",
    r"polkadot|dot", r"chainlink|link", r"binance coin|bnb", r"avalanche|avax",
    r"polygon|matic", r"tron|trx", r"stellar|xlm", r"eos", r"tezos|xtz",
    r"monero|xmr", r"terra|luna", r"cosmos|atom", r"uniswap|uni", r"pepe", r"bonk",
    r"toncoin|ton", r"tether|usdt", r"usdc", r"vechain|vet", r"near", r"iota",
    r"neo", r"dash", r"zcash|zec", r"aave", r"algorand|algo", r"filecoin|fil",
    r"sui", r"aptos|apt", r"arbitrum|arb", r"zilliqa|zil", r"waves", r"leo", r"rndr",
]
"""Coin names in any case; tickers that are also words only in capitals."""

_WORD_TICKERS = {
    "etc", "ada", "sol", "dot", "link", "luna", "atom", "uni", "ton", "near", "neo",
    "dash", "algo", "fil", "apt", "arb", "vet", "sui", "waves", "leo", "terra",
    "stellar", "cosmos", "polygon", "avalanche", "ether", "zil", "shib",
}
_MONTH = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|"
    r"aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?"
)
_DAY = r"\d{1,2}(?:st|nd|rd|th)?"
MASK_RULES = [
    (rf"\b(?:{_MONTH}\s+{_DAY}|{_DAY}\s+{_MONTH})\b(?:,?\s*20\d\d)?", "[date]"),
    (r"(?<![\d$.,/])\d{1,2}[.-]\d{1,2}[.-]20\d\d\b", "[date]"),
    (r"(?<![\d$.,/])\d{1,2}/\d{1,2}(?:/\d{2,4})?(?![\d/])", "[date]"),
    (r"(?<![\d$.,])20[0-3]\d(?![\d,.]*\d|k)", "[year]"),
    # Price levels give the date away.  Amounts in millions or more are kept.
    (r"(?:US)?\$\s?\d[\d,]*(?:\.\d+)?(?:\s?k)?\b(?!\s?(?:[mbt]n?\b|million|billion|trillion))"
     r"(?![\d,.]*\d)", "[price]"),
    (r"\b(?:USD\s?)?\d[\d,]*(?:\.\d+)?k\b(?!\s*(?:bitcoin|btc|coins?))", "[price]"),
]


def _coin_regex(names: str) -> re.Pattern:
    parts = []
    for name in names.split("|"):
        if name in _WORD_TICKERS:
            parts += [name.upper(), name.capitalize()] if len(name) > 4 else [name.upper()]
        else:
            parts.append(f"(?i:{name})")
    return re.compile(rf"\b(?:{'|'.join(parts)})\b")


_COIN_PATTERNS = [_coin_regex(names) for names in OTHER_COINS]
_COIN_A = re.compile(r"\b(?:bitcoin|btc)\b", re.IGNORECASE)


def mask_headline(title: str) -> str:
    """
    Replace coin names, dates and price levels with placeholders.

    The model was released after these headlines, so it may remember what
    happened next.  This is a partial defence: company and people names stay.
    """
    text = title
    for pattern, placeholder in MASK_RULES:
        text = re.sub(pattern, placeholder, text, flags=re.IGNORECASE)

    found = []
    for i, pattern in enumerate(_COIN_PATTERNS):
        match = pattern.search(text)
        if match:
            found.append((match.start(), i))
            text = pattern.sub(lambda m, i=i: f"\0{i}\0".ljust(len(m.group()), "\1"), text)
    text = _COIN_A.sub("Coin A", text)
    for letter, (_, i) in zip("BCDEFGHIJKLMNOPQRSTUVWXYZ", sorted(found)):
        text = text.replace(f"\0{i}\0", f"Coin {letter}")
    text = re.sub(r"\0\d+\0", "another coin", text).replace("\1", "")
    return re.sub(r"(Coin [A-Z]) \(\$?\1\)", r"\1", text)


def _version() -> str:
    """Changes whenever anything that can change a score changes."""
    parts = [SYSTEM_PROMPT, RESPONSE_SCHEMA, OPTIONS, OTHER_COINS,
             sorted(_WORD_TICKERS), MASK_RULES]
    return hashlib.sha256(json.dumps(parts).encode("utf-8")).hexdigest()[:12]


PROMPT_VERSION = _version()

# ──────────────────────────────────────────────
# Ollama
# ──────────────────────────────────────────────


class OllamaUnavailable(RuntimeError):
    """Ollama is not running, or the model is not installed."""


def check_ollama(model: str = SENTIMENT_MODEL) -> None:
    """Raise ``OllamaUnavailable`` with a fix the user can act on."""
    try:
        reply = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        reply.raise_for_status()
        names = {m["name"] for m in reply.json()["models"]}
    except requests.RequestException as exc:
        raise OllamaUnavailable(
            f"Ollama is not answering at {OLLAMA_URL}. Start the Ollama app and try again."
        ) from exc
    if model not in names and f"{model}:latest" not in names:
        raise OllamaUnavailable(f"Model missing. Run: ollama pull {model}")


def parse_reply(content: str) -> dict:
    """Turn the model's JSON into a score; raises ``ValueError`` if malformed."""
    data = json.loads(content)
    try:
        score = {
            "sentiment": SENTIMENT_VALUES[data["sentiment"]],
            "relevance": data["relevance"],
            "confidence": data["confidence"],
        }
    except (KeyError, TypeError) as exc:
        raise ValueError(f"unexpected reply: {content!r}") from exc
    if score["relevance"] not in LEVELS or score["confidence"] not in LEVELS:
        raise ValueError(f"unexpected reply: {content!r}")
    return score


def score_title(title: str, model: str = SENTIMENT_MODEL) -> dict:
    """Ask the model to rate one headline."""
    reply = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Headline: {mask_headline(title)}"},
            ],
            "format": RESPONSE_SCHEMA,
            "options": OPTIONS,
            "think": False,
            "stream": False,
            "keep_alive": "10m",
        },
        timeout=300,  # the first request also loads the model
    )
    reply.raise_for_status()
    return parse_reply(reply.json()["message"]["content"])


# ──────────────────────────────────────────────
# Cache
# ──────────────────────────────────────────────
SCORES_SCHEMA = """
CREATE TABLE IF NOT EXISTS sentiment_scores (
    title          TEXT NOT NULL,
    model          TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    sentiment      REAL NOT NULL,   -- -1 very bearish ... 1 very bullish
    relevance      TEXT NOT NULL,   -- low, medium or high
    confidence     TEXT NOT NULL,   -- low, medium or high
    scored_at      TEXT NOT NULL,   -- UTC
    PRIMARY KEY (title, model, prompt_version)
)
"""


def load_scores(conn: sqlite3.Connection, model: str = SENTIMENT_MODEL) -> pd.DataFrame:
    """Scores from this model and the current prompt, one row per title."""
    conn.execute(SCORES_SCHEMA)
    return pd.read_sql_query(
        """SELECT title, sentiment, relevance, confidence FROM sentiment_scores
           WHERE model = ? AND prompt_version = ?""",
        conn,
        params=(model, PROMPT_VERSION),
    )


def score_headlines(
    conn: sqlite3.Connection,
    titles: Iterable[str],
    model: str = SENTIMENT_MODEL,
    workers: int = SENTIMENT_WORKERS,
    max_failures: int = 20,
) -> tuple[int, int]:
    """
    Score the titles not yet in the cache.  Returns ``(scored, failed)``.

    Each score is saved as it arrives.  A failed headline is skipped, and tried
    again on the next run; too many failures in a row stop the run.
    """
    done = set(load_scores(conn, model)["title"])
    todo = [t for t in dict.fromkeys(titles) if t not in done]
    if not todo:
        return 0, 0
    check_ollama(model)

    scored = failed = in_a_row = 0
    started = time.monotonic()
    queue = iter(todo)
    with ThreadPoolExecutor(workers) as pool:
        pending = {}

        def fill():
            while len(pending) < workers * 2 and (t := next(queue, None)) is not None:
                pending[pool.submit(score_title, t, model)] = t

        fill()
        while pending:
            for future in wait(pending, return_when=FIRST_COMPLETED).done:
                title = pending.pop(future)
                try:
                    score = future.result()
                except (requests.RequestException, ValueError) as exc:
                    failed += 1
                    in_a_row += 1
                    if in_a_row >= max_failures:
                        raise OllamaUnavailable(
                            f"Stopped after {in_a_row} failures in a row. Last error: {exc}"
                        ) from exc
                    continue
                in_a_row = 0
                now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                with conn:
                    conn.execute(
                        "INSERT OR REPLACE INTO sentiment_scores VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (title, model, PROMPT_VERSION, score["sentiment"],
                         score["relevance"], score["confidence"], now),
                    )
                scored += 1
                if scored % 500 == 0:
                    rate = scored / (time.monotonic() - started)
                    left = (len(todo) - scored - failed) / rate / 60
                    print(f"{scored:,}/{len(todo):,} scored, about {left:.0f} min left", flush=True)
            fill()
    return scored, failed


# ──────────────────────────────────────────────
# Check against labelled headlines
# ──────────────────────────────────────────────


def direction(sentiment: float) -> str:
    return "bullish" if sentiment > 0 else "bearish" if sentiment < 0 else "neutral"


def read_labels(path: str = SENTIMENT_LABELS_PATH) -> pd.DataFrame:
    """Labelled headlines; ``your_label`` overrides ``claude_label`` where filled in."""
    df = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    yours = df["your_label"].str.strip().str.lower()
    df["label"] = yours.where(yours != "", df["claude_label"])
    bad = sorted(set(df["label"]) - set(LABELS))
    if bad:
        raise ValueError(f"{path}: labels must be one of {LABELS}, found {bad}")
    df["yours"] = yours != ""
    return df


def agreement(labels: pd.Series, predicted: pd.Series) -> dict:
    """Agreement rate, chance-corrected agreement (kappa) and opposite calls."""
    labels, predicted = list(labels), list(predicted)
    n = len(labels)
    same = sum(a == b for a, b in zip(labels, predicted)) / n
    chance = sum(labels.count(c) * predicted.count(c) for c in LABELS) / n**2
    return {
        "n": n,
        "agree": same,
        "kappa": (same - chance) / (1 - chance) if chance < 1 else 1.0,
        "opposite": sum({a, b} == {"bullish", "bearish"} for a, b in zip(labels, predicted)),
        "majority": max(labels.count(c) for c in LABELS) / n,
    }


def evaluate(conn: sqlite3.Connection, model: str = SENTIMENT_MODEL) -> pd.DataFrame:
    """Score the labelled headlines, print the agreement and return the detail."""
    df = read_labels()
    _, failed = score_headlines(conn, df["title"], model)
    df = df.merge(load_scores(conn, model), on="title")
    df["predicted"] = df["sentiment"].map(direction)

    result = agreement(df["label"], df["predicted"])
    print(f"{result['n']} labelled headlines ({df['yours'].sum()} labelled by you), {failed} failed")
    print(f"Same direction:     {result['agree']:.0%}  (always guessing one label: {result['majority']:.0%})")
    print(f"Kappa:              {result['kappa']:.2f}")
    print(f"Opposite direction: {result['opposite']}")
    print("\nRows: label. Columns: model.")
    print(pd.crosstab(df["label"], df["predicted"]).reindex(index=LABELS, columns=LABELS, fill_value=0))
    print("\nDisagreements:")
    for row in df[df["label"] != df["predicted"]].itertuples():
        print(f"  label {row.label:<8} model {row.predicted:<8} {row.title}")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Score Bitcoin headlines with a local LLM.")
    parser.add_argument("--evaluate", action="store_true", help="compare with the labelled sample")
    parser.add_argument("--limit", type=int, help="score at most this many headlines")
    args = parser.parse_args()

    try:
        with closing(connect()) as conn:
            if args.evaluate:
                evaluate(conn)
                return
            titles = load_headlines()["title"].drop_duplicates()
            done = set(load_scores(conn)["title"])
            todo = [t for t in titles if t not in done][: args.limit]
            print(f"{len(titles) - len(todo):,} of {len(titles):,} headlines skipped, {len(todo):,} to score.")
            scored, failed = score_headlines(conn, todo)
            print(f"Scored {scored:,}, failed {failed:,}.")
    except OllamaUnavailable as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
