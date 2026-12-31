"""
A signal learned from the values behind the well-known trading rules.

Each day is three quaternions (trading_rules.py):

    slow     12-month momentum, 52-week high, 10-month average, 12-month trend
    medium   50, 150 and 200-day averages, Fibonacci position
    fast     1-week and 1-month return, RSI with MACD, Bollinger position

The models it is compared with, the days, the trading costs and the rule for
calling the signal real are all those of signal_qnn.py, fixed before this ran.
Only the inputs are different.

    python rules_qnn.py             # train everything, then summarise
    python rules_qnn.py --summary   # summarise the saved results
"""

import os

import config
import signal_qnn
from trading_rules import compute_values

RESULTS_PATH = os.path.join(config.DATA_CACHE_DIR, "rules_qnn.csv")

if __name__ == "__main__":
    signal_qnn.main(__doc__, RESULTS_PATH, compute_values)
