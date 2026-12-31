"""A progress bar with the time left, for anything that takes a while."""

import sys
import time

WIDTH = 30


def _clock(seconds: float) -> str:
    minutes, seconds = divmod(int(seconds), 60)
    return f"{minutes}:{seconds:02d}"


def track(items, total: int, label: str = ""):
    """Yield each of *items* and show how many of *total* are done.

    In a terminal the bar redraws itself.  Elsewhere, such as a log file, it
    prints a line every 5%.
    """
    live = sys.stdout.isatty()
    started, last_step = time.monotonic(), -1

    def show(done):
        nonlocal last_step
        step = done * 20 // total
        if not live and step == last_step:
            return
        last_step = step
        passed = time.monotonic() - started
        filled = done * WIDTH // total
        left = f"{_clock(passed / done * (total - done))} left" if done else "starting"
        line = (f"{label} [{'#' * filled}{'-' * (WIDTH - filled)}] {done * 100 // total:3d}%  "
                f"{done}/{total}  {_clock(passed)} passed, {left}")
        print(f"\r{line}   " if live else line, end="" if live else "\n", flush=True)

    show(0)
    for done, item in enumerate(items, 1):
        yield item
        show(done)
    if live:
        print()
