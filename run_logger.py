"""Minimal metric logger with the interface mpo.py uses (replaces leutils.logger).

    log(key, value)   numeric values are averaged until the next dump; strings are printed at the dump
    dump(path)        appends one row (means since the last dump) to a CSV file and prints a summary line
    Dashboard(...)    context manager placeholder; `stop_requested` becomes True on Ctrl-C, so the
                      training loop can stop cleanly and still close its environments
"""

import csv
import signal
import time
from collections import defaultdict

_values = defaultdict(list)
_messages = {}
_rows = []


def log(key, value):
    if isinstance(value, str):
        _messages[key] = value
    else:
        _values[key].append(float(value))


def dump(path):
    row = {"time": round(time.time(), 1)}
    row.update({k: sum(v) / len(v) for k, v in _values.items() if v})
    _rows.append(row)
    keys = list(dict.fromkeys(k for r in _rows for k in r))  # union, in first-seen order
    with open(path, "w", newline="") as f:  # rewritten each dump, so new keys get a column
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(_rows)
    for message in _messages.values():
        print(message, flush=True)
    _values.clear()
    _messages.clear()


class Dashboard:
    def __init__(self, title="", enabled=True):
        self.title = title
        self.stop_requested = False

    def __enter__(self):
        print(f"[{self.title}] training (Ctrl-C to stop after the current step)", flush=True)
        self._previous_handler = signal.signal(signal.SIGINT, self._request_stop)
        return self

    def _request_stop(self, *_):
        if self.stop_requested:  # second Ctrl-C: stop immediately
            raise KeyboardInterrupt
        self.stop_requested = True

    def __exit__(self, *exc):
        signal.signal(signal.SIGINT, self._previous_handler)
        return False
