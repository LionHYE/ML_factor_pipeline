"""Throttled sample of the individuals the GP search evaluates.

The miner scores thousands of random expressions per generation but only prints
the best one per generation. A front end that wants to *show* the search needs
a steady sample of what is being tried, so this writes JSON lines to a side file
(named by FACTOR_STREAM_FILE) instead of the main log: the log's consumers keep
parsing exactly what they parsed before.

Each line is one event:
  {"kind": "try", "seed": 101, "gen": 3, "n": 412, "fit": 0.1234, "expr": "..."}
  {"kind": "gen", "seed": 101, "gen": 3, "n": 1000, "fit": 0.2311, "expr": "..."}
`fit` is null for individuals the search rejects outright (constant signals,
unusable IC).  Events are time-throttled, not counted, so a slow evaluation does
not make the stream stall and a fast one does not flood the disk.
"""
import json
import os
import time

ENV_VAR = "FACTOR_STREAM_FILE"
REJECTED = -1e8          # fitness at or below this means "rejected", not "bad"
MAX_BYTES = 4_000_000    # the file is truncated when it grows past this


class CandidateStream:
    def __init__(self, path=None, per_second=6.0, seed=None, clock=time.monotonic, max_bytes=MAX_BYTES):
        self.path = path if path is not None else (os.environ.get(ENV_VAR) or None)
        self.interval = 1.0 / max(per_second, 0.1)
        self.seed = seed
        self.clock = clock
        self.max_bytes = max_bytes
        self._next_at = 0.0

    @property
    def enabled(self):
        return bool(self.path)

    def try_candidate(self, gen, n, fit, expr):
        """Offer one evaluated individual; written only if the throttle allows."""
        if not self.path:
            return False
        now = self.clock()
        if now < self._next_at:
            return False
        self._next_at = now + self.interval
        return self._write("try", gen, n, fit, expr)

    def generation(self, gen, n, fit, expr):
        """Always write the generation summary; these are rare and worth keeping."""
        if not self.path:
            return False
        return self._write("gen", gen, n, fit, expr)

    def _write(self, kind, gen, n, fit, expr):
        event = {
            "kind": kind,
            "seed": self.seed,
            "gen": gen,
            "n": n,
            "fit": None if fit is None or fit <= REJECTED else round(float(fit), 4),
            "expr": str(expr),
        }
        line = json.dumps(event, ensure_ascii=False) + "\n"
        try:
            mode = "a"
            if os.path.exists(self.path) and os.path.getsize(self.path) > self.max_bytes:
                mode = "w"  # restart the file; readers notice the size drop and resync
            with open(self.path, mode, encoding="utf-8") as handle:
                handle.write(line)
            return True
        except OSError:
            return False  # the stream is cosmetic; it must never break a mining run
