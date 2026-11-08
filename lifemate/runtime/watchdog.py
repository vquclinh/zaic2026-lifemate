"""Time budgets. A sample that runs out of time keeps the calls it already made; the line is still written."""
from __future__ import annotations

import time


class Deadline:
    def __init__(self, seconds: float | None):
        self.end = None if seconds is None else time.monotonic() + seconds

    def expired(self) -> bool:
        return self.end is not None and time.monotonic() >= self.end

    def remaining(self) -> float | None:
        return None if self.end is None else max(0.0, self.end - time.monotonic())
