"""Progress reporting and cancellation for long walks.

Callers pass ``progress``: a callable that receives a short description of
the current stage and returns a false value to cancel.  :class:`Ticker`
calls it at stage changes and every :data:`TICK_INTERVAL` steps of a walk,
and raises :class:`~.errors.AnalysisCancelled` when it is asked to stop.
"""

from __future__ import annotations

from typing import Callable, Optional

from .errors import AnalysisCancelled, ParseError

__all__ = ("TICK_INTERVAL", "ProgressCallback", "Ticker", "as_ticker")

TICK_INTERVAL = 4096

ProgressCallback = Callable[[str], object]


class Ticker:
    """Throttled wrapper around a progress callback (``None``: no reporting, never cancelled)."""

    __slots__ = ("_callback", "_count", "_interval", "stage")

    def __init__(self, callback: Optional[ProgressCallback] = None, *, interval: int = TICK_INTERVAL) -> None:
        if callback is not None and not callable(callback):
            raise ParseError("progress must be callable or None")
        if isinstance(interval, bool) or not isinstance(interval, int) or interval < 1:
            raise ParseError("progress interval must be a positive integer")
        self._callback = callback
        self._interval = interval
        self._count = 0
        self.stage = ""

    def report(self, text: str) -> None:
        """Report ``text`` now; raises :class:`AnalysisCancelled` if the callback returns a false value."""
        self.stage = text
        if self._callback is not None and not self._callback(text):
            raise AnalysisCancelled(f"cancelled during: {text}")

    def tick(self, done: int, what: str) -> None:
        """Count one step; every ``interval`` steps report ``"<stage>: <done> <what>"``."""
        self._count += 1
        if self._callback is not None and self._count % self._interval == 0:
            self.report(f"{self.stage.split(':')[0]}: {done} {what}" if self.stage else f"{done} {what}")


def as_ticker(progress: object) -> Ticker:
    """Accept ``None``, a callback or an existing :class:`Ticker`."""
    if isinstance(progress, Ticker):
        return progress
    return Ticker(progress)  # type: ignore[arg-type]
