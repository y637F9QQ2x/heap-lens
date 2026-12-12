"""Progress reporting and cancellation (Ticker)."""

from __future__ import annotations

import pytest

from heap_lens.core.errors import AnalysisCancelled, ParseError
from heap_lens.core.progress import TICK_INTERVAL, Ticker, as_ticker


def test_ticks_report_every_interval_under_the_current_stage():
    seen = []
    ticker = Ticker(lambda text: seen.append(text) or True, interval=3)
    ticker.report("walking the chunks")
    for done in range(1, 8):
        ticker.tick(done, "chunks walked")
    assert seen == ["walking the chunks", "walking the chunks: 3 chunks walked", "walking the chunks: 6 chunks walked"]
    bare = []
    Ticker(lambda text: bare.append(text) or True, interval=1).tick(5, "entries walked")
    assert bare == ["5 entries walked"]


def test_a_false_callback_cancels():
    with pytest.raises(AnalysisCancelled, match="cancelled during: walking the free lists"):
        Ticker(lambda text: False).report("walking the free lists")
    ticker = Ticker(lambda text: None, interval=2)
    ticker.tick(1, "entries")
    with pytest.raises(AnalysisCancelled):
        ticker.tick(2, "entries")


def test_no_callback_never_cancels():
    quiet = as_ticker(None)
    for done in range(2 * TICK_INTERVAL + 1):
        quiet.tick(done, "chunks walked")
    quiet.report("checking consistency")
    assert quiet.stage == "checking consistency"
    assert as_ticker(quiet) is quiet


def test_bad_callbacks_and_intervals():
    for callback in ("not callable", 5):
        with pytest.raises(ParseError):
            Ticker(callback)  # type: ignore[arg-type]
        with pytest.raises(ParseError):
            as_ticker(callback)
    for interval in (0, -1, True, 1.5, "2"):
        with pytest.raises(ParseError):
            Ticker(None, interval=interval)  # type: ignore[arg-type]
