from __future__ import annotations

import pytest

from heap_lens.core.errors import AnalysisCancelled, ParseError
from heap_lens.core.progress import Ticker, as_ticker
from heap_lens.core.version import version_from_banner, version_from_path


@pytest.mark.parametrize("text, expected", [
    (b"GNU C Library (Example GLIBC 2.35-0example3.18) stable release version 2.35.\n", (2, 35)),
    (b"xx GNU C Library (GNU libc) release release version 2.43.9000.\n", (2, 43)),
    (b"GNU C Library (Example GLIBC 2.31-13+example11u5) stable release version 2.31.", (2, 31)),
    (b"GNU C Library stable", None),
    (b"GNU C Library\n release version 2.35", None),  # not on one line
    (b"GNU C Library release version 3.1", None),  # not a 2.x layout
    (b"", None),
])
def test_version_from_banner(text, expected):
    assert version_from_banner(text) == expected
    assert version_from_banner(bytearray(text)) == expected


@pytest.mark.parametrize("text, expected", [
    (b"/lib/x86_64-linux-gnu/libc-2.27.so", (2, 27)),
    (b"libc-2.23.90.so", (2, 23)),
    (b"/usr/lib/libc.so.6", None),
    (b"libc-3.1.so", None),
])
def test_version_from_path(text, expected):
    assert version_from_path(memoryview(text)) == expected


def test_version_input_validation():
    for function in (version_from_banner, version_from_path):
        with pytest.raises(ParseError):
            function("text")  # type: ignore[arg-type]


def test_ticker_reports_and_cancels():
    seen = []

    def callback(text):
        seen.append(text)
        return len(seen) < 3

    ticker = Ticker(callback, interval=2)
    ticker.report("walking the chunks")
    ticker.tick(1, "chunks")
    ticker.tick(2, "chunks")  # every second step is reported
    assert seen == ["walking the chunks", "walking the chunks: 2 chunks"]
    ticker.tick(3, "chunks")
    with pytest.raises(AnalysisCancelled, match="cancelled during"):
        ticker.tick(4, "chunks")
    quiet = Ticker()
    quiet.report("x")
    for step in range(10):
        quiet.tick(step, "steps")
    bare = Ticker(lambda text: seen.append(text) or True, interval=1)
    bare.tick(5, "entries")
    assert seen[-1] == "5 entries"


def test_ticker_arguments():
    with pytest.raises(ParseError):
        Ticker("not callable")  # type: ignore[arg-type]
    for interval in (0, True, "2"):
        with pytest.raises(ParseError):
            Ticker(None, interval=interval)  # type: ignore[arg-type]
    ticker = Ticker()
    assert as_ticker(ticker) is ticker and isinstance(as_ticker(None), Ticker)
    assert isinstance(as_ticker(lambda text: True), Ticker)
