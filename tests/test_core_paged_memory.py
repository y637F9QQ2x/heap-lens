from __future__ import annotations

import pytest

from heap_lens.core.errors import ParseError
from heap_lens.core.memory import MAX_READ, MAX_REGIONS, ByteReader, PagedMemory, as_memory


def _fetcher(blobs, calls, *, fail=()):
    def fetch(addr, size):
        calls.append((addr, size))
        if any(lo <= addr < hi for lo, hi in fail):
            raise OSError("unreadable page")
        for start, data in blobs:
            if start <= addr < start + len(data):
                return data[addr - start:addr - start + size]
        return b""
    return fetch


def test_paged_memory_reads_lazily_and_caches():
    blob = bytes(range(256)) * 64  # 0x4000 bytes
    calls = []
    memory = PagedMemory([(0x10000, 0x14000)], _fetcher([(0x10000, blob)], calls), page_size=0x1000)
    assert calls == [] and memory.regions == ((0x10000, 0x14000),) and memory.total_size == 0x4000
    assert memory.read(0x10FFE, 4) == blob[0xFFE:0x1002]
    assert calls == [(0x10000, 0x1000), (0x11000, 0x1000)] and memory.bytes_read == 0x2000
    assert memory.read(0x10000, 2) == blob[:2] and len(calls) == 2  # cached
    assert memory.read(0x10000, 0) == b""
    reader = ByteReader(memory, 8)
    assert reader.u64(0x13FF8) == int.from_bytes(blob[0x3FF8:0x4000], "little")
    assert memory.region_bounds(0x12345) == (0x10000, 0x14000) and memory.region_bounds(0x14000) is None
    assert "PagedMemory([0x10000-0x14000]" in repr(memory)


def test_paged_memory_holes_short_reads_and_budget():
    calls = []
    data = b"A" * 0x1800
    memory = PagedMemory([(0x1000, 0x5000)], _fetcher([(0x1000, data)], calls, fail=[(0x4000, 0x5000)]),
                         page_size=0x1000, max_bytes=0x10000)
    assert memory.contains(0x1000, 0x1800) and not memory.contains(0x1000, 0x1801)
    assert not memory.contains(0x2800, 1) and memory.short_reads == (0x2800,)
    assert memory.region_bounds(0x3000) is None  # nothing readable on that page
    assert not memory.contains(0x4000, 8)  # the fetch raised: a hole, not an exception
    assert memory.short_reads == (0x2800, 0x3000, 0x4000)
    with pytest.raises(ParseError, match="outside readable memory"):
        memory.read(0x2000, 0x1000)
    budget = PagedMemory([(0, 0x3000)], _fetcher([(0, b"B" * 0x3000)], []), page_size=0x1000, max_bytes=0x1000)
    assert budget.contains(0, 0x1000) and not budget.contains(0x2000, 1) and not budget.contains(0x1000, 1)
    assert budget.budget_stop == 0x1000 and budget.budget == 0x1000


def test_paged_memory_spans_share_pages_and_merge():
    calls = []
    blobs = [(0x1000, b"a" * 0x10), (0x1100, b"b" * 0x10)]
    memory = PagedMemory([(0x1000, 0x1010), (0x1100, 0x1110), (0x1108, 0x1110), (0x2000, 0x2000)],
                         _fetcher(blobs, calls), page_size=0x1000)
    assert memory.regions == ((0x1000, 0x1010), (0x1100, 0x1110))  # empty span dropped, overlap merged
    assert memory.read(0x1000, 4) == b"aaaa" and memory.read(0x1104, 4) == b"bbbb"
    assert not memory.contains(0x100C, 8)  # crosses the gap between the spans
    assert not memory.contains(0x1000, -1) and not memory.contains("x") and memory.region_bounds(-5) is None
    assert not memory.contains(0x1000, MAX_READ + 1)


def test_paged_memory_keeps_the_spans_it_was_given():
    """Adjacent spans are joined for reading, but segment_bounds() names the span that holds an address."""
    blob = b"S" * 0x8000
    memory = PagedMemory([(0x3000, 0x9000), (0x1000, 0x3000)], _fetcher([(0x1000, blob)], []), page_size=0x1000)
    assert memory.regions == ((0x1000, 0x9000),) and memory.region_bounds(0x4000) == (0x1000, 0x9000)
    assert memory.segment_bounds(0x4000) == (0x3000, 0x9000) and memory.segment_bounds(0x2FFF) == (0x1000, 0x3000)
    assert memory.contains(0x2FF8, 0x10)  # reads still cross the joint
    nested = PagedMemory([(0x1000, 0x5000), (0x2000, 0x2100)], _fetcher([(0x1000, blob)], []), page_size=0x1000)
    assert nested.segment_bounds(0x2080) == (0x2000, 0x2100) and nested.segment_bounds(0x3000) == (0x1000, 0x5000)
    holes = PagedMemory([(0x1000, 0x3000)], _fetcher([(0x1000, b"h" * 0x1000)], []), page_size=0x1000)
    assert holes.segment_bounds(0x2000) is None  # inside the span, but not readable
    for addr in (0x9000, 0x500, -1, "x", None):
        assert memory.segment_bounds(addr) is None


def test_paged_memory_argument_validation():
    fetch = _fetcher([], [])
    for kwargs in ({"page_size": 1000}, {"page_size": 8}, {"max_bytes": -1}):
        with pytest.raises(ParseError):
            PagedMemory([], fetch, **kwargs)
    with pytest.raises(ParseError):
        PagedMemory([], "fetch")  # type: ignore[arg-type]
    with pytest.raises(ParseError):
        PagedMemory(5, fetch)  # type: ignore[arg-type]
    with pytest.raises(ParseError):
        PagedMemory([(1, 2, 3)], fetch)  # type: ignore[list-item]
    with pytest.raises(ParseError):
        PagedMemory([(0, 1)] * (MAX_REGIONS + 1), fetch)
    assert as_memory(PagedMemory([], fetch)).regions == ()
