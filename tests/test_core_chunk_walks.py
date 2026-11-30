"""Walker features: lone fenceposts, holes in memory, merging walks, progress and cancellation."""

from __future__ import annotations

import pytest

from heap_lens.core.chunk import (
    WALK_FENCEPOST,
    WALK_INVALID_SIZE,
    WALK_TOP,
    WALK_TRUNCATED,
    HeapWalk,
    is_lone_fencepost,
    merge_walks,
    parse_chunk,
    walk_chunks,
    walk_heap,
)
from heap_lens.core.errors import AnalysisCancelled, ParseError
from heap_lens.core.memory import ByteReader, Memory, PagedMemory
from heap_lens.core.params import HeapParams


def header(prev_size, size_field, ptrsize=8):
    return prev_size.to_bytes(ptrsize, "little") + size_field.to_bytes(ptrsize, "little")


def test_lone_fencepost_at_the_end_of_a_thread_heap():
    # old top too small to free: written as an in-use 0x20 chunk followed directly by the size-0 fencepost
    heap = header(0, 0x21) + bytes(16) + header(0, 0x21) + bytes(16) + header(0, 0x1)
    walk = walk_chunks(heap, 0, 8)
    assert walk.status == WALK_FENCEPOST and walk.fenceposts == frozenset({0x40})
    assert [chunk.size for chunk in walk.chunks] == [0x20, 0x20, 0x0]
    # the same header far from the end of the range is just an invalid size
    assert walk_chunks(heap + bytes(0x100), 0, 8).status == WALK_INVALID_SIZE
    i386 = header(0, 0x11, 4) + bytes(8) + header(0, 0x1, 4) + bytes(8)
    walk = walk_chunks(i386, 0, 4, malloc_alignment=16)
    assert walk.status == WALK_FENCEPOST and walk.fenceposts == frozenset({0x10})


def test_is_lone_fencepost_rules():
    params = HeapParams()
    chunk = parse_chunk(header(0, 0x1), 0, 8, base=0x1000)
    assert is_lone_fencepost(params, chunk, 0x1010) and is_lone_fencepost(params, chunk, 0x101F)
    assert not is_lone_fencepost(params, chunk, 0x1020) and not is_lone_fencepost(params, chunk, 0x100F)
    assert not is_lone_fencepost(params, parse_chunk(header(0, 0x0), 0, 8, base=0x1000), 0x1010)
    assert not is_lone_fencepost(params, parse_chunk(header(0, 0x21), 0, 8, base=0x1000), 0x1010)


def test_walk_records_fencepost_pairs_and_segments():
    data = header(0, 0x21) + bytes(16) + header(0, 0x11) + header(0, 0x1) + b"\xEE" * 64
    walk = walk_chunks(data, 0, 8, base=0x5000)
    assert walk.status == WALK_FENCEPOST and walk.fenceposts == frozenset({0x5020, 0x5030})
    assert walk.segments == ((0x5000, 0x5000 + len(data)),) and walk.gaps == ()


def test_walk_stops_at_a_hole_in_paged_memory():
    blob = (header(0, 0x1001) + bytes(0x1000 - 16)) * 3
    pages = {0x10000: blob[:0x1000], 0x12000: blob[0x2000:]}

    def fetch(addr, size):
        return pages.get(addr, b"")

    memory = PagedMemory([(0x10000, 0x13000)], fetch, page_size=0x1000)
    walk = walk_heap(ByteReader(memory), HeapParams(), 0x10000)
    assert walk.status == WALK_TRUNCATED and walk.stop_addr == 0x11000 and "hole" in walk.detail
    assert len(walk.chunks) == 1


def test_walk_with_unreadable_top_and_fencepost_follower():
    memory = Memory([(0x1000, header(0, 0x21) + bytes(16))])
    walk = walk_heap(ByteReader(memory), HeapParams(), 0x1000, top=0x1020)
    assert walk.status == WALK_TRUNCATED and "top chunk header" in walk.detail
    # a CHUNK_HDR_SZ chunk whose follower is unreadable is an invalid size, not a fencepost
    pages = {0x2000: header(0, 0x21) + bytes(16) + header(0, 0x11)}

    def fetch(addr, size):
        return pages.get(addr, b"")[:size]

    memory = PagedMemory([(0x2000, 0x2040)], fetch, page_size=0x1000)
    walk = walk_heap(ByteReader(memory), HeapParams(), 0x2000)
    assert walk.status in (WALK_INVALID_SIZE, WALK_TRUNCATED)


def test_merge_walks():
    first = walk_chunks(header(0, 0x21) + bytes(16), 0, 8, base=0x1000)
    second = walk_chunks(header(0, 0x31) + bytes(32), 0, 8, base=0x3000, top=0x3000)
    merged = merge_walks([first, second], [(0x1020, 0x3000, "gap")])
    assert merged.status == WALK_TOP and merged.stop_addr == second.stop_addr and merged.detail == second.detail
    assert [chunk.addr for chunk in merged.chunks] == [0x1000, 0x3000]
    assert merged.segments == first.segments + second.segments and merged.gaps == ((0x1020, 0x3000, "gap"),)
    with pytest.raises(ParseError):
        merge_walks([])
    assert isinstance(merge_walks([first]), HeapWalk)


def test_walk_progress_and_cancellation():
    data = (header(0, 0x21) + bytes(16)) * 100  # 100 chunks of size 0x20
    seen = []

    def progress(text):
        seen.append(text)
        return True

    from heap_lens.core.progress import Ticker

    walk = walk_heap(ByteReader(Memory.from_bytes(data, 0)), HeapParams(), 0, progress=Ticker(progress, interval=10))
    assert len(walk.chunks) == 100 and len(seen) == 10 and seen[0] == "9 chunks walked"

    def stop(text):
        return False

    with pytest.raises(AnalysisCancelled):
        walk_heap(ByteReader(Memory.from_bytes(data, 0)), HeapParams(), 0, progress=Ticker(stop, interval=10))
