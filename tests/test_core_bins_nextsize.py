"""Large-bin skip lists, size-field flags and the glibc 2.42+ tcache (num_slots, 76 bins)."""

from __future__ import annotations

import pytest

from heap_lens.core.bins import (
    NEXTSIZE_BK,
    NEXTSIZE_FD,
    TcacheState,
    bin_chain,
    encode_tcache,
    parse_tcache,
    read_tcache,
    trace_tcache,
)
from heap_lens.core.errors import ParseError
from heap_lens.core.memory import ByteReader, Memory
from heap_lens.core.params import HeapParams

from synthetic_heap import HeapBuilder, HeapImage

X64 = HeapParams()
BASE = 0x555555559000
ARENA = 0x7FFFF7E19C80


def large_bin(sizes, *, index=None):
    """A heap with free chunks of ``sizes`` in one large bin, linked like glibc (sorted, skip list)."""
    builder = HeapBuilder(X64, BASE, 0x21000, ARENA)
    chunks = []
    for size in sizes:
        chunks.append(builder.alloc(size))
        builder.alloc(0x20, prev_free=True)
    builder.top()
    index = index if index is not None else X64.largebin_index(sizes[0])
    builder.link_bin(index, chunks)
    return builder, chunks, index


def walk(builder, index):
    memory = builder.memory()
    return bin_chain(ByteReader(memory), X64, builder.arena.bin_header(index), index=index), memory


def test_valid_skip_lists():
    builder, chunks, index = large_bin([0x430, 0x430, 0x420, 0x410, 0x410, 0x410])
    result, _ = walk(builder, index)
    assert result.nextsize_errors == () and result.ok
    assert result.nextsize_ring == (chunks[0], chunks[2], chunks[3])  # one leader per size group
    assert result.nextsize[1] == (0, 0) and result.nextsize[0] == (chunks[2], chunks[3])
    assert result.flag_bits == (1,) * 6
    single, chunks1, index1 = large_bin([0x400])
    result, _ = walk(single, index1)
    assert result.nextsize == ((chunks1[0], chunks1[0]),) and result.nextsize_errors == ()


def test_corrupted_skip_lists():
    builder, chunks, index = large_bin([0x430, 0x420, 0x410])
    p = X64.ptrsize
    builder.heap.put(chunks[0] + 5 * p, 0x4141414141414140)  # largebin attack: leader's bk_nextsize
    builder.heap.put(chunks[1] + 4 * p, chunks[1])  # fd_nextsize points to itself
    result, _ = walk(builder, index)
    kinds = {(kind, node) for kind, node, _ in result.nextsize_errors}
    assert (NEXTSIZE_BK, chunks[0]) in kinds and (NEXTSIZE_FD, chunks[1]) in kinds
    detail = next(text for kind, node, text in result.nextsize_errors if node == chunks[0])
    assert "0x4141414141414140 is not readable" in detail and "not a size-group leader" in detail
    detail = next(text for kind, node, text in result.nextsize_errors if node == chunks[1] and kind == NEXTSIZE_FD)
    assert "corrupted double-linked list (not small)" in detail or "points back" in detail
    assert not result.ok


def test_null_links_and_stray_links():
    builder, chunks, index = large_bin([0x430, 0x430, 0x420])
    p = X64.ptrsize
    builder.heap.put(chunks[2] + 4 * p, 0)  # a leader with NULL fd_nextsize
    builder.heap.put(chunks[1] + 5 * p, chunks[0])  # a later chunk of a group with a non-NULL link
    result, _ = walk(builder, index)
    texts = [text for _, _, text in result.nextsize_errors]
    assert any("is NULL" in text and f"{chunks[2]:#x}" in text for text in texts)
    assert any("not the first of its size" in text for text in texts)


def test_reciprocal_link_mismatch_names_the_glibc_abort():
    builder, chunks, index = large_bin([0x430, 0x420, 0x410])
    p = X64.ptrsize
    builder.heap.put(chunks[0] + 4 * p, chunks[2])  # skips the 0x420 group; chunks[2].bk_nextsize != chunks[0]
    result, _ = walk(builder, index)
    detail = next(text for kind, node, text in result.nextsize_errors if node == chunks[0] and kind == NEXTSIZE_FD)
    assert "corrupted double-linked list (not small)" in detail


def test_back_link_points_back_but_wrong_order():
    builder, chunks, index = large_bin([0x430, 0x420, 0x410])
    p = X64.ptrsize
    # swap the ring order consistently: 0x430 -> 0x410 -> 0x420 -> 0x430
    builder.heap.put(chunks[0] + 4 * p, chunks[2])
    builder.heap.put(chunks[2] + 5 * p, chunks[0])
    builder.heap.put(chunks[2] + 4 * p, chunks[1])
    builder.heap.put(chunks[1] + 5 * p, chunks[2])
    builder.heap.put(chunks[1] + 4 * p, chunks[0])
    builder.heap.put(chunks[0] + 5 * p, chunks[1])
    result, _ = walk(builder, index)
    assert any("points back, but it is not" in text for _, _, text in result.nextsize_errors)


def test_unknown_sizes_skip_the_skip_list_check():
    builder, chunks, index = large_bin([0x430, 0x420])
    memory = builder.memory()
    reader = ByteReader(memory)
    from heap_lens.core.bins import _nextsize_check

    assert _nextsize_check(reader, "largebin[64]", chunks, [None, 0x420], [None, None], 10) == ((), ())
    assert _nextsize_check(reader, "largebin[64]", [], [], [], 10) == ((), ())


def test_skip_list_check_is_not_quadratic():
    """Every chunk its own size group (alternating sizes): the check stays linear in the bin length.

    An algorithmic bound, not a benchmark: a linear search per leader takes minutes here.
    """
    import os
    import time

    from heap_lens.core.bins import _nextsize_check

    count = 200_000
    entries = [0x10000000 + index * 0x20 for index in range(count)]
    sizes = [0x400 if index % 2 == 0 else 0x410 for index in range(count)]
    links = [(entries[(index + 1) % count], entries[(index - 1) % count]) for index in range(count)]
    reader = ByteReader(Memory.from_bytes(bytes(16), 0x1000))  # the links are right, so nothing is read
    started = time.perf_counter()
    ring, errors = _nextsize_check(reader, "largebin[64]", entries, sizes, links, 5_000_000)
    if os.environ.get("HEAP_LENS_PERF"):  # opt-in: shared CI runners under coverage are several times slower
        assert time.perf_counter() - started < 30
    assert errors == () and ring == (entries[0],)


# --- glibc 2.42+ tcache ----------------------------------------------------------------


def tcache_image(params, counts, entries):
    state = TcacheState(addr=BASE + 16, counts=counts, entries=entries, counts_size=2, ptrsize=8,
                        slots=params.tcache_uses_slots, tcache_count=params.tcache_fill_count)
    image = HeapImage(BASE, 0x2000)
    blob = encode_tcache(state)
    image.buf[16:16 + len(blob)] = blob
    return image, state


def test_num_slots_semantics():
    params = HeapParams(glibc_version=(2, 42))
    counts = [7] * 76
    entries = [0] * 76
    counts[0] = 5  # two entries cached
    first, second = BASE + 0x400, BASE + 0x430
    entries[0] = first + 16
    image, _ = tcache_image(params, counts, entries)
    image.put(first + 16, second + 16)
    image.put(second + 16, 0)
    state = read_tcache(ByteReader(Memory.from_bytes(image.to_bytes(), BASE)), params, BASE + 16)
    assert state.nbins == 76 and state.slots and state.count_kind == "num_slots"
    assert state.expected_length(0) == 2 and state.expected_length(1) == 0
    overflow = TcacheState(addr=0, counts=[9], entries=[0], slots=True, tcache_count=7)
    assert overflow.expected_length(0) is None
    traced = trace_tcache(image.to_bytes(), BASE + 16, 8, base=BASE, glibc_version=(2, 42), safe_linking=False)
    assert traced.bins[0].entries == (first + 16, second + 16) and traced.bins[0].expected_count == 2
    assert traced.bins[0].count_field == 5 and traced.bins[0].count_kind == "num_slots"
    assert len(traced.bins) == 76
    explicit = parse_tcache(image.to_bytes(), BASE + 16, 8, base=BASE, glibc_version=(2, 42), tcache_bins=64)
    assert explicit.nbins == 64


def test_read_tcache_options():
    params = HeapParams()
    image, _ = tcache_image(params, [0] * 64, [0] * 64)
    reader = ByteReader(Memory.from_bytes(image.to_bytes(), BASE))
    state = read_tcache(reader, params, BASE + 16, slots=True, tcache_count=3)
    assert state.slots and state.tcache_count == 3
    with pytest.raises(ParseError):
        read_tcache(reader, params, BASE + 16, tcache_count=70000)
