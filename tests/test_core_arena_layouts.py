"""malloc_state layouts across glibc versions, the layout check against the data and the arena ring."""

from __future__ import annotations

from dataclasses import replace

import pytest

from heap_lens.core.arena import (
    FASTCHUNKS_BIT,
    RING_CYCLE,
    RING_LIMIT,
    RING_NULL,
    RING_OK,
    RING_UNREADABLE,
    arena_ring,
    check_layout,
    encode_malloc_state,
    initial_arena,
    layout_for,
    read_arena,
)
from heap_lens.core.memory import ByteReader, Memory
from heap_lens.core.params import HeapParams

ADDR = 0x7FFFF7E19C80


def test_glibc_2_43_layout_has_no_fastbins():
    layout = layout_for(HeapParams(glibc_version=(2, 43)))
    assert layout.nfastbins == 0 and layout.have_fastchunks is None
    assert layout.top == 0x08 and layout.bins == 0x18 and layout.size == 0x840
    i386 = layout_for(HeapParams(ptrsize=4, glibc_version=(2, 43), malloc_alignment=16))
    assert i386.top == 0x08 and i386.bins == 0x10
    arena = initial_arena(ADDR, 8, glibc_version=(2, 43))
    assert arena.fastbins == [] and arena.have_fastchunks is None and arena.flags == 0
    assert arena.fastchunks_flagged is None and arena.unsorted_header == ADDR + 0x08
    assert read_arena(ByteReader(Memory.from_bytes(encode_malloc_state(arena), ADDR)),
                      HeapParams(glibc_version=(2, 43)), ADDR) == arena


def test_fastchunks_flag_and_self_linked_bins():
    modern = initial_arena(ADDR, 8)
    assert modern.self_linked_count() == 127 and modern.fastchunks_flagged is False
    assert replace(modern, have_fastchunks=1).fastchunks_flagged is True
    old = initial_arena(ADDR, 8, glibc_version=(2, 23))
    assert old.flags & FASTCHUNKS_BIT and old.fastchunks_flagged is False
    assert replace(old, flags=0).fastchunks_flagged is True
    assert replace(modern, layout=None).fastchunks_flagged is None
    assert modern.with_bin(5, 0x1234, 0x1234).self_linked_count() == 126


def memory_for(arena, pad=0x100):
    """The arena followed by other data, as in libc's .data (every candidate layout is readable)."""
    return ByteReader(Memory.from_bytes(encode_malloc_state(arena) + bytes(pad), arena.addr))


@pytest.mark.parametrize("actual", [(2, 22), (2, 23), (2, 26), (2, 27), (2, 35), (2, 43)])
def test_check_layout_finds_the_version_group(actual):
    arena = replace(initial_arena(ADDR, 8, glibc_version=actual, system_mem=0x21000), max_system_mem=0x21000)
    configured = HeapParams(glibc_version=(2, 35))
    result = check_layout(memory_for(arena), configured, ADDR)
    groups = {(2, 22): ((2, 0), (2, 22)), (2, 23): ((2, 23), (2, 26)), (2, 26): ((2, 23), (2, 26)),
              (2, 27): ((2, 27), (2, 42)), (2, 35): ((2, 27), (2, 42)), (2, 43): ((2, 43), (2, 999))}
    lo, hi = groups[actual]
    assert lo <= result.params.glibc_version <= hi
    assert result.score == 127 and result.changed == (not lo <= (2, 35) <= hi)
    if result.changed:
        assert "does not fit the arena" in result.note and result.configured_score < 127
    else:
        assert result.note == "" and result.configured_score == 127
    assert len(result.candidates) == 4


def test_check_layout_corrects_32_bit_alignment():
    arena = replace(initial_arena(ADDR & 0xFFFFFFFF, 4, glibc_version=(2, 35), malloc_alignment=16,
                                  system_mem=0x21000), max_system_mem=0x21000)
    configured = HeapParams(ptrsize=4, glibc_version=(2, 35))  # MALLOC_ALIGNMENT 8: one fastbin too few
    result = check_layout(memory_for(arena), configured, arena.addr)
    assert result.changed and result.params.malloc_alignment == 16 and len(result.candidates) == 8
    assert "MALLOC_ALIGNMENT 16" in result.note


def test_check_layout_without_evidence_or_memory():
    zero = ByteReader(Memory.from_bytes(bytes(0x900), ADDR))
    result = check_layout(zero, HeapParams(), ADDR)  # an uninitialised arena: nothing to go on
    assert not result.changed and result.params == HeapParams()
    empty = check_layout(ByteReader(Memory.from_bytes(b"", 0)), HeapParams(), ADDR)
    assert not empty.changed and empty.candidates == () and empty.score == 0
    # an arena readable only in the small 2.43 layout: the configured one cannot even be read
    arena = initial_arena(ADDR, 8, glibc_version=(2, 43), system_mem=0x21000)
    short = check_layout(memory_for(arena, pad=0), HeapParams(), ADDR)
    assert short.changed and short.configured_score == 0 and short.params.glibc_version == (2, 43)


def test_check_layout_keeps_a_configured_layout_that_fits():
    arena = initial_arena(ADDR, 8, glibc_version=(2, 31), system_mem=0x21000)
    result = check_layout(memory_for(arena), HeapParams(glibc_version=(2, 31)), ADDR)
    assert not result.changed and result.params.glibc_version == (2, 31)


def ring_memory(nodes, nexts, size=None):
    params = HeapParams()
    layout = layout_for(params)
    regions = []
    for addr, nxt in zip(nodes, nexts):
        blob = bytearray(size or layout.size)
        blob[layout.next:layout.next + 8] = nxt.to_bytes(8, "little")
        regions.append((addr, bytes(blob)))
    return ByteReader(Memory(regions)), params


def test_arena_ring_statuses():
    a, b, c = 0x10000, 0x20000, 0x30000
    reader, params = ring_memory([a, b, c], [b, c, a])
    assert arena_ring(reader, params, a) == ((a, b, c), RING_OK, "3 arena(s) in the ring")
    reader, params = ring_memory([a], [a])
    assert arena_ring(reader, params, a)[1] == RING_OK
    reader, params = ring_memory([a, b], [b, 0])
    assert arena_ring(reader, params, a)[1] == RING_NULL
    reader, params = ring_memory([a, b], [b, 0x40000])
    assert arena_ring(reader, params, a)[1:] == (RING_UNREADABLE, "the arena at 0x40000 is not readable")
    reader, params = ring_memory([a, b, c], [b, c, b])
    arenas, status, detail = arena_ring(reader, params, a)
    assert status == RING_CYCLE and arenas == (a, b, c) and "without returning" in detail
    reader, params = ring_memory([a, b, c], [b, c, a])
    assert arena_ring(reader, params, a, max_arenas=2)[1] == RING_LIMIT


def test_coinciding_32_bit_layouts_follow_what_is_known():
    """2.23-2.26 with MALLOC_ALIGNMENT 16 and 2.27+ with 8 put every field after the fastbins at the same offsets."""
    arm = replace(initial_arena(0x10000, 4, glibc_version=(2, 35), malloc_alignment=8, system_mem=0x21000),
                  max_system_mem=0x21000)
    reader = memory_for(arm)
    wrong_alignment = HeapParams(ptrsize=4, glibc_version=(2, 35), malloc_alignment=16)
    known = check_layout(reader, wrong_alignment, arm.addr, prefer_version=True)
    assert known.changed and known.params.glibc_version == (2, 35) and known.params.malloc_alignment == 8
    guessed = check_layout(reader, wrong_alignment, arm.addr)
    assert guessed.changed and guessed.params.malloc_alignment == 16 and guessed.params.glibc_version == (2, 26)
