"""malloc_state layouts.

Known answers (glibc malloc/malloc.c, x86-64): with have_fastchunks (2.27+)
``top`` sits at main_arena+0x60 and the unsorted bin header (``bin_at(1)``,
the value leaked through a free unsorted chunk's fd) is main_arena+96;
before 2.27 both are at main_arena+88.  sizeof(struct malloc_state) is 0x898
(2.27+) and 0x890 (2.23-2.26).  On 32-bit glibc 2.23 the unsorted header is
main_arena+48.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from heap_lens.core.arena import (
    FASTCHUNKS_BIT,
    NONCONTIGUOUS_BIT,
    Arena,
    arena_layout,
    encode_malloc_state,
    initial_arena,
    parse_malloc_state,
)
from heap_lens.core.errors import ParseError
from heap_lens.core.memory import Memory

from synthetic_heap import MAIN_ARENA_64, standard_heap


def test_x86_64_glibc_2_35_layout_known_answers():
    layout = arena_layout(8, glibc_version=(2, 35))
    assert (layout.mutex, layout.flags, layout.have_fastchunks, layout.fastbins) == (0, 4, 8, 0x10)
    assert layout.nfastbins == 10
    assert layout.top == 0x60 and layout.last_remainder == 0x68 and layout.bins == 0x70
    assert layout.binmap == 0x860 and layout.next == 0x870 and layout.next_free == 0x878
    assert layout.attached_threads == 0x880 and layout.system_mem == 0x888 and layout.max_system_mem == 0x890
    assert layout.size == 0x898
    arena = initial_arena(MAIN_ARENA_64, 8, glibc_version=(2, 35))
    assert arena.unsorted_header - MAIN_ARENA_64 == 96


def test_x86_64_glibc_2_23_layout_known_answers():
    layout = arena_layout(8, glibc_version=(2, 23))
    assert layout.have_fastchunks is None and layout.fastbins == 8
    assert layout.top == 88 and layout.bins == 0x68 and layout.size == 0x890
    arena = initial_arena(0x1000, 8, glibc_version=(2, 23))
    assert arena.unsorted_header - 0x1000 == 88
    assert arena.flags & FASTCHUNKS_BIT and arena.have_fastchunks is None


def test_32bit_layouts():
    old = arena_layout(4, glibc_version=(2, 23))
    assert old.top == 0x30 and old.bins == 0x38 and old.size == 0x454
    assert initial_arena(0x1000, 4, glibc_version=(2, 23)).unsorted_header - 0x1000 == 48
    new = arena_layout(4, glibc_version=(2, 35))
    assert new.fastbins == 12 and new.top == 0x34 and new.bins == 0x3C and new.size == 0x458
    i386 = arena_layout(4, glibc_version=(2, 35), malloc_alignment=16)
    assert i386.nfastbins == 11 and i386.top == 0x38 and i386.bins == 0x40 and i386.size == 0x45C


def test_pre_2_23_layout_has_no_attached_threads():
    layout = arena_layout(8, glibc_version=(2, 19))
    assert layout.attached_threads is None and layout.system_mem == layout.next_free + 8
    assert layout.size == 0x888


def test_initial_arena_state():
    arena = initial_arena(MAIN_ARENA_64, 8, system_mem=0x21000)
    assert len(arena.fastbins) == 10 and len(arena.bins) == 254 and len(arena.binmap) == 4
    assert arena.top == arena.unsorted_header and arena.next == MAIN_ARENA_64
    assert arena.attached_threads == 1 and arena.have_fastchunks == 0 and arena.contiguous
    assert all(arena.bin_is_empty(index) for index in range(1, 128))
    assert arena.is_initialized
    assert arena.bin_header(2) - arena.bin_header(1) == 16
    assert not initial_arena(0x1000, 8, main=False).contiguous
    assert initial_arena(0x1000, 8, main=False).flags == NONCONTIGUOUS_BIT


def test_parse_encode_round_trip_with_offset_and_base():
    arena = initial_arena(MAIN_ARENA_64, 8, system_mem=0x21000)
    arena = arena.with_fastbin(3, 0x5555555592A0).with_bin(1, 0x555555559300, 0x555555559300)
    arena = replace(arena, mutex=1, flags=0, top=0x555555559410, last_remainder=0x555555559300,
                    binmap=[0x2, 0, 0x1, 0x80000000], have_fastchunks=1)
    blob = encode_malloc_state(arena)
    assert len(blob) == 0x898
    data = b"\xCC" * 0x80 + blob + b"\xDD" * 3
    parsed = parse_malloc_state(data, 0x80, 8, base=MAIN_ARENA_64 - 0x80)
    assert parsed == arena
    assert parsed.fastbins[3] == 0x5555555592A0 and parsed.bin_fd(1) == 0x555555559300
    assert parsed.binmap_bit(1) and parsed.binmap_bit(64) and parsed.binmap_bit(127) and not parsed.binmap_bit(2)
    assert parsed.top == int.from_bytes(blob[0x60:0x68], "little")
    assert encode_malloc_state(parsed) == blob


@pytest.mark.parametrize("ptrsize", [4, 8])
@pytest.mark.parametrize("endian", ["little", "big"])
@pytest.mark.parametrize("version", [(2, 19), (2, 23), (2, 26), (2, 27), (2, 35)])
def test_round_trip_every_layout(ptrsize, endian, version):
    arena = initial_arena(0x10000, ptrsize, glibc_version=version, system_mem=0x21000)
    blob = encode_malloc_state(arena, endian=endian)
    parsed = parse_malloc_state(blob, 0, ptrsize, base=0x10000, endian=endian, glibc_version=version)
    assert parsed == arena
    assert encode_malloc_state(parsed, endian=endian) == blob


def test_parse_from_memory_in_scenario():
    scenario = standard_heap()
    arena = parse_malloc_state(scenario.memory(), scenario.arena.addr, 8)
    assert arena.top == scenario["top"]
    assert arena.bin_fd(1) == scenario["unsorted"] and arena.bin_bk(1) == scenario["unsorted"]
    assert arena.fastbins[0] == scenario["fast"]
    assert not arena.bin_is_empty(1) and arena.bin_is_empty(3)


def test_parse_errors():
    blob = encode_malloc_state(initial_arena(0, 8))
    with pytest.raises(ParseError, match="truncated malloc_state"):
        parse_malloc_state(blob[:-1], 0, 8)
    with pytest.raises(ParseError):
        parse_malloc_state(blob, 1, 8)
    with pytest.raises(ParseError):
        parse_malloc_state(blob, -1, 8)
    with pytest.raises(ParseError):
        parse_malloc_state(blob, 0, 2)
    with pytest.raises(ParseError):
        parse_malloc_state(blob, 0, 8, glibc_version="3.1")
    with pytest.raises(ParseError):
        parse_malloc_state(blob, 0, 8, malloc_alignment=24)
    with pytest.raises(ParseError, match="out of range"):
        parse_malloc_state(Memory.from_bytes(blob), (1 << 64), 8)
    with pytest.raises(ParseError, match="outside the 64-bit address space"):
        parse_malloc_state(b"", 2, 8, base=(1 << 64) - 1)
    with pytest.raises(ParseError):
        parse_malloc_state(None, 0, 8)


def test_arena_helpers_validate_indexes():
    arena = initial_arena(0x1000, 8)
    for bad in (0, 128, -1, True):
        with pytest.raises(ParseError):
            arena.bin_header(bad)
    with pytest.raises(ParseError):
        arena.with_fastbin(10, 0)
    with pytest.raises(ParseError):
        arena.binmap_bit(128)
    bare = Arena(mutex=0, flags=0, fastbins=[0] * 10, top=0, last_remainder=0, bins=[0] * 254, binmap=[0] * 4,
                 next=0, system_mem=0)
    assert not bare.is_initialized
    with pytest.raises(ParseError, match="no layout"):
        bare.bin_header(1)
    with pytest.raises(ParseError, match="no layout"):
        encode_malloc_state(bare)
    assert hash(arena) == hash(initial_arena(0x1000, 8))


def test_encode_validates_fields():
    arena = initial_arena(0x1000, 4)
    with pytest.raises(ParseError):
        encode_malloc_state(replace(arena, top=1 << 32))
    with pytest.raises(ParseError):
        encode_malloc_state(replace(arena, fastbins=[0] * 9))
    with pytest.raises(ParseError):
        encode_malloc_state(replace(arena, bins="nope"))  # type: ignore[arg-type]
    with pytest.raises(ParseError):
        encode_malloc_state(replace(arena, binmap=[1 << 32, 0, 0, 0]))
    with pytest.raises(ParseError):
        encode_malloc_state(replace(arena, mutex=-1))
    with pytest.raises(ParseError):
        encode_malloc_state(arena, endian="mixed")
    with pytest.raises(ParseError):
        encode_malloc_state("arena")  # type: ignore[arg-type]
    with pytest.raises(ParseError):
        initial_arena((1 << 32) - 4, 4)
    with pytest.raises(ParseError):
        initial_arena(0x1000, 8, system_mem=-1)
