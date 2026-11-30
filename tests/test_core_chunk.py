from __future__ import annotations

import pytest

from heap_lens.core.chunk import (
    WALK_END,
    WALK_FENCEPOST,
    WALK_INVALID_SIZE,
    WALK_LIMIT,
    WALK_MISALIGNED,
    WALK_OVERFLOW,
    WALK_TOP,
    WALK_TRUNCATED,
    WALK_UNMAPPED,
    Chunk,
    encode_chunk_header,
    parse_chunk,
    walk_chunks,
)
from heap_lens.core.errors import ParseError
from heap_lens.core.memory import Memory

from synthetic_heap import HEAP_BASE_64, standard_heap


def header(prev_size, size_field, ptrsize=8, endian="little"):
    return prev_size.to_bytes(ptrsize, endian) + size_field.to_bytes(ptrsize, endian)


def test_parse_tcache_struct_chunk_header_known_answer():
    # glibc 2.30+ x86-64: the first heap chunk is the tcache_perthread_struct with size field 0x291
    data = b"\x00" * 8 + (0x291).to_bytes(8, "little") + b"\xAA" * 0x280
    chunk = parse_chunk(data, 0, 8, base=HEAP_BASE_64)
    assert chunk == Chunk(addr=HEAP_BASE_64, prev_size=0, size=0x290, flags=frozenset({"PREV_INUSE"}),
                          user_data_offset=0x10, user_data_size=0x280, raw_size=0x291, ptrsize=8)
    assert chunk.flags == {"PREV_INUSE"}
    assert chunk.prev_inuse and not chunk.is_mmapped and not chunk.non_main_arena
    assert chunk.mem == HEAP_BASE_64 + 0x10 and chunk.next_addr == HEAP_BASE_64 + 0x290
    assert chunk.usable_size == 0x288 and chunk.flag_bits == 1 and chunk.flag_text() == "PREV_INUSE"


@pytest.mark.parametrize(
    "size_field, size, flags",
    [
        (0x20, 0x20, set()),
        (0x21, 0x20, {"PREV_INUSE"}),
        (0x22, 0x20, {"IS_MMAPPED"}),
        (0x24, 0x20, {"NON_MAIN_ARENA"}),
        (0x25, 0x20, {"PREV_INUSE", "NON_MAIN_ARENA"}),
        (0x1007, 0x1000, {"PREV_INUSE", "IS_MMAPPED", "NON_MAIN_ARENA"}),
        (0x7, 0x0, {"PREV_INUSE", "IS_MMAPPED", "NON_MAIN_ARENA"}),
        ((1 << 64) - 1, (1 << 64) - 8, {"PREV_INUSE", "IS_MMAPPED", "NON_MAIN_ARENA"}),
    ],
)
def test_flags_and_size_mask(size_field, size, flags):
    chunk = parse_chunk(header(0x30, size_field), 0, 8)
    assert chunk.size == size and chunk.flags == flags and chunk.prev_size == 0x30
    assert chunk.size == size_field & ~0x7


def test_parse_at_known_offsets_in_a_synthetic_heap():
    scenario = standard_heap()
    image = scenario.heap.to_bytes()
    for name in ("tcache", "t1", "unsorted", "after_unsorted", "top"):
        addr = scenario[name]
        chunk = parse_chunk(image, addr - scenario.base, 8, base=scenario.base)
        assert chunk.addr == addr
        assert chunk.size == scenario.builder.sizes.get(addr, chunk.size)
        assert chunk.user_data_offset == addr - scenario.base + 16
    after = parse_chunk(image, scenario["after_unsorted"] - scenario.base, 8, base=scenario.base)
    assert not after.prev_inuse and after.prev_size == 9 * 16
    via_memory = parse_chunk(scenario.memory(), scenario["unsorted"], 8)
    assert via_memory.addr == scenario["unsorted"] and via_memory.user_data_offset == scenario["unsorted"] + 16


def test_parse_32bit_and_big_endian():
    chunk = parse_chunk(header(0x18, 0x19, 4, "big"), 0, 4, base=0x5655A008, endian="big")
    assert (chunk.addr, chunk.prev_size, chunk.size, chunk.flags) == (0x5655A008, 0x18, 0x18, {"PREV_INUSE"})
    assert chunk.mem == 0x5655A010 and chunk.user_data_size == 0x10 and chunk.usable_size == 0x14
    mmapped = parse_chunk(header(0, 0x1002, 4), 0, 4)
    assert mmapped.is_mmapped and mmapped.usable_size == 0x1000 - 8


def test_small_sizes_clamp_user_data():
    tiny = parse_chunk(header(0, 0x8), 0, 8)
    assert tiny.user_data_size == 0 and tiny.usable_size == 0
    assert parse_chunk(header(0, 0x10), 0, 8).user_data_size == 0


def test_parse_chunk_errors():
    data = header(0, 0x21)
    with pytest.raises(ParseError, match="truncated"):
        parse_chunk(data[:15], 0, 8)
    with pytest.raises(ParseError, match="truncated"):
        parse_chunk(data, 1, 8)
    with pytest.raises(ParseError):
        parse_chunk(data, -1, 8)
    with pytest.raises(ParseError):
        parse_chunk(data, 0, 6)
    with pytest.raises(ParseError):
        parse_chunk(data, 0, 8, endian="middle")
    with pytest.raises(ParseError):
        parse_chunk("not bytes", 0, 8)
    with pytest.raises(ParseError):
        parse_chunk(data, "0", 8)  # type: ignore[arg-type]
    with pytest.raises(ParseError, match="64-bit"):
        parse_chunk(data, 2, 8, base=(1 << 64) - 1)
    with pytest.raises(ParseError, match="outside the 64-bit address space"):
        parse_chunk(b"", 2, 8, base=(1 << 64) - 1)
    with pytest.raises(ParseError):
        parse_chunk(b"", 0, 8)
    with pytest.raises(ParseError, match="base must be 0"):
        parse_chunk(Memory.from_bytes(data), 0, 8, base=4)


@pytest.mark.parametrize("ptrsize", [4, 8])
@pytest.mark.parametrize("endian", ["little", "big"])
@pytest.mark.parametrize("flags", [(), ("PREV_INUSE",), ("IS_MMAPPED", "NON_MAIN_ARENA"), 7])
def test_encode_parse_round_trip(ptrsize, endian, flags):
    for size in (0, 0x10, 0x20, 0x290, 0x1000, (1 << (8 * ptrsize)) - 8):
        raw = encode_chunk_header(0x1234, size, flags, ptrsize, endian=endian)
        assert len(raw) == 2 * ptrsize
        chunk = parse_chunk(raw, 0, ptrsize, endian=endian)
        assert chunk.prev_size == 0x1234 and chunk.size == size
        expected = set(flags) if not isinstance(flags, int) else {"PREV_INUSE", "IS_MMAPPED", "NON_MAIN_ARENA"}
        assert chunk.flags == expected
        assert encode_chunk_header(chunk.prev_size, chunk.size, chunk.flags, ptrsize, endian=endian) == raw


def test_encode_chunk_header_errors():
    with pytest.raises(ParseError, match="flag bits"):
        encode_chunk_header(0, 0x21)
    with pytest.raises(ParseError):
        encode_chunk_header(0, 1 << 32, (), 4)
    with pytest.raises(ParseError):
        encode_chunk_header(-1, 0x20)
    with pytest.raises(ParseError):
        encode_chunk_header(0, 0x20, ["BOGUS"])
    with pytest.raises(ParseError):
        encode_chunk_header(0, 0x20, (), 3)
    with pytest.raises(ParseError):
        encode_chunk_header(0, 0x20, endian="native")


def build(sizes, *, ptrsize=8, base=0x10000, tail=b""):
    blob = b""
    for size_field in sizes:
        size = size_field & ~7
        blob += header(0, size_field, ptrsize) + b"\x00" * max(0, size - 2 * ptrsize)
    return blob + tail


def test_walk_reaches_end_exactly():
    data = build([0x21, 0x31, 0x41])
    walk = walk_chunks(data, 0, 8, base=0x10000)
    assert walk.status == WALK_END and walk.ok
    assert [c.addr for c in walk.chunks] == [0x10000, 0x10020, 0x10050]
    assert walk.stop_addr == 0x10090
    assert [c.user_data_offset for c in walk.chunks] == [0x10, 0x30, 0x60]


def test_walk_stops_at_top_and_includes_it():
    data = build([0x21, 0x31, 0x1001])
    walk = walk_chunks(data, 0, 8, base=0x10000, top=0x10050)
    assert walk.status == WALK_TOP and walk.chunks[-1].addr == 0x10050 and walk.chunks[-1].size == 0x1000


def test_walk_top_header_unreadable():
    data = build([0x21])
    walk = walk_chunks(data, 0, 8, top=0x20)
    assert walk.status == WALK_TRUNCATED and "top chunk" in walk.detail


def test_walk_invalid_size_stops_and_includes_chunk():
    data = build([0x21, 0x1]) + b"\x00" * 64
    walk = walk_chunks(data, 0, 8)
    assert walk.status == WALK_INVALID_SIZE and len(walk.chunks) == 2 and walk.chunks[-1].size == 0
    assert walk.stop_addr == 0x20 and not walk.ok


def test_walk_stops_at_main_arena_double_fencepost():
    # sysmalloc before a non-contiguous sbrk gap: two CHUNK_HDR_SZ chunks with PREV_INUSE
    data = build([0x21, 0x31]) + header(0, 0x11) + header(0, 0x11) + b"\xEE" * 64
    walk = walk_chunks(data, 0, 8)
    assert walk.status == WALK_FENCEPOST and walk.ok and walk.stop_addr == 0x50
    assert [(c.addr, c.size) for c in walk.chunks] == [(0, 0x20), (0x20, 0x30), (0x50, 0x10), (0x60, 0x10)]


def test_walk_stops_at_thread_heap_fencepost():
    # a thread arena heap closed by new_heap(): old top freed, then a 0x10 chunk and a size-0 chunk
    data = build([0x21, 0x41]) + header(0x40, 0x10) + header(0x10, 0x1)
    walk = walk_chunks(data, 0, 8)
    assert walk.status == WALK_FENCEPOST and [c.size for c in walk.chunks] == [0x20, 0x40, 0x10, 0x0]
    i386 = walk_chunks(header(0, 0x11, 4) + b"\x00" * 8 + header(0, 0x9, 4) + header(0, 0x1, 4), 0, 4,
                       malloc_alignment=16)
    assert i386.status == WALK_FENCEPOST and [c.size for c in i386.chunks] == [0x10, 0x8, 0x0]


def test_lone_header_sized_chunk_is_invalid():
    data = build([0x21]) + header(0, 0x11) + header(0, 0x41) + b"\x00" * 0x30
    assert walk_chunks(data, 0, 8).status == WALK_INVALID_SIZE
    cut = build([0x21]) + header(0, 0x11) + b"\x00" * 8
    assert walk_chunks(cut, 0, 8).status == WALK_INVALID_SIZE
    at_cap = walk_chunks(build([0x21]) + header(0, 0x11) + header(0, 0x11), 0, 8, max_chunks=2)
    assert at_cap.status == WALK_LIMIT and len(at_cap.chunks) == 2


def test_walk_misaligned_size_stops():
    data = build([0x21, 0x29]) + b"\x00" * 64
    walk = walk_chunks(data, 0, 8)
    assert walk.status == WALK_MISALIGNED and walk.chunks[-1].size == 0x28


def test_walk_allows_unaligned_final_chunk_like_i386_top():
    data = build([0x11, 0x19], ptrsize=4)  # 0x18 is not 16-aligned but ends exactly at the end
    walk = walk_chunks(data, 0, 4, malloc_alignment=16)
    assert walk.status == WALK_END and len(walk.chunks) == 2
    with_top = walk_chunks(data + b"\x00" * 16, 0, 4, malloc_alignment=16, top=0x1000)
    assert with_top.status == WALK_MISALIGNED


def test_walk_overflow_past_end_and_over_top():
    data = build([0x21]) + header(0, 0x101)
    walk = walk_chunks(data, 0, 8)
    assert walk.status == WALK_OVERFLOW and walk.chunks[-1].size == 0x100
    over_top = walk_chunks(build([0x21, 0x41, 0x21]), 0, 8, top=0x30)
    assert over_top.status == WALK_OVERFLOW and "overlaps the top chunk" in over_top.detail


def test_walk_truncated_header():
    data = build([0x21]) + b"\x00" * 8
    walk = walk_chunks(data, 0, 8)
    assert walk.status == WALK_TRUNCATED and len(walk.chunks) == 1 and walk.stop_addr == 0x20


def test_walk_limit_and_end_parameter():
    data = build([0x21] * 10)
    limited = walk_chunks(data, 0, 8, max_chunks=3)
    assert limited.status == WALK_LIMIT and len(limited.chunks) == 3
    bounded = walk_chunks(data, 0, 8, end=0x60)
    assert bounded.status == WALK_END and len(bounded.chunks) == 3
    empty = walk_chunks(data, 0x20, 8, end=0x20)
    assert empty.status == WALK_END and empty.chunks == ()


def test_walk_unmapped_start_and_argument_errors():
    walk = walk_chunks(Memory([(0x1000, b"\x00" * 32)]), 0x2000, 8)
    assert walk.status == WALK_UNMAPPED and walk.chunks == ()
    for kwargs in ({"max_chunks": 0}, {"end": -1}, {"top": "x"}, {"malloc_alignment": 3}):
        with pytest.raises(ParseError):
            walk_chunks(b"\x00" * 32, 0, 8, **kwargs)
    with pytest.raises(ParseError):
        walk_chunks(b"\x00" * 32, -1, 8)
    with pytest.raises(ParseError):
        walk_chunks(b"\x00" * 32, 1, 8, base=(1 << 64) - 1)
    with pytest.raises(ParseError, match="outside the 64-bit address space"):
        walk_chunks(b"", 2, 8, base=(1 << 64) - 1)


def test_walk_standard_heap_matches_builder():
    scenario = standard_heap()
    walk = walk_chunks(scenario.heap.to_bytes(), 0, 8, base=scenario.base, top=scenario["top"])
    assert walk.status == WALK_TOP
    assert [chunk.addr for chunk in walk.chunks[:-1]] == sorted(scenario.builder.sizes)
    assert all(chunk.size == scenario.builder.sizes[chunk.addr] for chunk in walk.chunks[:-1])
