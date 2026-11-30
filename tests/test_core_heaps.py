from __future__ import annotations

import pytest

from heap_lens.core.arena import layout_for
from heap_lens.core.errors import ParseError
from heap_lens.core.heaps import (
    HeapInfo,
    arena_heaps,
    encode_heap_info,
    heap_for_ptr,
    read_heap_info,
    thread_first_chunk,
)
from heap_lens.core.memory import ByteReader, Memory
from heap_lens.core.params import HeapParams

from synthetic_heap import thread_heaps

X64 = HeapParams()
OLD = HeapParams(glibc_version=(2, 31))
I386 = HeapParams(ptrsize=4, malloc_alignment=16)


@pytest.mark.parametrize("params, size", [(X64, 0x30), (OLD, 0x20), (I386, 0x18),
                                          (HeapParams(ptrsize=4, glibc_version=(2, 23)), 0x10),
                                          (HeapParams(ptrsize=4, glibc_version=(2, 31), malloc_alignment=16), 0x18)])
def test_heap_info_sizes_match_glibc(params, size):
    # sizeof(heap_info) + 2 * SIZE_SZ must be a multiple of MALLOC_ALIGNMENT (glibc's pad)
    assert params.heap_info_size == size
    assert (params.heap_info_size + params.chunk_hdr_sz) % params.malloc_alignment == 0


def test_heap_for_ptr():
    assert heap_for_ptr(0x7FFFF0123456, 64 << 20) == 0x7FFFF0000000
    assert heap_for_ptr(0xF7012345, 1 << 20) == 0xF7000000
    for bad in ((0x1000, 1000), (0x1000, 0), (-1, 4096), (0x1000, "x")):
        with pytest.raises(ParseError):
            heap_for_ptr(*bad)


def test_thread_first_chunk_matches_known_offsets():
    # x86-64: arena at heap+0x30 (2.35+) or heap+0x20, first chunk at heap+0x8d0 / heap+0x8c0
    assert thread_first_chunk(X64, 0x7FFFF0000030) == 0x7FFFF00008D0
    assert thread_first_chunk(OLD, 0x7FFFF0000020) == 0x7FFFF00008C0
    assert thread_first_chunk(HeapParams(glibc_version=(2, 43)), 0x7FFFF0000030) == \
        0x7FFFF0000030 + layout_for(HeapParams(glibc_version=(2, 43))).size + 0x0
    first = thread_first_chunk(I386, 0xF7000018)
    assert not I386.misaligned_chunk(first) and first >= 0xF7000018 + layout_for(I386).size


@pytest.mark.parametrize("params", [X64, OLD, I386, HeapParams(ptrsize=8, endian="big")])
def test_encode_and_read_heap_info_round_trip(params):
    info = HeapInfo(addr=0x10000, ar_ptr=0x10000 + params.heap_info_size, prev=0x2000000, size=0x21000,
                    mprotect_size=0x21000, pagesize=4096 if params.heap_info_has_pagesize else None,
                    struct_size=params.heap_info_size)
    blob = encode_heap_info(info, params)
    assert len(blob) == params.heap_info_size
    decoded = read_heap_info(ByteReader(Memory.from_bytes(blob, 0x10000), params.ptrsize, params.endian), params,
                             0x10000)
    assert decoded == info and decoded.end == 0x31000
    assert encode_heap_info(info, params, endian="big" if params.endian == "little" else "little") != blob


def test_heap_info_errors():
    with pytest.raises(ParseError, match="truncated heap_info"):
        read_heap_info(ByteReader(Memory.from_bytes(b"\x00" * 8, 0x1000)), X64, 0x1000)
    with pytest.raises(ParseError):
        encode_heap_info("info", X64)  # type: ignore[arg-type]
    bogus = HeapInfo(0, -1, 0, 0, 0, None, 0x30)
    with pytest.raises(ParseError):
        encode_heap_info(bogus, X64)


@pytest.mark.parametrize("params", [X64, OLD, I386, HeapParams(glibc_version=(2, 43))])
@pytest.mark.parametrize("heaps", [1, 2, 3])
def test_arena_heaps_follow_prev(params, heaps):
    threads = thread_heaps(params, heaps=heaps)
    reader = ByteReader(threads.memory(), params.ptrsize, params.endian)
    regions, problems = arena_heaps(reader, params, threads.arena.addr, threads.arena.top,
                                    params.default_heap_max_size)
    assert problems == []
    assert [region.heap_info.addr for region in regions] == threads.heap_infos  # oldest first
    assert regions[0].start == thread_first_chunk(params, threads.arena.addr)
    assert "after the malloc_state" in regions[0].source
    for region in regions[1:]:
        assert region.start == region.heap_info.addr + params.heap_info_size
    assert all(region.end == region.heap_info.addr + 0x21000 for region in regions)


def _threads_reader(heaps=2):
    threads = thread_heaps(heaps=heaps)
    regions = threads.regions()
    return threads, regions


def _reader(regions):
    return ByteReader(Memory(regions), 8)


def _patch(regions, addr, value):
    out = []
    for start, data in regions:
        if start <= addr < start + len(data):
            buf = bytearray(data)
            buf[addr - start:addr - start + 8] = value.to_bytes(8, "little")
            data = bytes(buf)
        out.append((start, data))
    return out


def test_arena_heaps_report_bad_heap_info():
    threads, regions = _threads_reader(2)
    newest = threads.heap_infos[-1]
    heap_max = X64.default_heap_max_size
    # a heap_info that names another arena and has a size beyond HEAP_MAX_SIZE
    bad = _patch(_patch(regions, newest, 0x4141414141414140), newest + 16, heap_max * 2)
    found, problems = arena_heaps(_reader(bad), X64, threads.arena.addr, threads.arena.top, heap_max)
    kinds = [kind for kind, _, _ in problems]
    assert kinds == ["heap_info_mismatch"] and "ar_ptr is 0x4141414141414140" in problems[0][2]
    assert "size" in problems[0][2] and found[-1].end is None
    # mprotect_size below size and a non power-of-two pagesize
    odd = _patch(_patch(regions, newest + 24, 0x1000), newest + 32, 0x1234)
    _, problems = arena_heaps(_reader(odd), X64, threads.arena.addr, threads.arena.top, heap_max)
    assert "mprotect_size" in problems[0][2] and "pagesize 0x1234" in problems[0][2]
    # a prev that is not HEAP_MAX_SIZE aligned stops the chain
    unaligned = _patch(regions, newest + 8, threads.heap_infos[0] + 0x10)
    found, problems = arena_heaps(_reader(unaligned), X64, threads.arena.addr, threads.arena.top, heap_max)
    assert [kind for kind, _, _ in problems] == ["heap_info_mismatch"] and "not HEAP_MAX_SIZE aligned" in \
        problems[0][2] and len(found) == 1


def test_arena_heaps_cycles_limits_and_holes():
    threads, regions = _threads_reader(3)
    heap_max = X64.default_heap_max_size
    newest, middle = threads.heap_infos[-1], threads.heap_infos[1]
    looping = _patch(regions, middle + 8, newest)  # middle.prev -> newest
    found, problems = arena_heaps(_reader(looping), X64, threads.arena.addr, threads.arena.top, heap_max)
    assert problems[-1][0] == "heap_info_cycle" and len(found) == 2
    found, problems = arena_heaps(_reader(regions), X64, threads.arena.addr, threads.arena.top, heap_max,
                                  max_heaps=1)
    assert problems == [("heap_info_cycle", middle, "stopped after 1 heaps of the arena")] and len(found) == 1
    missing = [(start, data) for start, data in regions if start != middle]
    found, problems = arena_heaps(_reader(missing), X64, threads.arena.addr, threads.arena.top, heap_max)
    assert problems[0][0] == "heap_info_unreadable" and len(found) == 1
    found, problems = arena_heaps(_reader(regions), X64, threads.arena.addr, 0x10, heap_max)
    assert problems and problems[0][0] == "heap_info_unreadable" and found == []
