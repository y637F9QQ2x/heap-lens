"""Arithmetic added for glibc 2.35+ (heap_info), 2.42+ (large tcache) and 2.43+ (no fastbins)."""

from __future__ import annotations

import pytest

from heap_lens.core.errors import ParseError
from heap_lens.core.params import (
    GLIBC_LARGE_TCACHE,
    GLIBC_NO_FASTBINS,
    HeapParams,
    check_page_size,
    format_size_range,
)


def test_version_dependent_properties():
    old, mid, large, nofast = (HeapParams(glibc_version=version)
                               for version in ((2, 27), (2, 35), GLIBC_LARGE_TCACHE, GLIBC_NO_FASTBINS))
    assert [p.tcache_nbins for p in (old, mid, large, nofast)] == [64, 64, 76, 76]
    assert [p.tcache_uses_slots for p in (old, mid, large, nofast)] == [False, False, True, True]
    assert [p.tcache_fill_count for p in (old, mid, large, nofast)] == [7, 7, 7, 16]
    assert [p.has_fastbins for p in (old, mid, large, nofast)] == [True, True, True, False]
    assert [p.has_have_fastchunks for p in (old, mid, large, nofast)] == [True, True, True, False]
    assert nofast.nfastbins == 0 and mid.nfastbins == 10
    assert [HeapParams(glibc_version=v).tcache_key_kind for v in ((2, 28), (2, 29), (2, 33), (2, 34))] == [
        None, "struct", "struct", "random"]
    assert [p.heap_info_has_pagesize for p in (old, mid)] == [False, True]
    assert old.heap_info_size == 0x20 and mid.heap_info_size == 0x30
    assert mid.default_heap_max_size == 64 << 20 and HeapParams(ptrsize=4).default_heap_max_size == 1 << 20
    assert large.tcache_chunk_size() == 0x300 and mid.tcache_chunk_size() == 0x290
    assert HeapParams(glibc_version=(2, 29)).tcache_chunk_size() == 0x250


def test_global_max_fast_values():
    x64, i386 = HeapParams(), HeapParams(ptrsize=4, malloc_alignment=16)
    assert x64.default_max_fast == 0x80 and x64.max_fast_limit == 0xA0 and x64.set_max_fast(0) == 0x10
    assert i386.default_max_fast == 0x40 and i386.max_fast_limit == 0x50
    assert HeapParams(ptrsize=4).default_max_fast == 0x40 and HeapParams(ptrsize=4).max_fast_limit == 0x50


def test_large_tcache_index_arithmetic():
    params = HeapParams(glibc_version=(2, 42))
    assert params.max_tcache_small_size == 0x410
    assert params.tcache_index(0x410) == 63 and params.tcache_index(0x420) == 64
    assert params.tcache_index(0x7F0) == 64 and params.tcache_index(0x800) == 65
    assert params.tcache_index(0x3FFFF0) == 75 and params.tcache_index(0x400000) is None
    assert params.tcache_index(0x10) is None and params.tcache_index(0x420, 64) is None
    assert params.tcache_index(0x20, 0) is None
    assert params.tcache_size_range(0) == (0x20, 0x20) and params.tcache_size_range(64) == (0x420, 0x7F0)
    assert params.tcache_size_range(65) == (0x800, 0xFF0) and params.tcache_size_range(75) == (0x200000, 0x3FFFF0)
    i386 = HeapParams(ptrsize=4, glibc_version=(2, 43), malloc_alignment=16)
    assert i386.max_tcache_small_size == 0x400 and i386.tcache_index(0x410) == 64
    with pytest.raises(ParseError):
        params.tcache_size_range(-1)
    assert HeapParams().tcache_index(0x420) is None  # 64-bin tcache before glibc 2.42


def test_glibc_242_large_tcache_pivot_is_the_usable_size():
    # glibc 2.42: MAX_TCACHE_SMALL_SIZE = tidx2usize(63); 2.43 switched to tidx2csize(63).
    i386_242 = HeapParams(ptrsize=4, glibc_version=(2, 42), malloc_alignment=16)
    assert i386_242.tcache_large_pivot == 0x3FC
    assert i386_242.tcache_index(0x400) == 63
    assert i386_242.tcache_index(0x410) == 65 and i386_242.tcache_index(0x7F0) == 65
    assert i386_242.tcache_index(0x800) == 66
    assert i386_242.tcache_size_range(65) == (0x410, 0x7F0)
    assert i386_242.tcache_size_range(66) == (0x800, 0xFF0)
    i386_243 = HeapParams(ptrsize=4, glibc_version=(2, 43), malloc_alignment=16)
    assert i386_243.tcache_large_pivot == 0x400
    assert i386_243.tcache_index(0x410) == 64 and i386_243.tcache_size_range(64) == (0x410, 0x7F0)
    amd64_242 = HeapParams(glibc_version=(2, 42))
    assert amd64_242.tcache_large_pivot == 0x408 and amd64_242.tcache_index(0x420) == 64


def test_tcache_index_rounds_misaligned_sizes_like_glibc():
    # glibc 2.42+: csize2tidx(x) = (x - MINSIZE) / MALLOC_ALIGNMENT (floor); earlier: round up.
    assert HeapParams(glibc_version=(2, 41)).tcache_index(0x28) == 1
    assert HeapParams(glibc_version=(2, 42)).tcache_index(0x28) == 0
    assert HeapParams(glibc_version=(2, 43)).tcache_index(0x28) == 0
    assert HeapParams(glibc_version=(2, 42)).tcache_index(0x418) == 63
    assert HeapParams(glibc_version=(2, 41)).tcache_index(0x418) is None


@pytest.mark.parametrize("params", [HeapParams(), HeapParams(ptrsize=4), HeapParams(ptrsize=4, malloc_alignment=16),
                                    HeapParams(malloc_alignment=32)])
def test_bin_size_ranges_invert_bin_index(params):
    assert params.bin_size_range(1) == (params.minsize, None)
    for index in range(2, 64):
        lo, hi = params.bin_size_range(index)
        assert lo == hi and (lo < params.minsize or params.smallbin_index(lo) == index)
    for index in range(64, 127):
        lo, hi = params.bin_size_range(index)
        if hi is not None and hi < lo:
            continue  # no size maps to this index (e.g. 95 with MALLOC_ALIGNMENT 16 on 32-bit)
        assert params.bin_index(lo) == index
        assert lo == params.min_large_size or params.bin_index(lo - params.malloc_alignment) < index
        if hi is None:
            assert index == 126
        else:
            assert params.bin_index(hi) == index and params.bin_index(hi + params.malloc_alignment) > index
    lo, hi = params.bin_size_range(127)  # bin 127 is never used
    assert hi < lo
    with pytest.raises(ParseError):
        params.bin_size_range(0)


def test_known_bin_ranges():
    params = HeapParams()
    assert params.bin_size_range(64) == (0x400, 0x430) and params.bin_size_range(2) == (0x20, 0x20)
    assert params.bin_size_range(126)[1] is None
    i386 = HeapParams(ptrsize=4, malloc_alignment=16)
    assert i386.bin_size_range(64) == (0x3F0, 0x3F0)
    lo, hi = i386.bin_size_range(95)
    assert hi < lo  # largebin_index_32_big never yields 95


def test_size_ranges_pages_and_copies():
    assert format_size_range(0x20, 0x20) == "0x20" and format_size_range(0x400, 0x430) == "0x400-0x430"
    assert format_size_range(0x80000, None) == "0x80000+"
    assert check_page_size(0x10000) == 0x10000
    for bad in (0x1000 + 1, 1024, 1 << 31, "4096"):
        with pytest.raises(ParseError):
            check_page_size(bad)
    params = HeapParams(ptrsize=4, malloc_alignment=16)
    assert params.first_chunk_at(0x5655A000) == 0x5655A008 and HeapParams().first_chunk_at(0x1000) == 0x1000
    assert params.with_version("2.23").glibc_version == (2, 23) and params.with_alignment(8).malloc_alignment == 8


# --- mmapped chunks: mmap_set_chunk from glibc 2.43 -------------------------------------------


def test_mmapped_chunk_arithmetic_before_and_after_mmap_set_chunk():
    from heap_lens.core.params import GLIBC_MMAP_SET_CHUNK, MMAP_HP

    old, new = HeapParams(glibc_version=(2, 42)), HeapParams(glibc_version=GLIBC_MMAP_SET_CHUNK)
    i386 = HeapParams(ptrsize=4, glibc_version=(2, 43), malloc_alignment=16)
    assert (old.mmap_set_chunk, new.mmap_set_chunk, HeapParams(glibc_version=(2, 44)).mmap_set_chunk) == (
        False, True, True)
    # glibc 2.42 and older: prev_size + size is the whole mapping, prev_size carries no flag
    assert old.mmap_base_offset(0x11) == 0x11 and old.mmap_is_hp(0x11) is False
    assert old.mmap_size(0, 0x201000) == 0x201000 and old.mmapped_usable_size(0x201000) == 0x200ff0
    # glibc 2.43+: size leaves out the trailing CHUNK_HDR_SZ, bit 0 of prev_size is MMAP_HP
    assert MMAP_HP == 1
    assert new.mmap_size(0, 0x200FF0) == 0x201000 and new.mmapped_usable_size(0x200FF0) == 0x200FE8
    assert new.mmap_base_offset(0x10 | MMAP_HP) == 0x10 and new.mmap_is_hp(0x10 | MMAP_HP) is True
    assert new.mmap_size(0x10 | MMAP_HP, 0x1FE0) == 0x2000 and new.mmap_is_hp(0x10) is False
    assert i386.mmap_size(8, 0x200FF0) == 0x201000 and i386.mmapped_usable_size(0x200FF0) == 0x200FEC
    # boundary: a size smaller than the header gives no usable bytes rather than a negative count
    assert new.mmapped_usable_size(4) == 0 and old.mmapped_usable_size(0x10) == 0
