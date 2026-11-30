"""glibc malloc arithmetic, checked against values derived from glibc's malloc.c macros.

Known answers used here are the classic, widely documented x86-64 facts:
malloc(24) -> 0x20 chunk, malloc(25) -> 0x30 chunk, MINSIZE 0x20, NFASTBINS 10,
tcache covers chunk sizes 0x20..0x410 in 64 bins, MIN_LARGE_SIZE 0x400 (bin 64),
and the tcache_perthread_struct chunk is 0x251 before glibc 2.30 and 0x291 since.
"""

from __future__ import annotations

import pytest

from heap_lens.core.errors import ParseError
from heap_lens.core.params import (
    DEFAULT_GLIBC,
    FLAG_NAMES,
    IS_MMAPPED,
    NON_MAIN_ARENA,
    PREV_INUSE,
    SIZE_BITS,
    HeapParams,
    decode_flags,
    encode_flags,
    format_glibc_version,
    parse_glibc_version,
    resolve_alignment,
)

X64 = HeapParams()
X86 = HeapParams(ptrsize=4, malloc_alignment=16)  # i386, glibc >= 2.26
ARM32 = HeapParams(ptrsize=4)  # 32-bit with MALLOC_ALIGNMENT 8


def test_flag_constants():
    assert (PREV_INUSE, IS_MMAPPED, NON_MAIN_ARENA, SIZE_BITS) == (1, 2, 4, 7)
    assert decode_flags(0x291) == {"PREV_INUSE"}
    assert decode_flags(0x1007) == FLAG_NAMES
    assert decode_flags(0x20) == frozenset()
    assert decode_flags(0x2A) == {"IS_MMAPPED"}
    assert decode_flags(0x24) == {"NON_MAIN_ARENA"}


def test_encode_flags():
    assert encode_flags(["PREV_INUSE", "NON_MAIN_ARENA"]) == 5
    assert encode_flags(()) == 0
    assert encode_flags(7) == 7
    assert encode_flags(frozenset({"IS_MMAPPED"})) == 2
    for bad in (8, -1, True, "PREV_INUSE", b"x", ["BOGUS"], [1], object()):
        with pytest.raises(ParseError):
            encode_flags(bad)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "value, expected",
    [
        (None, DEFAULT_GLIBC),
        ("2.35", (2, 35)),
        (" glibc 2.31 ", (2, 31)),
        ("glibc-2.27", (2, 27)),
        ("GLIBC2.23", (2, 23)),
        ("v2.39", (2, 39)),
        ("2.36.9000", (2, 36)),
        ((2, 32), (2, 32)),
        ([2, 26, 1], (2, 26)),
    ],
)
def test_parse_glibc_version(value, expected):
    assert parse_glibc_version(value) == expected


@pytest.mark.parametrize(
    "value",
    ["", "2", "2.", "two.35", "3.0", "1.9", "2.35.1.2", "2.³⁵", "2.1000", (2,), (2, 3, 4, 5), (3, 1),
     (2, "35"), (2, -1), 2.35, b"2.35", {"major": 2}],
)
def test_parse_glibc_version_rejects(value):
    with pytest.raises(ParseError):
        parse_glibc_version(value)


def test_format_glibc_version():
    assert format_glibc_version((2, 35)) == "2.35"


def test_resolve_alignment():
    assert resolve_alignment(8) == 16
    assert resolve_alignment(4) == 8
    assert resolve_alignment(8, 0) == 16
    assert resolve_alignment(4, 16) == 16
    assert resolve_alignment(8, 8) == 8  # deliberately relaxed setting
    for bad in (4, 12, 24, 8192, -16, True, 16.0, "16"):
        with pytest.raises(ParseError):
            resolve_alignment(8, bad)
    with pytest.raises(ParseError):
        resolve_alignment(6)


def test_params_validation_and_normalisation():
    params = HeapParams(ptrsize=4, endian="big", glibc_version="2.31", malloc_alignment=0)  # type: ignore[arg-type]
    assert params.glibc_version == (2, 31) and params.malloc_alignment == 8 and params.endian == "big"
    assert HeapParams(glibc_version=None, malloc_alignment=None).glibc_version == DEFAULT_GLIBC  # type: ignore[arg-type]
    for kwargs in ({"ptrsize": 2}, {"endian": "pdp"}, {"glibc_version": "1.0"}, {"malloc_alignment": 3}):
        with pytest.raises(ParseError):
            HeapParams(**kwargs)  # type: ignore[arg-type]
    assert "glibc 2.31" in params.describe() and "32-bit big-endian" in params.describe()


def test_basic_quantities():
    assert (X64.size_sz, X64.chunk_hdr_sz, X64.align_mask, X64.min_chunk_size, X64.minsize) == (8, 16, 15, 32, 0x20)
    assert (ARM32.minsize, X86.minsize) == (0x10, 0x10)
    assert X64.ptr_mask == (1 << 64) - 1 and ARM32.ptr_mask == 0xFFFFFFFF


def test_request2size_known_answers():
    assert [X64.request2size(n) for n in (0, 1, 24, 25, 40, 0x408)] == [0x20, 0x20, 0x20, 0x30, 0x30, 0x410]
    assert [ARM32.request2size(n) for n in (0, 12, 13, 20, 21)] == [0x10, 0x10, 0x18, 0x18, 0x20]
    assert [X86.request2size(n) for n in (0, 12, 13, 28, 29)] == [0x10, 0x10, 0x20, 0x20, 0x30]
    with pytest.raises(ParseError):
        X64.request2size(-1)


def test_nfastbins():
    assert X64.max_fast_size == 160 and ARM32.max_fast_size == 80
    assert X64.nfastbins == 10
    assert ARM32.nfastbins == 10
    assert X86.nfastbins == 11  # MALLOC_ALIGNMENT 16 on i386 adds a fastbin slot


def test_fastbin_index_round_trip():
    assert [X64.fastbin_index(size) for size in (0x20, 0x30, 0x80, 0xB0)] == [0, 1, 6, 9]
    assert [ARM32.fastbin_index(size) for size in (0x10, 0x18, 0x40)] == [0, 1, 6]
    for params in (X64, ARM32, X86):
        for index in range(params.nfastbins):
            assert params.fastbin_index(params.fastbin_size(index)) == index


def test_smallbin_and_largebin_known_answers():
    assert X64.min_large_size == 0x400 and X64.smallbin_correction == 0
    assert X64.smallbin_index(0x20) == 2 and X64.smallbin_index(0x3F0) == 63
    assert X64.in_smallbin_range(0x3F0) and not X64.in_smallbin_range(0x400)
    assert X64.largebin_index(0x400) == 64
    assert X64.largebin_index(0xC30) == 96 and X64.largebin_index(0xC40) == 97
    # one size per branch of largebin_index_64
    assert [X64.largebin_index(size) for size in (0x2000, 0x8000, 0x20000, 0x40000, 0xC0000, 1 << 40)] == [
        107, 118, 123, 125, 126, 126,
    ]
    assert X64.bin_index(0x100) == 16 and X64.bin_index(0x500) == X64.largebin_index(0x500) == 68
    assert ARM32.min_large_size == 0x200 and ARM32.smallbin_index(0x10) == 2 and ARM32.largebin_index(0x200) == 64
    assert ARM32.largebin_index(0x980) == 56 + 38 and ARM32.largebin_index(0xA00) == 91 + 5
    assert X86.smallbin_correction == 1 and X86.min_large_size == 0x3F0
    assert X86.smallbin_index(0x10) == 2 and X86.smallbin_index(0x3E0) == 63
    assert X86.largebin_index(0x3F0) == 64 and X86.largebin_index(0xB40) == 49 + 45
    assert X86.largebin_index(0xB80) == 91 + (0xB80 >> 9)


def test_tcache_indexing():
    assert X64.csize2tidx(0x20) == 0 and X64.csize2tidx(0x410) == 63 and X64.csize2tidx(0x420) == 64
    assert X64.tidx2csize(0) == 0x20 and X64.tidx2csize(63) == 0x410
    assert X64.csize2tidx(0x10) < 0
    assert ARM32.tidx2csize(63) == 63 * 8 + 0x10
    for params in (X64, ARM32, X86):
        for index in range(64):
            assert params.csize2tidx(params.tidx2csize(index)) == index


@pytest.mark.parametrize(
    "params, struct_size, chunk_size",
    [
        (HeapParams(glibc_version=(2, 35)), 0x280, 0x290),
        (HeapParams(glibc_version=(2, 30)), 0x280, 0x290),
        (HeapParams(glibc_version=(2, 29)), 0x240, 0x250),
        (HeapParams(glibc_version=(2, 26)), 0x240, 0x250),
        (HeapParams(ptrsize=4, glibc_version=(2, 35)), 0x180, 0x188),
        (HeapParams(ptrsize=4, glibc_version=(2, 35), malloc_alignment=16), 0x180, 0x190),
        (HeapParams(ptrsize=4, glibc_version=(2, 27)), 0x140, 0x148),
    ],
)
def test_tcache_struct_sizes(params, struct_size, chunk_size):
    assert params.tcache_struct_size() == struct_size
    assert params.tcache_chunk_size() == chunk_size


def test_tcache_struct_custom_bins():
    assert X64.tcache_entries_offset(3) == 8  # 3 uint16 counts padded to pointer alignment
    assert X64.tcache_struct_size(3) == 8 + 24
    assert X64.tcache_entries_offset(64, 1) == 64


def test_version_features():
    old, mid, new = HeapParams(glibc_version=(2, 22)), HeapParams(glibc_version=(2, 26)), HeapParams()
    assert (old.has_attached_threads, old.has_tcache, old.has_have_fastchunks, old.safe_linking) == (False,) * 4
    assert (mid.has_attached_threads, mid.has_tcache, mid.has_have_fastchunks) == (True, True, False)
    assert (new.has_have_fastchunks, new.safe_linking, new.tcache_counts_size) == (True, True, 2)
    assert HeapParams(glibc_version=(2, 31)).safe_linking is False
    assert HeapParams(glibc_version=(2, 32)).safe_linking is True
    assert HeapParams(glibc_version=(2, 29)).tcache_counts_size == 1


def test_alignment_helpers():
    assert X64.aligned(0x20) and not X64.aligned(0x28)
    assert not X64.misaligned_chunk(0x555555559290) and X64.misaligned_chunk(0x555555559298)
    assert not X86.misaligned_chunk(0x5655A008) and X86.misaligned_chunk(0x5655A010)
    assert not ARM32.misaligned_chunk(0x5655A010) and ARM32.misaligned_chunk(0x5655A014)
