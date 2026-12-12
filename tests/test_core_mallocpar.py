from __future__ import annotations

import pytest

from heap_lens.core.errors import ParseError
from heap_lens.core.mallocpar import encode_malloc_par, malloc_par_layout, read_malloc_par
from heap_lens.core.memory import ByteReader, Memory
from heap_lens.core.params import HeapParams


@pytest.mark.parametrize(
    "version, ptrsize, sbrk, size",
    [
        ((2, 23), 8, 0x50, 0x58),   # max_total_mem still present
        ((2, 24), 8, 0x48, 0x50),
        ((2, 26), 8, 0x48, 0x70),   # + tcache_bins, tcache_max_bytes, tcache_count, tcache_unsorted_limit
        ((2, 35), 8, 0x60, 0x88),   # + thp_pagesize, hp_pagesize, hp_flags
        ((2, 43), 8, 0x68, 0x90),   # + thp_mode
        ((2, 44), 8, 0x68, 0x88),   # - tcache_unsorted_limit
        ((2, 23), 4, 0x30, 0x34),
        ((2, 35), 4, 0x38, 0x4C),
        ((2, 43), 4, 0x3C, 0x50),
    ],
)
def test_layout_per_version(version, ptrsize, sbrk, size):
    fields, total = malloc_par_layout(HeapParams(ptrsize=ptrsize, glibc_version=version))
    assert fields["sbrk_base"] == (sbrk, ptrsize) and total == size
    assert ("max_total_mem" in fields) == (version < (2, 24))
    assert ("tcache_count" in fields) == (version >= (2, 26))
    assert ("thp_mode" in fields) == (version >= (2, 43))
    assert ("tcache_unsorted_limit" in fields) == ((2, 26) <= version < (2, 44))


@pytest.mark.parametrize("params", [HeapParams(), HeapParams(ptrsize=4, endian="big", glibc_version=(2, 27)),
                                    HeapParams(glibc_version=(2, 44))])
def test_round_trip_and_accessors(params):
    values = {"trim_threshold": 0x20000, "mmap_threshold": 0x20000, "n_mmaps": 1, "max_n_mmaps": 2,
              "mmapped_mem": 0x1000, "max_mmapped_mem": 0x2000, "sbrk_base": 0x55550000,
              "tcache_bins": 64, "tcache_count": 7}
    blob = encode_malloc_par(values, params)
    mp = read_malloc_par(ByteReader(Memory.from_bytes(blob, 0x9000), params.ptrsize, params.endian), params, 0x9000)
    assert mp.addr == 0x9000 and mp.size == len(blob)
    assert mp.sbrk_base == 0x55550000 and mp.tcache_count == 7 and mp.tcache_bins == 64
    assert mp.get("top_pad") == 0 and mp.get("no_such_field") is None
    assert mp.problems(params) == []


def test_problems_flag_implausible_values():
    params = HeapParams()
    blob = encode_malloc_par({"tcache_count": 0x10000, "tcache_bins": 1000, "n_mmaps": 5, "max_n_mmaps": 1,
                              "mmapped_mem": 9, "max_mmapped_mem": 1}, params)
    mp = read_malloc_par(ByteReader(Memory.from_bytes(blob, 0)), params, 0)
    problems = " | ".join(mp.problems(params))
    for text in ("tcache_count", "tcache_bins 1000", "n_mmaps 5", "mmapped_mem"):
        assert text in problems


def test_a_malloc_par_read_with_another_versions_layout_is_implausible():
    """tcache_bins is never 0 in a live mp_; a 2.31 mp_ read with the 2.35 layout finds 0 there."""
    old, new = HeapParams(glibc_version=(2, 31)), HeapParams(glibc_version=(2, 35))
    values = {"trim_threshold": 0x20000, "top_pad": 0x20000, "mmap_threshold": 0x20000, "arena_test": 8,
              "n_mmaps_max": 0x10000, "sbrk_base": 0x555555559000, "tcache_bins": 64, "tcache_max_bytes": 0x408,
              "tcache_count": 7}
    blob = encode_malloc_par(values, old) + bytes(0x40)
    assert read_malloc_par(ByteReader(Memory.from_bytes(blob, 0)), old, 0).problems(old) == []
    misread = read_malloc_par(ByteReader(Memory.from_bytes(blob, 0)), new, 0)
    assert misread.tcache_bins == 0 and "tcache_bins 0 is outside 1..64" in misread.problems(new)
    blob = encode_malloc_par({"tcache_bins": 1, "tcache_count": 0}, new)  # glibc.malloc.tcache_max=0, count=0
    assert read_malloc_par(ByteReader(Memory.from_bytes(blob, 0)), new, 0).problems(new) == []


def test_pre_tcache_versions_have_no_tcache_fields():
    params = HeapParams(glibc_version=(2, 23))
    mp = read_malloc_par(ByteReader(Memory.from_bytes(encode_malloc_par({}, params), 0)), params, 0)
    assert mp.tcache_count is None and mp.tcache_bins is None and mp.problems(params) == []


def test_errors():
    params = HeapParams()
    with pytest.raises(ParseError, match="truncated malloc_par"):
        read_malloc_par(ByteReader(Memory.from_bytes(b"\x00" * 16, 0)), params, 0)
    with pytest.raises(ParseError, match="unknown malloc_par field"):
        encode_malloc_par({"thp_mode": 1}, HeapParams(glibc_version=(2, 35)))
    with pytest.raises(ParseError):
        encode_malloc_par({"n_mmaps": 1 << 40}, params)
