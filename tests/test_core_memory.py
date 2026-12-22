from __future__ import annotations

import pytest

from heap_lens.core.errors import HeapLensError, ParseError
from heap_lens.core.memory import (
    MAX_ADDRESS,
    MAX_READ,
    MAX_REGIONS,
    ByteReader,
    Memory,
    as_memory,
    check_endian,
    check_int,
    check_ptrsize,
    to_bytes,
)


def test_parse_error_is_a_value_error_and_a_heap_lens_error():
    assert issubclass(ParseError, ValueError)
    assert issubclass(ParseError, HeapLensError)


@pytest.mark.parametrize("value", [0, 1, MAX_ADDRESS])
def test_check_int_accepts_in_range(value):
    assert check_int("x", value) == value


@pytest.mark.parametrize("value", [-1, MAX_ADDRESS + 1, True, False, 1.0, "1", None, b"\x01"])
def test_check_int_rejects(value):
    with pytest.raises(ParseError):
        check_int("x", value)


def test_check_int_custom_bounds_and_int_subclass():
    import enum

    class E(enum.IntEnum):
        A = 5

    assert check_int("x", E.A, 5, 5) == 5 and type(check_int("x", E.A, 5, 5)) is int
    with pytest.raises(ParseError, match="out of range"):
        check_int("x", 4, 5, 6)


@pytest.mark.parametrize("value", [4, 8])
def test_check_ptrsize_valid(value):
    assert check_ptrsize(value) == value


@pytest.mark.parametrize("value", [0, 1, 2, 3, 5, 16, True, "8", None, 8.0])
def test_check_ptrsize_invalid(value):
    with pytest.raises(ParseError):
        check_ptrsize(value)


def test_check_endian():
    assert check_endian("little") == "little"
    assert check_endian("big") == "big"
    for bad in ("LITTLE", "", None, 0, b"little"):
        with pytest.raises(ParseError):
            check_endian(bad)


def test_to_bytes():
    assert to_bytes(b"ab") == b"ab"
    assert to_bytes(bytearray(b"ab")) == b"ab"
    assert to_bytes(memoryview(b"abc")[1:]) == b"bc"
    released = memoryview(b"abc")
    released.release()
    with pytest.raises(ParseError):
        to_bytes(released)
    for bad in ("ab", None, 3, [1, 2]):
        with pytest.raises(ParseError):
            to_bytes(bad)


def test_memory_basic_reads_and_bounds():
    memory = Memory([(0x1000, b"\x01\x02\x03\x04")])
    assert memory.regions == ((0x1000, 0x1004),)
    assert memory.total_size == 4
    assert memory.read(0x1000, 4) == b"\x01\x02\x03\x04"
    assert memory.read(0x1003, 1) == b"\x04"
    assert memory.read(0x5000, 0) == b""
    assert memory.contains(0x1000, 4) and memory.contains(0x1003)
    assert not memory.contains(0x1003, 2)
    assert not memory.contains(0xFFF)
    assert not memory.contains(0x1004)
    assert not memory.contains(-1) and not memory.contains("x") and not memory.contains(0x1000, -1)
    assert not memory.contains(True)
    assert memory.contains(0x1000, 0)
    assert memory.region_bounds(0x1002) == (0x1000, 0x1004)
    assert memory.region_bounds(0x1004) is None
    assert memory.region_bounds(-5) is None and memory.region_bounds(None) is None
    for addr, size in ((0x1001, 4), (0xFFF, 2), (0x2000, 1)):
        with pytest.raises(ParseError, match="outside mapped memory"):
            memory.read(addr, size)
    with pytest.raises(ParseError):
        memory.read(-1, 1)
    with pytest.raises(ParseError):
        memory.read(0x1000, MAX_READ + 1)
    assert "0x1000-0x1004" in repr(memory)


def test_memory_merges_adjacent_and_identical_overlaps():
    memory = Memory([(0x10, b"cd"), (0x0E, b"ab"), (0x12, b"ef"), (0x11, b"de"), (0x20, b"")])
    assert memory.regions == ((0x0E, 0x14),)
    assert memory.read(0x0E, 6) == b"abcdef"
    nested = Memory([(0, b"abcdef"), (2, b"cd")])
    assert nested.regions == ((0, 6),) and nested.read(0, 6) == b"abcdef"


def test_memory_merges_many_overlapping_regions_in_linear_time():
    """20 000 regions of 1 KiB, each overlapping the one before by a byte: one region, the right bytes.

    An algorithmic bound, not a benchmark: re-joining the merged bytes at every overlap takes minutes.
    """
    import os
    import time

    count, size = 20_000, 1024
    stride = size - 1
    total = stride * count + 1
    full = (bytes(range(256)) * (total // 256 + 1))[:total]
    regions = [(index * stride, full[index * stride:index * stride + size]) for index in range(count)]
    started = time.perf_counter()
    memory = Memory(regions)
    if os.environ.get("HEAP_LENS_PERF"):  # opt-in: shared CI runners under coverage are several times slower
        assert time.perf_counter() - started < 30
    assert memory.regions == ((0, total),) and memory.segment_bounds(total // 2) == (0, total)
    for start in range(0, total, MAX_READ):
        length = min(MAX_READ, total - start)
        assert memory.read(start, length) == full[start:start + length]
    with pytest.raises(ParseError, match="disagree at 0x3"):
        Memory([(0, b"ab"), (2, b"cd"), (3, b"xe")])  # the clash is in a region that was already extended


def test_memory_rejects_conflicting_overlap_and_bad_regions():
    with pytest.raises(ParseError, match="disagree"):
        Memory([(0, b"abcd"), (2, b"xx")])
    for regions in ([(0,)], [5], [(0, b"a", 1)], [("0", b"a")], [(-1, b"a")], [(0, "text")], 5, None):
        with pytest.raises(ParseError):
            Memory(regions)  # type: ignore[arg-type]
    with pytest.raises(ParseError, match="64-bit"):
        Memory([(MAX_ADDRESS, b"ab")])
    assert Memory([(MAX_ADDRESS, b"a")]).read(MAX_ADDRESS, 1) == b"a"


def test_memory_region_cap():
    regions = ((index * 2, b"x") for index in range(MAX_REGIONS + 1))
    with pytest.raises(ParseError, match="too many"):
        Memory(regions)


def test_memory_separate_regions_and_lookup():
    memory = Memory([(0x100, b"A" * 16), (0x1000, b"B" * 16)])
    assert memory.regions == ((0x100, 0x110), (0x1000, 0x1010))
    assert memory.read(0x1008, 2) == b"BB"
    assert not memory.contains(0x10F, 2)
    assert memory.region_bounds(0x500) is None


def test_memory_from_bytes_and_as_memory():
    memory = Memory.from_bytes(bytearray(b"xyz"), 0x40)
    assert memory.read(0x41, 2) == b"yz"
    assert as_memory(memory) is memory
    with pytest.raises(ParseError, match="base must be 0"):
        as_memory(memory, 0x10)
    assert as_memory(b"q", 7).read(7, 1) == b"q"
    with pytest.raises(ParseError):
        as_memory("text")
    with pytest.raises(ParseError):
        as_memory(b"x", -1)
    with pytest.raises(ParseError):
        Memory.from_bytes(b"x", True)


@pytest.mark.parametrize("endian", ["little", "big"])
def test_byte_reader(endian):
    blob = bytes(range(1, 17))
    reader = ByteReader(Memory.from_bytes(blob, 0x2000), 8, endian)
    assert reader.u8(0x2000) == 1
    assert reader.u16(0x2000) == int.from_bytes(blob[:2], endian)
    assert reader.u32(0x2004) == int.from_bytes(blob[4:8], endian)
    assert reader.u64(0x2008) == int.from_bytes(blob[8:], endian)
    assert reader.ptr(0x2000) == int.from_bytes(blob[:8], endian)
    assert reader.try_ptr(0x2009) is None
    assert reader.try_ptr("x") is None
    assert reader.try_ptr(0x2008) == reader.u64(0x2008)
    assert reader.read(0x2000, 2) == blob[:2]
    assert reader.contains(0x2000, 16) and not reader.contains(0x2000, 17)
    assert reader.ptr_mask == (1 << 64) - 1
    for width in (3, 0, 16, True):
        with pytest.raises(ParseError):
            reader.uint(0x2000, width)
    with pytest.raises(ParseError):
        reader.u64(0x2009)


def test_byte_reader_validation():
    memory = Memory.from_bytes(b"\x00" * 8)
    assert ByteReader(memory, 4).ptr_mask == 0xFFFFFFFF
    with pytest.raises(ParseError):
        ByteReader(b"\x00" * 8)  # type: ignore[arg-type]
    with pytest.raises(ParseError):
        ByteReader(memory, 6)
    with pytest.raises(ParseError):
        ByteReader(memory, 8, "middle")
