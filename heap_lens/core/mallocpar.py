"""``struct malloc_par`` (the global ``mp_``): tunables, statistics and ``sbrk_base``.

The fields change between glibc versions (compared with the public
``malloc/malloc.c`` of 2.23 to 2.44).  In order, as this module lays them
out (``SIZE_SZ`` is the pointer size, ``int`` four bytes):

* ``trim_threshold``, ``top_pad``, ``mmap_threshold``, ``arena_test``, ``arena_max`` (``SIZE_SZ`` each);
* ``thp_mode`` (an ``int``-sized enum, 2.43+);
* ``thp_pagesize`` and ``hp_pagesize`` (``SIZE_SZ``) and ``hp_flags`` (``int``), 2.35+;
* ``n_mmaps``, ``n_mmaps_max``, ``max_n_mmaps``, ``no_dyn_threshold`` (``int`` each);
* ``mmapped_mem``, ``max_mmapped_mem`` and, before 2.24, ``max_total_mem`` (``SIZE_SZ``);
* ``sbrk_base`` (a pointer);
* 2.26+: ``tcache_bins`` (called ``tcache_small_bins`` from 2.42), ``tcache_max_bytes``,
  ``tcache_count`` and, up to 2.43, ``tcache_unsorted_limit`` (``SIZE_SZ`` each).

``sbrk_base`` is where the main arena's heap starts, ``tcache_count`` the
largest number of entries a tcache bin holds.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .errors import ParseError
from .memory import ByteReader, check_endian, check_int
from .params import TCACHE_COUNT_LIMIT, HeapParams

__all__ = ("MallocPar", "encode_malloc_par", "malloc_par_layout", "read_malloc_par")


def _align(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def malloc_par_layout(params: HeapParams) -> Tuple[Dict[str, Tuple[int, int]], int]:
    """``{field: (offset, width)}`` and ``sizeof(struct malloc_par)`` for ``params``."""
    p = params.ptrsize
    version = params.glibc_version
    fields: Dict[str, Tuple[int, int]] = {}
    offset = 0

    def add(name: str, width: int) -> None:
        nonlocal offset
        offset = _align(offset, width)
        fields[name] = (offset, width)
        offset += width

    for name in ("trim_threshold", "top_pad", "mmap_threshold", "arena_test", "arena_max"):
        add(name, p)
    if version >= (2, 43):
        add("thp_mode", 4)
    if version >= (2, 35):
        add("thp_pagesize", p)
        add("hp_pagesize", p)
        add("hp_flags", 4)
    for name in ("n_mmaps", "n_mmaps_max", "max_n_mmaps", "no_dyn_threshold"):
        add(name, 4)
    add("mmapped_mem", p)
    add("max_mmapped_mem", p)
    if version < (2, 24):
        add("max_total_mem", p)
    add("sbrk_base", p)
    if version >= (2, 26):
        add("tcache_bins", p)
        add("tcache_max_bytes", p)
        add("tcache_count", p)
        if version < (2, 44):
            add("tcache_unsorted_limit", p)
    return fields, _align(offset, p)


@dataclass(frozen=True)
class MallocPar:
    """A decoded ``malloc_par``; fields missing in the selected version are ``None``."""

    addr: int
    values: Dict[str, int]
    size: int

    def get(self, name: str) -> Optional[int]:
        return self.values.get(name)

    @property
    def sbrk_base(self) -> int:
        return self.values["sbrk_base"]

    @property
    def tcache_count(self) -> Optional[int]:
        return self.values.get("tcache_count")

    @property
    def tcache_bins(self) -> Optional[int]:
        """``mp_.tcache_bins`` (``tcache_small_bins`` from glibc 2.42)."""
        return self.values.get("tcache_bins")

    def problems(self, params: HeapParams) -> List[str]:
        """Reasons why these values do not look like a live ``mp_`` (empty when plausible)."""
        out = []
        count = self.tcache_count
        if count is not None and count > TCACHE_COUNT_LIMIT:
            out.append(f"tcache_count {count:#x} is above the limit {TCACHE_COUNT_LIMIT}")
        bins = self.tcache_bins
        # glibc starts tcache_bins at TCACHE_MAX_BINS and the tcache_max tunable never sets it below 1, so 0
        # (or more bins than the struct has) means these bytes were read with another version's layout
        if bins is not None and not 1 <= bins <= params.tcache_nbins:
            out.append(f"tcache_bins {bins} is outside 1..{params.tcache_nbins}")
        if self.values["n_mmaps"] > self.values["max_n_mmaps"]:
            out.append(f"n_mmaps {self.values['n_mmaps']} is above max_n_mmaps {self.values['max_n_mmaps']}")
        if self.values["mmapped_mem"] > self.values["max_mmapped_mem"]:
            out.append("mmapped_mem is above max_mmapped_mem")
        return out


def read_malloc_par(reader: ByteReader, params: HeapParams, addr: int) -> MallocPar:
    """Decode the ``malloc_par`` at ``addr``; ``ParseError`` when it is not readable."""
    fields, size = malloc_par_layout(params)
    if not reader.contains(addr, size):
        raise ParseError(f"truncated malloc_par at {addr:#x}: {size:#x} bytes needed")
    values = {name: reader.uint(addr + offset, width) for name, (offset, width) in fields.items()}
    return MallocPar(addr=addr, values=values, size=size)


def encode_malloc_par(values: Dict[str, int], params: HeapParams, *, endian: Optional[str] = None) -> bytes:
    """Serialise ``values`` with the layout of ``params`` (missing fields are 0)."""
    fields, size = malloc_par_layout(params)
    order = check_endian(params.endian if endian is None else endian)
    unknown = set(values) - set(fields)
    if unknown:
        raise ParseError(f"unknown malloc_par field(s) for this version: {sorted(unknown)}")
    buf = bytearray(size)
    for name, (offset, width) in fields.items():
        value = check_int(name, values.get(name, 0), 0, (1 << (8 * width)) - 1)
        buf[offset:offset + width] = value.to_bytes(width, order)
    return bytes(buf)
