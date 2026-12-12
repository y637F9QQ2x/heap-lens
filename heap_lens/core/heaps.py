"""Thread-arena heaps: ``heap_info`` headers and the heaps an arena owns.

A non-main arena gets its memory from ``new_heap()``: mappings of up to
``HEAP_MAX_SIZE`` bytes aligned to ``HEAP_MAX_SIZE``.  Each starts with a
``heap_info`` header of pointer-sized fields, in the order glibc's public
``malloc/arena.c`` documents:

* ``ar_ptr``: the arena (``malloc_state``) the heap belongs to;
* ``prev``: the ``heap_info`` of the heap the arena used before this one (0 for the first);
* ``size``: how many bytes of the mapping are in use;
* ``mprotect_size``: how many bytes have been made readable and writable;
* ``pagesize`` (glibc 2.35+): the page size the arena was set up with;

followed by padding that aligns the first chunk's user pointer to
``MALLOC_ALIGNMENT``.

``heap_for_ptr(p)`` is ``p & ~(HEAP_MAX_SIZE - 1)``.  The arena's first heap
holds the ``malloc_state`` right after its ``heap_info`` and the first chunk
after that (aligned like glibc does); later heaps start their first chunk
right after the ``heap_info``.  The newest heap holds the top chunk and the
``prev`` links lead back to the first one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

from .arena import layout_for
from .errors import ParseError
from .memory import ByteReader, check_endian, check_int
from .params import HeapParams

__all__ = (
    "DEFAULT_MAX_HEAPS",
    "HeapInfo",
    "HeapRegion",
    "arena_heaps",
    "encode_heap_info",
    "heap_for_ptr",
    "read_heap_info",
    "thread_first_chunk",
)

DEFAULT_MAX_HEAPS = 4096


@dataclass(frozen=True)
class HeapInfo:
    """A decoded ``heap_info``; ``pagesize`` is ``None`` before glibc 2.35."""

    addr: int
    ar_ptr: int
    prev: int
    size: int
    mprotect_size: int
    pagesize: Optional[int]
    struct_size: int

    @property
    def end(self) -> int:
        """End of the usable part of this heap (``addr + size``)."""
        return self.addr + self.size


@dataclass(frozen=True)
class HeapRegion:
    """A range of chunks to walk: ``[start, end)`` with an optional ``heap_info``.

    ``source`` says how the region was found (for the report).
    """

    start: int
    end: Optional[int]
    heap_info: Optional[HeapInfo] = None
    source: str = ""


def heap_for_ptr(addr: int, heap_max_size: int) -> int:
    """``heap_for_ptr``: the ``heap_info`` address of the thread heap that contains ``addr``."""
    addr = check_int("address", addr)
    size = check_int("heap_max_size", heap_max_size, 4096, 1 << 62)
    if size & (size - 1):
        raise ParseError(f"heap_max_size must be a power of two, got {size:#x}")
    return addr & ~(size - 1)


def read_heap_info(reader: ByteReader, params: HeapParams, addr: int) -> HeapInfo:
    """Decode the ``heap_info`` at ``addr``; ``ParseError`` when it is not readable."""
    size = params.heap_info_size
    if not reader.contains(addr, size):
        raise ParseError(f"truncated heap_info at {addr:#x}: {size:#x} bytes needed")
    p = params.ptrsize
    return HeapInfo(
        addr=addr,
        ar_ptr=reader.ptr(addr),
        prev=reader.ptr(addr + p),
        size=reader.ptr(addr + 2 * p),
        mprotect_size=reader.ptr(addr + 3 * p),
        pagesize=reader.ptr(addr + 4 * p) if params.heap_info_has_pagesize else None,
        struct_size=size,
    )


def encode_heap_info(info: HeapInfo, params: HeapParams, *, endian: Optional[str] = None) -> bytes:
    """Serialise ``info`` (inverse of :func:`read_heap_info`, pad bytes zero)."""
    if not isinstance(info, HeapInfo):
        raise ParseError(f"expected a HeapInfo, not {type(info).__name__}")
    order = check_endian(params.endian if endian is None else endian)
    p = params.ptrsize
    values = [info.ar_ptr, info.prev, info.size, info.mprotect_size]
    if params.heap_info_has_pagesize:
        values.append(info.pagesize or 0)
    out = b"".join(check_int("heap_info field", value, 0, params.ptr_mask).to_bytes(p, order) for value in values)
    return out + bytes(params.heap_info_size - len(out))


def thread_first_chunk(params: HeapParams, arena_addr: int) -> int:
    """First chunk of the heap that holds the arena at ``arena_addr`` (``_int_new_arena``)."""
    return params.first_chunk_at(arena_addr + layout_for(params).size)


def _problems(info: HeapInfo, params: HeapParams, heap_max_size: int, arena: int) -> List[str]:
    problems = []
    if info.ar_ptr != arena:
        problems.append(f"ar_ptr is {info.ar_ptr:#x}, not the arena {arena:#x}")
    if not info.struct_size < info.size <= heap_max_size:
        problems.append(f"size {info.size:#x} is outside {info.struct_size:#x}..{heap_max_size:#x}")
    if info.mprotect_size < info.size or info.mprotect_size > heap_max_size:
        problems.append(f"mprotect_size {info.mprotect_size:#x} is below size {info.size:#x} or above "
                        f"HEAP_MAX_SIZE {heap_max_size:#x}")
    # pagesize 0 is what a pre-2.35 heap_info has in that slot (pad bytes) on 32-bit targets, where
    # both layouts have the same size; only a non-zero bogus value is evidence of corruption.
    if info.pagesize and (info.pagesize < 4096 or info.pagesize & (info.pagesize - 1)):
        problems.append(f"pagesize {info.pagesize:#x} is not a power of two of at least 4 KiB")
    return problems


def arena_heaps(
    reader: ByteReader,
    params: HeapParams,
    arena_addr: int,
    top: int,
    heap_max_size: int,
    *,
    max_heaps: int = DEFAULT_MAX_HEAPS,
) -> Tuple[List[HeapRegion], List[Tuple[str, int, str]]]:
    """Heaps of the thread arena at ``arena_addr``, oldest first.

    Starts at the heap that holds ``top`` and follows ``heap_info.prev``.
    Returns the regions to walk and ``(kind, addr, detail)`` problems
    (``heap_info_unreadable``, ``heap_info_mismatch``, ``heap_info_cycle``).
    A heap whose ``heap_info`` is implausible is still walked when readable,
    so that the corruption itself can be inspected.
    """
    problems: List[Tuple[str, int, str]] = []
    regions: List[HeapRegion] = []
    seen = set()
    current = heap_for_ptr(top, heap_max_size)
    if not current:
        problems.append(("heap_info_unreadable", top, f"the top chunk {top:#x} is not inside a thread heap"))
    while current:
        if len(regions) >= max_heaps:
            problems.append(("heap_info_cycle", current, f"stopped after {max_heaps} heaps of the arena"))
            break
        if current in seen:
            problems.append(("heap_info_cycle", current, f"heap_info.prev loops back to {current:#x}"))
            break
        seen.add(current)
        try:
            info = read_heap_info(reader, params, current)
        except ParseError as exc:
            problems.append(("heap_info_unreadable", current, str(exc)))
            break
        bad = _problems(info, params, heap_max_size, arena_addr)
        if bad:
            problems.append(("heap_info_mismatch", current, f"heap_info at {current:#x}: " + "; ".join(bad)))
        first_heap = current + info.struct_size == arena_addr
        if first_heap:
            start = thread_first_chunk(params, arena_addr)
            source = f"first heap of the arena (heap_info at {current:#x}, after the malloc_state)"
        else:
            start = current + info.struct_size
            source = f"heap_info at {current:#x}"
        end = info.end if info.struct_size < info.size <= heap_max_size else None
        regions.append(HeapRegion(start, end, info, source))
        if first_heap:
            break
        if info.prev and heap_for_ptr(info.prev, heap_max_size) != info.prev:
            problems.append(("heap_info_mismatch", current,
                             f"heap_info at {current:#x}: prev {info.prev:#x} is not HEAP_MAX_SIZE aligned"))
            break
        current = info.prev
    regions.reverse()
    return regions, problems
