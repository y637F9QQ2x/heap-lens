"""``struct malloc_chunk`` headers: decoding, encoding and sequential heap walks.

A chunk starts with ``mchunk_prev_size`` and ``mchunk_size`` (both
``INTERNAL_SIZE_T``, i.e. pointer sized).  The three low bits of the size
field are flags: ``PREV_INUSE`` (bit 0), ``IS_MMAPPED`` (bit 1) and
``NON_MAIN_ARENA`` (bit 2); the chunk size is ``size_field & ~0x7``.  User
data starts ``2 * SIZE_SZ`` bytes after the chunk address.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import FrozenSet, Iterable, List, Optional, Sequence, Tuple, Union

from .errors import ParseError
from .memory import MAX_ADDRESS, ByteReader, as_memory, check_endian, check_int, check_ptrsize
from .params import (
    FLAG_BITS,
    IS_MMAPPED,
    NON_MAIN_ARENA,
    PREV_INUSE,
    SIZE_BITS,
    HeapParams,
    decode_flags,
    encode_flags,
)
from .progress import as_ticker

__all__ = (
    "DEFAULT_MAX_CHUNKS",
    "MAX_CHUNKS_LIMIT",
    "WALK_END",
    "WALK_FENCEPOST",
    "WALK_INVALID_SIZE",
    "WALK_LIMIT",
    "WALK_MISALIGNED",
    "WALK_OVERFLOW",
    "WALK_STATUSES",
    "WALK_TOP",
    "WALK_TRUNCATED",
    "WALK_UNMAPPED",
    "Chunk",
    "HeapWalk",
    "encode_chunk_header",
    "is_fencepost_pair",
    "is_lone_fencepost",
    "merge_walks",
    "parse_chunk",
    "read_chunk",
    "walk_chunks",
    "walk_heap",
)

DEFAULT_MAX_CHUNKS = 100_000
MAX_CHUNKS_LIMIT = 5_000_000

WALK_TOP = "top"
WALK_END = "end"
WALK_FENCEPOST = "fencepost"
WALK_TRUNCATED = "truncated"
WALK_INVALID_SIZE = "invalid_size"
WALK_MISALIGNED = "misaligned_size"
WALK_OVERFLOW = "overflow"
WALK_LIMIT = "limit"
WALK_UNMAPPED = "unmapped"
WALK_STATUSES = (
    WALK_TOP, WALK_END, WALK_FENCEPOST, WALK_TRUNCATED, WALK_INVALID_SIZE, WALK_MISALIGNED, WALK_OVERFLOW,
    WALK_LIMIT, WALK_UNMAPPED,
)


@dataclass(frozen=True)
class Chunk:
    """A decoded chunk header.

    ``addr`` is the chunk address (``mchunkptr``).  ``user_data_offset`` is
    the position of the user data in the same coordinates as the ``offset``
    the chunk was parsed at, and ``user_data_size`` is ``size - 2 * SIZE_SZ``
    (0 for sizes below the header size): the bytes between the user pointer
    and the next chunk header.
    """

    addr: int
    prev_size: int
    size: int
    flags: FrozenSet[str]
    user_data_offset: int
    user_data_size: int
    raw_size: int = 0
    ptrsize: int = 8

    @property
    def prev_inuse(self) -> bool:
        return bool(self.raw_size & PREV_INUSE)

    @property
    def is_mmapped(self) -> bool:
        return bool(self.raw_size & IS_MMAPPED)

    @property
    def non_main_arena(self) -> bool:
        return bool(self.raw_size & NON_MAIN_ARENA)

    @property
    def flag_bits(self) -> int:
        return self.raw_size & SIZE_BITS

    @property
    def mem(self) -> int:
        """``chunk2mem``: the user pointer malloc returned for this chunk."""
        return self.addr + 2 * self.ptrsize

    @property
    def next_addr(self) -> int:
        """Address of the physically following chunk."""
        return self.addr + self.size

    @property
    def usable_size(self) -> int:
        """``malloc_usable_size`` of the chunk if it is allocated (no memory tagging)."""
        if self.size < 2 * self.ptrsize:
            return 0
        if self.is_mmapped:
            return self.size - 2 * self.ptrsize
        return self.size - self.ptrsize

    def flag_text(self) -> str:
        """Flags in a fixed order, e.g. ``"PREV_INUSE|NON_MAIN_ARENA"``, or ``"none"``."""
        names = [name for name, bit in FLAG_BITS if self.raw_size & bit]
        return "|".join(names) if names else "none"


def read_chunk(reader: ByteReader, addr: int, offset: Optional[int] = None) -> Chunk:
    """Decode the chunk header at absolute address ``addr`` from ``reader``.

    ``offset`` is the coordinate reported back through ``user_data_offset``
    (defaults to ``addr``).
    """
    p = reader.ptrsize
    if not reader.contains(addr, 2 * p):
        raise ParseError(f"truncated chunk header at {addr:#x}: {2 * p} bytes needed")
    prev_size = reader.ptr(addr)
    raw = reader.ptr(addr + p)
    size = raw & ~SIZE_BITS & reader.ptr_mask
    coordinate = addr if offset is None else offset
    return Chunk(
        addr=addr,
        prev_size=prev_size,
        size=size,
        flags=decode_flags(raw),
        user_data_offset=coordinate + 2 * p,
        user_data_size=max(0, size - 2 * p),
        raw_size=raw,
        ptrsize=p,
    )


def parse_chunk(data: object, offset: int, ptrsize: int, *, base: int = 0, endian: str = "little") -> Chunk:
    """Parse the chunk header at ``offset`` of ``data``.

    ``data`` is a bytes-like snapshot whose first byte lives at address
    ``base`` (default 0), or a :class:`~.memory.Memory` (then ``offset`` is an
    absolute address).  The returned chunk's ``addr`` is ``base + offset``.
    Raises :class:`~.errors.ParseError` when fewer than ``2 * ptrsize`` bytes
    are available or an argument is invalid.
    """
    p = check_ptrsize(ptrsize)
    memory = as_memory(data, base)
    offset = check_int("offset", offset)
    addr = base + offset
    if addr > MAX_ADDRESS:
        raise ParseError(f"chunk address {addr:#x} is outside the 64-bit address space")
    return read_chunk(ByteReader(memory, p, endian), addr, offset)


def encode_chunk_header(
    prev_size: int,
    size: int,
    flags: Union[int, Iterable[str]] = (),
    ptrsize: int = 8,
    *,
    endian: str = "little",
) -> bytes:
    """Serialise a chunk header (``prev_size`` and ``size | flags``).

    ``size`` must be a multiple of 8 (its low three bits hold the flags).
    """
    p = check_ptrsize(ptrsize)
    mask = (1 << (8 * p)) - 1
    prev_size = check_int("prev_size", prev_size, 0, mask)
    size = check_int("size", size, 0, mask)
    if size & SIZE_BITS:
        raise ParseError(f"size {size:#x} has flag bits set; pass the flags separately")
    raw = size | encode_flags(flags)
    endian = check_endian(endian)
    return prev_size.to_bytes(p, endian) + raw.to_bytes(p, endian)


@dataclass(frozen=True)
class HeapWalk:
    """Result of walking physically consecutive chunks.

    ``status`` says why the walk ended (one of :data:`WALK_STATUSES`);
    ``stop_addr`` is the address where it ended and ``detail`` a readable
    explanation.  Chunks with an invalid size are included as the last chunk.
    ``fenceposts`` holds the addresses of the glibc fencepost chunks met,
    ``segments`` the ``(start, end)`` address ranges that were walked (more
    than one after :func:`merge_walks`) and ``gaps`` the ``(start, end,
    reason)`` ranges skipped between them.
    """

    chunks: Tuple[Chunk, ...]
    status: str
    stop_addr: int
    detail: str
    fenceposts: FrozenSet[int] = frozenset()
    segments: Tuple[Tuple[int, int], ...] = ()
    gaps: Tuple[Tuple[int, int, str], ...] = ()

    @property
    def ok(self) -> bool:
        return self.status in (WALK_TOP, WALK_END, WALK_FENCEPOST)


def is_fencepost_pair(params: HeapParams, first: Chunk, second: Optional[Chunk]) -> bool:
    """True for the fenceposts glibc writes where a heap region ends.

    ``sysmalloc`` closes a region it cannot extend with a chunk of size
    ``2 * SIZE_SZ`` followed by either a second one (main arena, before a
    non-contiguous ``sbrk`` gap) or a size-0 chunk (thread arena heaps); the
    follower always has ``PREV_INUSE`` set.
    """
    return (
        first.size == params.chunk_hdr_sz
        and second is not None
        and second.addr == first.addr + first.size
        and second.size in (0, params.chunk_hdr_sz)
        and second.prev_inuse
    )


def is_lone_fencepost(params: HeapParams, chunk: Chunk, heap_end: int) -> bool:
    """True for the size-0 ``PREV_INUSE`` header that ends a thread-arena heap on its own.

    When the old top of a thread heap is too small to be freed, ``sysmalloc``
    writes it as an in-use chunk of ``old_size + CHUNK_HDR_SZ`` bytes followed
    directly by the size-0 fencepost, without the ``CHUNK_HDR_SZ`` chunk of a
    fencepost pair.  The size-0 header then sits within ``MALLOC_ALIGNMENT``
    bytes of the heap end.
    """
    if chunk.size != 0 or not chunk.prev_inuse:
        return False
    slack = heap_end - (chunk.addr + params.chunk_hdr_sz)
    return 0 <= slack <= params.align_mask


def walk_heap(
    reader: ByteReader,
    params: HeapParams,
    start: int,
    *,
    end: Optional[int] = None,
    top: Optional[int] = None,
    max_chunks: int = DEFAULT_MAX_CHUNKS,
    base: int = 0,
    progress: object = None,
) -> HeapWalk:
    """Walk chunks from absolute address ``start`` (reader level API).

    The walk stays inside the memory region that contains ``start`` (and
    below ``end`` when given), stops at ``top`` (the arena's top chunk, which
    is included), at a fencepost pair or a lone size-0 fencepost at the heap
    end (included, see :func:`is_fencepost_pair` and
    :func:`is_lone_fencepost`), at unreadable memory, and never follows a size
    below ``MINSIZE`` or one that is not a multiple of ``MALLOC_ALIGNMENT``.
    ``progress`` (a callback or :class:`~.progress.Ticker`) is told how far
    the walk got every few thousand chunks and may cancel it.
    """
    ticker = as_ticker(progress)
    bounds = reader.memory.region_bounds(start)
    if bounds is None:
        return HeapWalk((), WALK_UNMAPPED, start, f"start address {start:#x} is not mapped")
    limit = bounds[1] if end is None else min(end, bounds[1])
    p = params.ptrsize
    chunks = []
    posts = set()
    addr = start

    def done(status: str, stop: int, detail: str) -> HeapWalk:
        return HeapWalk(tuple(chunks), status, stop, detail, frozenset(posts), ((start, limit),))

    while True:
        if len(chunks) >= max_chunks:
            return done(WALK_LIMIT, addr, f"stopped after {max_chunks} chunks (limit)")
        ticker.tick(len(chunks), "chunks walked")
        if top is not None and addr == top:
            if not reader.contains(addr, 2 * p):
                return done(WALK_TRUNCATED, addr, f"top chunk header at {addr:#x} is not readable")
            chunks.append(read_chunk(reader, addr, addr - base))
            return done(WALK_TOP, addr, f"reached the top chunk at {addr:#x}")
        if addr >= limit:
            return done(WALK_END, addr, f"reached the end of the walked range at {addr:#x}")
        if addr + 2 * p > limit:
            return done(WALK_TRUNCATED, addr,
                        f"only {limit - addr} byte(s) left at {addr:#x}; a chunk header needs {2 * p}")
        if not reader.contains(addr, 2 * p):
            return done(WALK_TRUNCATED, addr, f"the chunk header at {addr:#x} is not readable (a hole in memory)")
        chunk = read_chunk(reader, addr, addr - base)
        chunks.append(chunk)
        if chunk.size < params.minsize:
            follower_addr = addr + chunk.size
            follower = None
            if chunk.size == params.chunk_hdr_sz and follower_addr + 2 * p <= limit \
                    and reader.contains(follower_addr, 2 * p):
                follower = read_chunk(reader, follower_addr, follower_addr - base)
            if follower is not None and is_fencepost_pair(params, chunk, follower):
                posts.update((addr, follower_addr))
                if len(chunks) >= max_chunks:
                    return done(WALK_LIMIT, follower_addr, f"stopped after {max_chunks} chunks (limit)")
                chunks.append(follower)
                return done(WALK_FENCEPOST, addr, f"reached the fenceposts at {addr:#x} that close a heap region")
            if is_lone_fencepost(params, chunk, limit):
                posts.add(addr)
                return done(WALK_FENCEPOST, addr, f"reached the fencepost at {addr:#x} that closes the heap")
            return done(WALK_INVALID_SIZE, addr,
                        f"chunk at {addr:#x} has size {chunk.size:#x}, below MINSIZE {params.minsize:#x}")
        nxt = addr + chunk.size
        # Without a known top chunk, a chunk that ends exactly at the end of the range is the
        # top chunk, whose size glibc keeps page-aligned at the end rather than MALLOC_ALIGNMENT
        # aligned (it is 8 mod 16 on i386).
        final = top is None and nxt == limit
        if chunk.size & params.align_mask and not final:
            return done(WALK_MISALIGNED, addr,
                        f"chunk at {addr:#x} has size {chunk.size:#x}, not a multiple of {params.malloc_alignment:#x}")
        if top is not None and addr < top < nxt:
            return done(WALK_OVERFLOW, addr,
                        f"chunk at {addr:#x} (size {chunk.size:#x}) overlaps the top chunk at {top:#x}")
        if nxt > limit:
            return done(WALK_OVERFLOW, addr,
                        f"chunk at {addr:#x} (size {chunk.size:#x}) runs past the end of the walked range at {limit:#x}")
        addr = nxt


def merge_walks(walks: Sequence[HeapWalk], gaps: Sequence[Tuple[int, int, str]] = ()) -> HeapWalk:
    """Join walks of several segments (resumed walks, or the heaps of one arena) into one.

    The status, stop address and detail are those of the last walk; chunks,
    fenceposts, segments and gaps are concatenated in order.
    """
    if not walks:
        raise ParseError("merge_walks needs at least one walk")
    last = walks[-1]
    chunks: List[Chunk] = []
    posts: set = set()
    segments: List[Tuple[int, int]] = []
    all_gaps: List[Tuple[int, int, str]] = []
    for walk in walks:
        chunks.extend(walk.chunks)
        posts.update(walk.fenceposts)
        segments.extend(walk.segments)
        all_gaps.extend(walk.gaps)
    all_gaps.extend(gaps)
    return HeapWalk(tuple(chunks), last.status, last.stop_addr, last.detail, frozenset(posts), tuple(segments),
                    tuple(all_gaps))


def walk_chunks(
    data: object,
    offset: int,
    ptrsize: int,
    *,
    base: int = 0,
    endian: str = "little",
    malloc_alignment: Optional[int] = None,
    end: Optional[int] = None,
    top: Optional[int] = None,
    max_chunks: int = DEFAULT_MAX_CHUNKS,
) -> HeapWalk:
    """Walk physically consecutive chunks starting at ``offset`` of ``data``.

    ``end`` and ``top`` are absolute addresses (``top`` is the arena's top
    chunk; the walk stops there and includes it).  See :func:`walk_heap`.
    """
    params = HeapParams(ptrsize=ptrsize, endian=endian, malloc_alignment=malloc_alignment)  # type: ignore[arg-type]
    memory = as_memory(data, base)
    offset = check_int("offset", offset)
    start = base + offset
    if start > MAX_ADDRESS:
        raise ParseError(f"start address {start:#x} is outside the 64-bit address space")
    end = None if end is None else check_int("end", end)
    top = None if top is None else check_int("top", top)
    max_chunks = check_int("max_chunks", max_chunks, 1, MAX_CHUNKS_LIMIT)
    reader = ByteReader(memory, params.ptrsize, params.endian)
    return walk_heap(reader, params, start, end=end, top=top, max_chunks=max_chunks, base=base)
