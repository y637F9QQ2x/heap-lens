"""A detailed look at one chunk: header, links, the bins its size maps to and warnings.

:func:`inspect_chunk` is what "Show Chunk" displays.  It reads the header and
the first four pointers of the user data (``fd``, ``bk``, ``fd_nextsize``,
``bk_nextsize``; for a tcache chunk ``next`` and ``key``), reveals
safe-linked links, reads the following chunk's ``PREV_INUSE`` to tell
whether this chunk is free, and warns about implausible headers.  When the
address looks like a user pointer (``malloc``'s return value) rather than a
chunk header, it says so, or decodes ``addr - 2 * SIZE_SZ`` when asked to.

Everything version dependent comes from the :class:`~.params.HeapParams`
passed in (glibc version, ``MALLOC_ALIGNMENT``): the bins the size maps to,
the alignment warnings, whether links are safe-linked and how an mmapped
chunk's mapping is computed (``mmap_set_chunk`` from glibc 2.43).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

from .chunk import Chunk, read_chunk
from .errors import ParseError
from .memory import ByteReader, check_int
from .params import NSMALLBINS, HeapParams, check_page_size, format_size_range
from .safe_linking import reveal_ptr

__all__ = ("ChunkView", "header_problems", "inspect_chunk")


@dataclass(frozen=True)
class ChunkView:
    """Everything :func:`inspect_chunk` found about one chunk.

    ``requested`` is the address the user selected and ``chunk.addr`` the
    header that was decoded (``requested - 2 * SIZE_SZ`` for a user pointer).
    Link fields are ``None`` when unreadable; ``*_revealed`` hold the
    safe-linking decoded values.  ``free`` is ``True``/``False`` from the next
    chunk's ``PREV_INUSE`` and ``None`` when that header is unreadable.
    ``bins`` lists ``(label, size class)`` of the bins the size maps to
    (none for an mmapped chunk: free() unmaps it instead).  For an mmapped chunk ``mmap_base``/``mmap_size`` are the mapping
    ``munmap_chunk()`` would release and ``munmap_ok`` whether both are page
    aligned.  ``safe_linking`` is the linking mode used to reveal ``fd`` and
    ``layout_source`` says where the glibc version and alignment came from.
    """

    requested: int
    as_user_pointer: bool
    chunk: Chunk
    fd: Optional[int]
    bk: Optional[int]
    fd_nextsize: Optional[int]
    bk_nextsize: Optional[int]
    fd_revealed: Optional[int]
    next_chunk: Optional[Chunk]
    free: Optional[bool]
    bins: Tuple[Tuple[str, str], ...]
    warnings: Tuple[str, ...]
    suggestion: Optional[str]
    munmap_ok: Optional[bool]
    tcache_key: Optional[int]
    key_matches: Optional[bool]
    page_size: int
    usable_size: int = 0
    mmap_base: Optional[int] = None
    mmap_size: Optional[int] = None
    mmap_huge_page: bool = False
    safe_linking: bool = False
    layout_source: str = ""


def header_problems(reader: ByteReader, params: HeapParams, addr: int) -> List[str]:
    """Reasons why the bytes at ``addr`` do not look like a chunk header (empty when plausible)."""
    p = params.ptrsize
    if not reader.contains(addr, 2 * p):
        return [f"the header at {addr:#x} is not readable"]
    chunk = read_chunk(reader, addr)
    problems = []
    if chunk.size < params.minsize:
        problems.append(f"size {chunk.size:#x} is below MINSIZE {params.minsize:#x}")
    elif chunk.size & params.align_mask and not chunk.is_mmapped:
        problems.append(f"size {chunk.size:#x} is not a multiple of MALLOC_ALIGNMENT {params.malloc_alignment:#x}")
    if params.misaligned_chunk(addr):
        problems.append(f"the user pointer {chunk.mem:#x} is not {params.malloc_alignment}-byte aligned")
    if not problems and not chunk.is_mmapped and not reader.contains(chunk.next_addr, 2 * p):
        problems.append(f"the next chunk header at {chunk.next_addr:#x} is not readable")
    return problems


def _bins(params: HeapParams, size: int, nbins: Optional[int]) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    tidx = params.tcache_index(size, nbins) if params.has_tcache else None
    if tidx is not None:
        lo, hi = params.tcache_size_range(tidx)
        out.append((f"tcache[{tidx}]", format_size_range(lo, hi)))
    if params.has_fastbins and params.minsize <= size <= params.request2size(params.max_fast_size):
        index = params.fastbin_index(size)
        if 0 <= index < params.nfastbins:
            out.append((f"fastbin[{index}]", format_size_range(size, size)))
    if size >= params.minsize:
        index = params.bin_index(size)
        lo, hi = params.bin_size_range(index)
        label = f"smallbin[{index}]" if index < NSMALLBINS else f"largebin[{index}]"
        out.append((label, format_size_range(lo, hi)))
    return out


def inspect_chunk(
    reader: ByteReader,
    params: HeapParams,
    addr: int,
    *,
    user_pointer: bool = False,
    safe_linking: Optional[bool] = None,
    tcache_key: Optional[int] = None,
    tcache_bins: Optional[int] = None,
    page_size: int = 4096,
    layout_source: str = "",
) -> ChunkView:
    """Decode the chunk at ``addr`` (or, with ``user_pointer``, the chunk whose user pointer is ``addr``).

    ``safe_linking`` ``None`` reveals links according to the glibc version.
    ``tcache_key`` (the ``tcache_key`` or ``tcache_perthread_struct`` address
    seen in an analysis) is compared with the chunk's ``key`` field.
    ``layout_source`` (free text) is shown next to the layout ``params``
    describe.  Raises :class:`~.errors.ParseError` when no header can be read.
    """
    p = params.ptrsize
    addr = check_int("address", addr, 0, params.ptr_mask)
    page_size = check_page_size(page_size)
    header = addr - 2 * p if user_pointer else addr
    if header < 0:
        raise ParseError(f"{addr:#x} cannot be a user pointer: the header would start below address 0")
    if not reader.contains(header, 2 * p):
        raise ParseError(f"truncated chunk header at {header:#x}: {2 * p} bytes needed")
    chunk = read_chunk(reader, header)
    warnings = header_problems(reader, params, header)
    suggestion = None
    if warnings and not user_pointer and addr >= 2 * p and not header_problems(reader, params, addr - 2 * p):
        suggestion = (f"{addr:#x} looks like a user pointer (a value malloc() returned): the chunk header is at "
                      f"{addr - 2 * p:#x}; use 'Show Chunk for User Pointer Here'")
    mem = chunk.mem
    fd, bk = reader.try_ptr(mem), reader.try_ptr(mem + p)
    large = not params.in_smallbin_range(chunk.size)
    fdn = reader.try_ptr(mem + 2 * p) if large else None
    bkn = reader.try_ptr(mem + 3 * p) if large else None
    protect = params.safe_linking if safe_linking is None else safe_linking
    revealed = reveal_ptr(mem, fd, ptrsize=p) if fd is not None and protect else None
    next_chunk = None
    free: Optional[bool] = None
    if not chunk.is_mmapped and chunk.size and reader.contains(chunk.next_addr, 2 * p):
        next_chunk = read_chunk(reader, chunk.next_addr)
        free = not next_chunk.prev_inuse
    munmap_ok = None
    mmap_base = mmap_size = None
    huge = False
    usable = chunk.usable_size
    if chunk.is_mmapped:
        # munmap_chunk(): (mmap_base (p) | mmap_size (p)) & (pagesize - 1) must be 0
        # and the page offset of chunk2mem (p) must be a power of two (or 0)
        mmap_base = chunk.addr - params.mmap_base_offset(chunk.prev_size)
        mmap_size = params.mmap_size(chunk.prev_size, chunk.size)
        huge = params.mmap_is_hp(chunk.prev_size)
        usable = params.mmapped_usable_size(chunk.size) if chunk.size >= 2 * p else 0
        mapping_ok = mmap_base >= 0 and ((mmap_base | mmap_size) & (page_size - 1)) == 0
        mem_offset = chunk.mem & (page_size - 1)
        mem_ok = (mem_offset & (mem_offset - 1)) == 0
        munmap_ok = mapping_ok and mem_ok
        if not mapping_ok:
            warnings.append(f"IS_MMAPPED is set but the mapping it implies (start {mmap_base:#x}, length "
                            f"{mmap_size:#x}) is not page aligned; free() aborts with 'munmap_chunk(): invalid "
                            f"pointer'")
        elif not mem_ok:
            warnings.append(f"IS_MMAPPED is set but the user pointer's page offset {mem_offset:#x} is not a "
                            f"power of two; free() aborts with 'munmap_chunk(): invalid pointer'")
    key_matches = None
    if tcache_key is not None and bk is not None:
        key_matches = bk == tcache_key
    return ChunkView(
        requested=addr,
        as_user_pointer=user_pointer,
        chunk=chunk,
        fd=fd,
        bk=bk,
        fd_nextsize=fdn,
        bk_nextsize=bkn,
        fd_revealed=revealed,
        next_chunk=next_chunk,
        free=free,
        bins=() if chunk.is_mmapped else tuple(_bins(params, chunk.size, tcache_bins)),
        warnings=tuple(warnings),
        suggestion=suggestion,
        munmap_ok=munmap_ok,
        tcache_key=tcache_key,
        key_matches=key_matches,
        page_size=page_size,
        usable_size=usable,
        mmap_base=mmap_base,
        mmap_size=mmap_size,
        mmap_huge_page=huge,
        safe_linking=bool(protect),
        layout_source=layout_source if isinstance(layout_source, str) else "",
    )
