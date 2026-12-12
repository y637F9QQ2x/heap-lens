"""``struct malloc_state`` (an arena such as ``main_arena``).

The field order is the one documented by glibc's public ``malloc/malloc.c``;
in this module's words:

======================  ==========================================  ===============
field                   contents                                    glibc versions
======================  ==========================================  ===============
``mutex``               the arena lock (a 4-byte int)               all
``flags``               ``NONCONTIGUOUS_BIT``, ``FASTCHUNKS_BIT``   all
``have_fastchunks``     4-byte flag: a fastbin may hold chunks      2.27 to 2.42
``fastbinsY``           ``NFASTBINS`` fastbin heads                 before 2.43
``top``                 the top chunk                               all
``last_remainder``      the last split remainder                    all
``bins``                ``fd``/``bk`` of bins 1..127 (254 pointers)  all
``binmap``              four 32-bit words, one bit per bin          all
``next``, ``next_free`` the arena ring and the free-arena list      all
``attached_threads``    threads using the arena (``SIZE_SZ``)       2.23+
``system_mem``          bytes obtained from the system              all
``max_system_mem``      the largest ``system_mem`` so far           all
======================  ==========================================  ===============

Offsets are computed with C alignment rules for 32- and 64-bit targets.
``NFASTBINS`` depends on ``MALLOC_ALIGNMENT`` (10 normally, 11 on i386 with
glibc 2.26+, where ``MALLOC_ALIGNMENT`` is 16) and is 0 from glibc 2.43.

Because a wrong glibc version or ``MALLOC_ALIGNMENT`` silently shifts every
field, :func:`check_layout` scores the candidate layouts against the data: in
the right layout every empty bin's ``fd`` and ``bk`` point at that bin's own
``bin_at`` header.  :func:`arena_ring` follows the ``next`` ring of arenas.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import List, Optional, Tuple

from .errors import ParseError
from .memory import MAX_ADDRESS, ByteReader, Memory, as_memory, check_endian, check_int
from .params import BINMAPSIZE, NBINS, NUM_BIN_SLOTS, HeapParams, format_glibc_version

__all__ = (
    "FASTCHUNKS_BIT",
    "LAYOUT_GROUPS",
    "NONCONTIGUOUS_BIT",
    "RING_CYCLE",
    "RING_LIMIT",
    "RING_NULL",
    "RING_OK",
    "RING_UNREADABLE",
    "Arena",
    "ArenaLayout",
    "LayoutCheck",
    "arena_layout",
    "arena_ring",
    "check_layout",
    "encode_malloc_state",
    "initial_arena",
    "layout_for",
    "parse_malloc_state",
    "read_arena",
)

FASTCHUNKS_BIT = 0x1  # glibc < 2.27 only (inverted meaning: set = no fast chunks)
NONCONTIGUOUS_BIT = 0x2

LAYOUT_GROUPS: Tuple[Tuple[Tuple[int, int], Tuple[int, int], str], ...] = (
    ((2, 0), (2, 22), "without attached_threads"),
    ((2, 23), (2, 26), "with attached_threads, without have_fastchunks"),
    ((2, 27), (2, 42), "with have_fastchunks"),
    ((2, 43), (2, 999), "without fastbins"),
)
"""glibc version ranges that share one ``malloc_state`` layout."""

RING_OK = "ok"
RING_NULL = "null"
RING_UNREADABLE = "unreadable"
RING_CYCLE = "cycle"
RING_LIMIT = "limit"


def _align(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


@dataclass(frozen=True)
class ArenaLayout:
    """Byte offsets of the ``malloc_state`` fields for one target."""

    ptrsize: int
    nfastbins: int
    mutex: int
    flags: int
    have_fastchunks: Optional[int]
    fastbins: int
    top: int
    last_remainder: int
    bins: int
    binmap: int
    next: int
    next_free: int
    attached_threads: Optional[int]
    system_mem: int
    max_system_mem: int
    size: int


def layout_for(params: HeapParams) -> ArenaLayout:
    """``malloc_state`` layout for ``params``."""
    p = params.ptrsize
    offset = 0
    mutex = offset
    offset += 4
    flags = offset
    offset += 4
    have_fastchunks: Optional[int] = None
    if params.has_have_fastchunks:
        have_fastchunks = offset
        offset += 4
    offset = _align(offset, p)
    fastbins = offset
    nfastbins = params.nfastbins
    offset += nfastbins * p
    top = offset
    offset += p
    last_remainder = offset
    offset += p
    bins = offset
    offset += NUM_BIN_SLOTS * p
    binmap = offset
    offset += BINMAPSIZE * 4
    offset = _align(offset, p)
    nxt = offset
    offset += p
    next_free = offset
    offset += p
    attached_threads: Optional[int] = None
    if params.has_attached_threads:
        attached_threads = offset
        offset += p
    system_mem = offset
    offset += p
    max_system_mem = offset
    offset += p
    return ArenaLayout(
        ptrsize=p,
        nfastbins=nfastbins,
        mutex=mutex,
        flags=flags,
        have_fastchunks=have_fastchunks,
        fastbins=fastbins,
        top=top,
        last_remainder=last_remainder,
        bins=bins,
        binmap=binmap,
        next=nxt,
        next_free=next_free,
        attached_threads=attached_threads,
        system_mem=system_mem,
        max_system_mem=max_system_mem,
        size=_align(offset, p),
    )


def arena_layout(ptrsize: int, *, glibc_version: object = None, malloc_alignment: Optional[int] = None) -> ArenaLayout:
    """``malloc_state`` layout for a pointer size, glibc version and ``MALLOC_ALIGNMENT``."""
    return layout_for(HeapParams(ptrsize=ptrsize, glibc_version=glibc_version, malloc_alignment=malloc_alignment))  # type: ignore[arg-type]


@dataclass(frozen=True)
class Arena:
    """A decoded ``malloc_state``.

    ``fastbins`` holds the ``fastbinsY`` heads, ``bins`` the 254 raw
    ``fd``/``bk`` slots of bins 1..127 and ``binmap`` the four 32-bit
    words.  Fields that do not exist in the selected glibc version are
    ``None``.  ``addr`` is the arena address and ``layout`` the layout it was
    decoded with (needed for :meth:`bin_header` and encoding).
    """

    mutex: int
    flags: int
    fastbins: List[int] = field(hash=False)
    top: int
    last_remainder: int
    bins: List[int] = field(hash=False)
    binmap: List[int] = field(hash=False)
    next: int
    system_mem: int
    addr: int = 0
    have_fastchunks: Optional[int] = None
    next_free: int = 0
    attached_threads: Optional[int] = None
    max_system_mem: int = 0
    layout: Optional[ArenaLayout] = None

    def _layout(self) -> ArenaLayout:
        if self.layout is None:
            raise ParseError("arena has no layout; decode it with parse_malloc_state or build it with initial_arena")
        return self.layout

    @staticmethod
    def _check_bin(index: object) -> int:
        return check_int("bin index", index, 1, NBINS - 1)

    def bin_header(self, index: int) -> int:
        """``bin_at(av, index)``: address of bin ``index``'s pseudo chunk.

        The bin's ``fd`` is stored at ``bin_header + 2 * SIZE_SZ`` and its
        ``bk`` right after it, exactly like a chunk's.
        """
        index = self._check_bin(index)
        layout = self._layout()
        return self.addr + layout.bins + (index - 1) * 2 * layout.ptrsize - 2 * layout.ptrsize

    def bin_fd(self, index: int) -> int:
        return self.bins[(self._check_bin(index) - 1) * 2]

    def bin_bk(self, index: int) -> int:
        return self.bins[(self._check_bin(index) - 1) * 2 + 1]

    def bin_is_empty(self, index: int) -> bool:
        """True when both links of bin ``index`` point back at its header."""
        header = self.bin_header(index)
        return self.bin_fd(index) == header and self.bin_bk(index) == header

    @property
    def unsorted_header(self) -> int:
        """``unsorted_chunks(av)``, the classic ``main_arena + 0x60`` on x86-64 glibc 2.27+."""
        return self.bin_header(1)

    def binmap_bit(self, index: int) -> bool:
        index = check_int("bin index", index, 0, NBINS - 1)
        return bool((self.binmap[index >> 5] >> (index & 31)) & 1)

    @property
    def contiguous(self) -> bool:
        return not self.flags & NONCONTIGUOUS_BIT

    def self_linked_count(self) -> int:
        """Number of bins (1..127) whose ``fd`` and ``bk`` both point at their own header."""
        return sum(1 for index in range(1, NBINS) if self.bin_is_empty(index))

    @property
    def fastchunks_flagged(self) -> Optional[bool]:
        """Whether the arena says it holds fast chunks.

        ``have_fastchunks`` from glibc 2.27, a clear ``FASTCHUNKS_BIT`` before;
        ``None`` for layouts without fastbins.
        """
        if self.layout is None or self.layout.nfastbins == 0:
            return None
        if self.have_fastchunks is not None:
            return bool(self.have_fastchunks)
        return not self.flags & FASTCHUNKS_BIT

    @property
    def is_initialized(self) -> bool:
        """False for an arena that ``malloc_init_state`` has not run on yet (all bins NULL)."""
        return not (self.top == 0 and not any(self.bins))

    def with_bin(self, index: int, fd: int, bk: int) -> "Arena":
        """Copy with bin ``index``'s ``fd``/``bk`` replaced."""
        slot = (self._check_bin(index) - 1) * 2
        bins = list(self.bins)
        bins[slot] = fd
        bins[slot + 1] = bk
        return replace(self, bins=bins)

    def with_fastbin(self, index: int, head: int) -> "Arena":
        """Copy with fastbin ``index``'s head replaced."""
        index = check_int("fastbin index", index, 0, len(self.fastbins) - 1)
        fastbins = list(self.fastbins)
        fastbins[index] = head
        return replace(self, fastbins=fastbins)


def read_arena(reader: ByteReader, params: HeapParams, addr: int) -> Arena:
    """Decode the ``malloc_state`` at absolute address ``addr`` (reader level API)."""
    layout = layout_for(params)
    if not reader.contains(addr, layout.size):
        raise ParseError(f"truncated malloc_state at {addr:#x}: {layout.size:#x} bytes needed")
    blob = reader.read(addr, layout.size)
    local = ByteReader(Memory.from_bytes(blob, 0), params.ptrsize, params.endian)
    p = params.ptrsize
    return Arena(
        mutex=local.u32(layout.mutex),
        flags=local.u32(layout.flags),
        fastbins=[local.ptr(layout.fastbins + i * p) for i in range(layout.nfastbins)],
        top=local.ptr(layout.top),
        last_remainder=local.ptr(layout.last_remainder),
        bins=[local.ptr(layout.bins + i * p) for i in range(NUM_BIN_SLOTS)],
        binmap=[local.u32(layout.binmap + 4 * i) for i in range(BINMAPSIZE)],
        next=local.ptr(layout.next),
        system_mem=local.ptr(layout.system_mem),
        addr=addr,
        have_fastchunks=None if layout.have_fastchunks is None else local.u32(layout.have_fastchunks),
        next_free=local.ptr(layout.next_free),
        attached_threads=None if layout.attached_threads is None else local.ptr(layout.attached_threads),
        max_system_mem=local.ptr(layout.max_system_mem),
        layout=layout,
    )


def parse_malloc_state(
    data: object,
    offset: int,
    ptrsize: int,
    *,
    base: int = 0,
    endian: str = "little",
    glibc_version: object = None,
    malloc_alignment: Optional[int] = None,
) -> Arena:
    """Parse a ``malloc_state`` at ``offset`` of ``data``.

    ``data`` is a bytes-like snapshot mapped at ``base`` or a
    :class:`~.memory.Memory`.  ``glibc_version`` (default 2.35) selects the
    layout, ``malloc_alignment`` (default ``2 * ptrsize``) the number of
    fastbins.  Raises :class:`~.errors.ParseError` on truncated input.
    """
    params = HeapParams(ptrsize=ptrsize, endian=endian, glibc_version=glibc_version,  # type: ignore[arg-type]
                        malloc_alignment=malloc_alignment)  # type: ignore[arg-type]
    memory = as_memory(data, base)
    offset = check_int("offset", offset)
    addr = base + offset
    if addr > MAX_ADDRESS:
        raise ParseError(f"arena address {addr:#x} is outside the 64-bit address space")
    return read_arena(ByteReader(memory, params.ptrsize, params.endian), params, addr)


def encode_malloc_state(arena: Arena, *, endian: str = "little") -> bytes:
    """Serialise ``arena`` with its own layout (inverse of :func:`parse_malloc_state`)."""
    if not isinstance(arena, Arena):
        raise ParseError(f"expected an Arena, not {type(arena).__name__}")
    layout = arena._layout()
    endian = check_endian(endian)
    p = layout.ptrsize
    buf = bytearray(layout.size)

    def put(offset: int, value: object, width: int, name: str) -> None:
        number = check_int(name, value, 0, (1 << (8 * width)) - 1)
        buf[offset:offset + width] = number.to_bytes(width, endian)

    def put_list(offset: int, values: object, count: int, width: int, name: str) -> None:
        if not isinstance(values, (list, tuple)) or len(values) != count:
            raise ParseError(f"{name} must be a list of {count} integers")
        for i, value in enumerate(values):
            put(offset + i * width, value, width, f"{name}[{i}]")

    put(layout.mutex, arena.mutex, 4, "mutex")
    put(layout.flags, arena.flags, 4, "flags")
    if layout.have_fastchunks is not None:
        put(layout.have_fastchunks, arena.have_fastchunks or 0, 4, "have_fastchunks")
    put_list(layout.fastbins, arena.fastbins, layout.nfastbins, p, "fastbins")
    put(layout.top, arena.top, p, "top")
    put(layout.last_remainder, arena.last_remainder, p, "last_remainder")
    put_list(layout.bins, arena.bins, NUM_BIN_SLOTS, p, "bins")
    put_list(layout.binmap, arena.binmap, BINMAPSIZE, 4, "binmap")
    put(layout.next, arena.next, p, "next")
    put(layout.next_free, arena.next_free, p, "next_free")
    if layout.attached_threads is not None:
        put(layout.attached_threads, arena.attached_threads or 0, p, "attached_threads")
    put(layout.system_mem, arena.system_mem, p, "system_mem")
    put(layout.max_system_mem, arena.max_system_mem, p, "max_system_mem")
    return bytes(buf)


def initial_arena(
    addr: int,
    ptrsize: int,
    *,
    glibc_version: object = None,
    malloc_alignment: Optional[int] = None,
    main: bool = True,
    system_mem: int = 0,
) -> Arena:
    """The state ``malloc_init_state`` leaves an arena in.

    Every bin links to itself, ``top`` is ``unsorted_chunks(av)`` and, for a
    non-main arena, the ``NONCONTIGUOUS_BIT`` is set.  Useful for building
    synthetic snapshots (see :func:`encode_malloc_state`).
    """
    params = HeapParams(ptrsize=ptrsize, glibc_version=glibc_version, malloc_alignment=malloc_alignment)  # type: ignore[arg-type]
    layout = layout_for(params)
    addr = check_int("arena address", addr, 0, params.ptr_mask - layout.size)
    system_mem = check_int("system_mem", system_mem, 0, params.ptr_mask)
    p = params.ptrsize
    bins: List[int] = []
    for index in range(1, NBINS):
        header = addr + layout.bins + (index - 1) * 2 * p - 2 * p
        bins.extend((header, header))
    flags = 0 if main else NONCONTIGUOUS_BIT
    if params.has_fastbins and not params.has_have_fastchunks:
        flags |= FASTCHUNKS_BIT
    return Arena(
        mutex=0,
        flags=flags,
        fastbins=[0] * layout.nfastbins,
        top=bins[0],
        last_remainder=0,
        bins=bins,
        binmap=[0] * BINMAPSIZE,
        next=addr,
        system_mem=system_mem,
        addr=addr,
        have_fastchunks=0 if params.has_have_fastchunks else None,
        next_free=0,
        attached_threads=1 if params.has_attached_threads else None,
        max_system_mem=system_mem,
        layout=layout,
    )


@dataclass(frozen=True)
class LayoutCheck:
    """Outcome of :func:`check_layout`.

    ``params`` is the layout to use (the configured one unless another one
    fits the data clearly better), ``score`` its count of self-linked empty
    bins, ``configured_score`` that of the configured layout and
    ``candidates`` every ``(description, score)`` tried.  ``changed`` says
    whether the glibc version or ``MALLOC_ALIGNMENT`` was corrected, and
    ``note`` explains the correction.
    """

    params: HeapParams
    score: int
    configured_score: int
    candidates: Tuple[Tuple[str, int], ...]
    changed: bool
    note: str = ""


def _group_index(version: Tuple[int, int]) -> int:
    return next(index for index, (lo, hi, _) in enumerate(LAYOUT_GROUPS) if lo <= version <= hi)


def _clamp_version(version: Tuple[int, int], lo: Tuple[int, int], hi: Tuple[int, int]) -> Tuple[int, int]:
    return max(lo, min(hi, version))


def _tail_plausible(arena: Arena) -> int:
    """1 when ``system_mem`` and ``max_system_mem`` look like real page-multiple sizes, else 0."""
    system, peak = arena.system_mem, arena.max_system_mem
    return int(system > 0 and system % 4096 == 0 and peak >= system and peak % 4096 == 0)


def _score(reader: ByteReader, params: HeapParams, addr: int) -> Optional[Tuple[int, int]]:
    try:
        arena = read_arena(reader, params, addr)
    except ParseError:
        return None
    return arena.self_linked_count(), _tail_plausible(arena)


def _group_label(lo: Tuple[int, int], hi: Tuple[int, int], label: str) -> str:
    upper = format_glibc_version(hi) if hi[1] < 999 else "newer"
    return f"glibc {format_glibc_version(lo)}-{upper} ({label})"


def check_layout(reader: ByteReader, params: HeapParams, addr: int, *, min_gain: int = 4,
                 prefer_version: bool = False) -> LayoutCheck:
    """Pick the ``malloc_state`` layout that fits the arena at ``addr`` best.

    Every glibc layout group (:data:`LAYOUT_GROUPS`) is tried with the
    configured ``MALLOC_ALIGNMENT`` and, on 32-bit targets, also with the other
    of 8 and 16 (which changes ``NFASTBINS`` and the bin arithmetic).  The
    configured layout is kept unless another one has at least ``min_gain``
    more self-linked empty bins, or as many and plausible ``system_mem``
    fields where the configured one has none (which separates the layouts
    with and without ``attached_threads``).  When another group wins, the
    version closest to the configured one inside that group is used.

    Some layouts coincide on 32-bit targets (glibc 2.23-2.26 with
    ``MALLOC_ALIGNMENT`` 16 has its 11 fastbins where 2.27+ with 8 has
    ``have_fastchunks`` and 10 fastbins, so every later field matches).  Such
    ties keep the configured glibc version group when ``prefer_version`` (the
    version is known), and the configured ``MALLOC_ALIGNMENT`` otherwise.
    """
    configured = _score(reader, params, addr)
    alignments = [params.malloc_alignment]
    if params.ptrsize == 4:
        alignments += [value for value in (8, 16) if value != params.malloc_alignment]
    trials: List[Tuple[Tuple[int, int], int, HeapParams, str]] = []
    for position, alignment in enumerate(alignments):
        for lo, hi, label in LAYOUT_GROUPS:
            version = _clamp_version(params.glibc_version, lo, hi)
            candidate = HeapParams(params.ptrsize, params.endian, version, alignment)
            result = _score(reader, candidate, addr)
            if result is None:
                continue
            trials.append((result, position, candidate, f"{_group_label(lo, hi, label)}, MALLOC_ALIGNMENT {alignment}"))
    candidates = tuple((desc, result[0]) for result, _, _, desc in trials)
    if not trials:
        return LayoutCheck(params, 0, 0, candidates, False)
    if configured is None:  # the configured layout does not even fit in the readable memory
        configured = (0, 0)
    group = _group_index(params.glibc_version)

    def preference(item: Tuple[Tuple[int, int], int, HeapParams, str]) -> Tuple[object, ...]:
        same_group = _group_index(item[2].glibc_version) == group
        same_alignment = item[2].malloc_alignment == params.malloc_alignment
        first, second = (same_group, same_alignment) if prefer_version else (same_alignment, same_group)
        return item[0], item[2] == params, first, second, -item[1]

    best = max(trials, key=preference)
    (best_bins, best_tail), _, best_params, best_desc = best
    gain = best_bins - configured[0]
    better = gain >= min_gain or (gain >= 0 and best_bins >= min_gain and best_tail > configured[1])
    if best_params == params or not better:
        return LayoutCheck(params, configured[0], configured[0], candidates, False)
    total = NBINS - 1
    note = (f"the configured malloc_state layout (glibc {format_glibc_version(params.glibc_version)}, "
            f"MALLOC_ALIGNMENT {params.malloc_alignment}) does not fit the arena at {addr:#x}: {configured[0]} of "
            f"{total} empty bins link to themselves; the {best_desc} layout fits with {best_bins} of {total}, so "
            f"glibc {format_glibc_version(best_params.glibc_version)} and MALLOC_ALIGNMENT "
            f"{best_params.malloc_alignment} are used")
    return LayoutCheck(best_params, best_bins, configured[0], candidates, True, note)


def arena_ring(
    reader: ByteReader, params: HeapParams, start: int, *, max_arenas: int = 1024
) -> Tuple[Tuple[int, ...], str, str]:
    """Follow ``malloc_state.next`` from ``start`` until it comes back.

    Returns ``(arenas, status, detail)``: the arenas in ring order starting
    with ``start``, and how the walk ended: :data:`RING_OK` when the ring
    closed at ``start``; otherwise :data:`RING_NULL`, :data:`RING_UNREADABLE`,
    :data:`RING_CYCLE` (a loop that never returns to ``start``) or
    :data:`RING_LIMIT`.
    """
    layout = layout_for(params)
    arenas: List[int] = []
    seen = set()
    current = start
    while True:
        if len(arenas) >= max_arenas:
            return tuple(arenas), RING_LIMIT, f"stopped after {max_arenas} arenas"
        if current in seen:
            return tuple(arenas), RING_CYCLE, f"the next ring loops back to {current:#x} without returning to {start:#x}"
        if not reader.contains(current, layout.size):
            return tuple(arenas), RING_UNREADABLE, f"the arena at {current:#x} is not readable"
        arenas.append(current)
        seen.add(current)
        nxt = reader.ptr(current + layout.next)
        if nxt == start:
            return tuple(arenas), RING_OK, f"{len(arenas)} arena(s) in the ring"
        if nxt == 0:
            return tuple(arenas), RING_NULL, f"next of the arena at {current:#x} is NULL"
        current = nxt
