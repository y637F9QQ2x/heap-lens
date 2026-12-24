"""End-to-end analysis of one heap snapshot.

:func:`analyze_heap` combines the pieces:

1. picks the arena: the given one, the one ``heap_info.ar_ptr`` names for a
   thread heap, or ``main_arena``;
2. checks the ``malloc_state`` layout against the data and corrects the glibc
   version / ``MALLOC_ALIGNMENT`` when another layout fits clearly better;
3. finds the heap regions to walk: every heap of a thread arena (following
   ``heap_info.prev``), or the main heap from the given start, from
   ``mp_.sbrk_base`` or from the top chunk;
4. locates and decodes the tcache (its chunk size also tells the
   ``counts[]`` width and the bin count), decides whether links are
   safe-linked and walks the non-empty free lists, all of them within one
   budget of ``max_chain`` entries;
5. walks the chunks of each region, resuming after corrupted headers at the
   next chunk it can trust (``corrupted_region``), checks the top chunk the
   way ``sysmalloc`` does and runs :func:`~.checks.check_consistency` plus
   the arena-state checks.

:func:`analyze_arenas` runs it for every arena of the ``main_arena.next``
ring, sharing the chunk and free-list budgets among the arenas and stopping
once the arenas analysed hold :data:`MAX_ISSUES_PER_SET` issues.  Problems in
the snapshot never raise; they end up in :attr:`HeapReport.issues` (at most
:data:`MAX_ISSUES_PER_KIND` of each kind).
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field, replace
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from .arena import (
    LAYOUT_GROUPS,
    NONCONTIGUOUS_BIT,
    RING_OK,
    Arena,
    LayoutCheck,
    arena_ring,
    check_layout,
    layout_for,
    read_arena,
)
from .bins import (
    DEFAULT_MAX_CHAIN,
    KIND_FASTBIN,
    KIND_TCACHE,
    MAX_CHAIN_LIMIT,
    BinWalk,
    TcacheState,
    bin_chain,
    fastbin_chain,
    infer_safe_linking,
    read_tcache,
    tcache_chain,
)
from .checks import (
    ARENA_MAIN,
    ARENA_THREAD,
    SEVERITY_ERROR,
    SEVERITY_WARNING,
    Issue,
    check_consistency,
    fenceposts,
    sort_issues,
)
from .chunk import (
    DEFAULT_MAX_CHUNKS,
    MAX_CHUNKS_LIMIT,
    WALK_END,
    WALK_FENCEPOST,
    WALK_INVALID_SIZE,
    WALK_LIMIT,
    WALK_MISALIGNED,
    WALK_OVERFLOW,
    WALK_TOP,
    WALK_TRUNCATED,
    WALK_UNMAPPED,
    Chunk,
    HeapWalk,
    merge_walks,
    read_chunk,
    walk_heap,
)
from .errors import ParseError
from .heaps import (
    DEFAULT_MAX_HEAPS,
    HeapInfo,
    HeapRegion,
    arena_heaps,
    heap_for_ptr,
    read_heap_info,
    thread_first_chunk,
)
from .mallocpar import MallocPar, read_malloc_par
from .memory import ByteReader, PagedMemory, as_memory, check_int
from .params import (
    DEFAULT_GLIBC,
    DEFAULT_PAGE_SIZE,
    NBINS,
    TCACHE_BINS_LIMIT,
    TCACHE_COUNT_LIMIT,
    TCACHE_LARGE_BINS,
    TCACHE_SMALL_BINS,
    HeapParams,
    check_page_size,
    format_glibc_version,
)
from .progress import Ticker, as_ticker

__all__ = (
    "ANALYSIS_KINDS",
    "MAX_ISSUES_PER_KIND",
    "MAX_ISSUES_PER_SET",
    "SOURCE_INFERRED",
    "SOURCE_OPTION",
    "SOURCE_VERSION",
    "SPANS_SHOWN",
    "AnalysisOptions",
    "ArenaSet",
    "HeapReport",
    "analyze_arenas",
    "analyze_heap",
    "locate_arena_by_top",
    "main_heap_start",
)

ANALYSIS_KINDS = (
    "arena_unreadable",
    "tcache_unreadable",
    "heap_unmapped",
    "heap_truncated",
    "chunk_overflow",
    "chunk_limit",
    "corrupted_region",
    "top_not_reached",
    "top_outside_heap",
    "corrupted_top_size",
    "top_end_misaligned",
    "tcache_key_mismatch",
    "arena_inconsistent",
    "heap_info_unreadable",
    "heap_info_mismatch",
    "heap_info_cycle",
)

SOURCE_OPTION = "setting"
SOURCE_INFERRED = "inferred from free lists"
SOURCE_VERSION = "glibc version"

MAX_RESYNCS = 256
SCAN_LIMIT = 256 * 1024
"""Bytes scanned forward for a trustworthy chunk header after a corrupted one."""
SCAN_BUDGET = 16 * SCAN_LIMIT
"""Bytes of address space one analysis (or one arena set) may scan in all while resynchronising."""
CHAIN_PROOF = 3
"""Consecutive valid headers that make a scanned position trustworthy."""
MAX_ISSUES_PER_KIND = 10_000
"""Issues of one kind a report keeps (the lowest addresses); the notes say how many more were dropped."""
MAX_ISSUES_PER_SET = 2 * MAX_ISSUES_PER_KIND
"""Issues :func:`analyze_arenas` collects before it leaves further arenas out (the arena reaching it is kept)."""
SPANS_SHOWN = 16
"""Walked heap spans a ``top_outside_heap`` detail lists before it only says how many more there are."""
TCACHE_CANDIDATES = 8
"""Plausible ``tcache_perthread_struct`` chunks the tcache search collects: the one used and up to 7 others."""

# (nbins, counts width, num_slots semantics, first version, last version)
_TCACHE_MODELS: Tuple[Tuple[int, int, bool, Tuple[int, int], Tuple[int, int]], ...] = (
    (TCACHE_SMALL_BINS, 1, False, (2, 26), (2, 29)),
    (TCACHE_SMALL_BINS, 2, False, (2, 30), (2, 41)),
    (TCACHE_SMALL_BINS + TCACHE_LARGE_BINS, 2, True, (2, 42), (2, 999)),
)


@dataclass(frozen=True)
class AnalysisOptions:
    """Target description and limits for :func:`analyze_heap`.

    ``safe_linking`` ``None`` means: infer from the free lists, falling back
    to the glibc version.  ``malloc_alignment`` 0 means ``2 * ptrsize``.
    ``tcache_bins``, ``tcache_count`` and ``heap_max_size`` ``None`` mean: by
    glibc version (or from ``mp_``/the data).  ``trust_version`` says the
    glibc version is known (a setting or a version string found in the
    target); otherwise the tcache chunk size may correct it.  The arena
    layout check (``auto_layout``) corrects the version either way, because
    a wrong layout makes every later field meaningless.  ``version_source``
    and ``alignment_source`` describe where the values came from, for the
    report.  ``max_chunks`` caps the chunk walk and ``max_chain`` is one
    budget of free-list entries for all tcache bins, fastbins and bins
    together; :func:`analyze_arenas` shares both among the arenas.
    """

    ptrsize: int = 8
    endian: str = "little"
    glibc_version: Tuple[int, int] = DEFAULT_GLIBC
    malloc_alignment: int = 0
    safe_linking: Optional[bool] = None
    max_chunks: int = DEFAULT_MAX_CHUNKS
    max_chain: int = DEFAULT_MAX_CHAIN
    tcache_bins: Optional[int] = None
    tcache_count: Optional[int] = None
    page_size: int = DEFAULT_PAGE_SIZE
    heap_max_size: Optional[int] = None
    auto_layout: bool = True
    resync: bool = True
    trust_version: bool = False
    version_source: str = ""
    alignment_source: str = ""
    setting_notes: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        params = HeapParams(ptrsize=self.ptrsize, endian=self.endian, glibc_version=self.glibc_version,
                            malloc_alignment=self.malloc_alignment)
        object.__setattr__(self, "ptrsize", params.ptrsize)
        object.__setattr__(self, "endian", params.endian)
        object.__setattr__(self, "glibc_version", params.glibc_version)
        object.__setattr__(self, "malloc_alignment", params.malloc_alignment)
        if self.safe_linking is not None and not isinstance(self.safe_linking, bool):
            raise ParseError(f"safe_linking must be True, False or None, not {self.safe_linking!r}")
        object.__setattr__(self, "max_chunks", check_int("max_chunks", self.max_chunks, 1, MAX_CHUNKS_LIMIT))
        object.__setattr__(self, "max_chain", check_int("max_chain", self.max_chain, 1, MAX_CHAIN_LIMIT))
        if self.tcache_bins is not None:
            object.__setattr__(self, "tcache_bins", check_int("tcache_bins", self.tcache_bins, 1, TCACHE_BINS_LIMIT))
        if self.tcache_count is not None:
            object.__setattr__(self, "tcache_count",
                               check_int("tcache_count", self.tcache_count, 0, TCACHE_COUNT_LIMIT))
        object.__setattr__(self, "page_size", check_page_size(self.page_size))
        if self.heap_max_size is not None:
            size = check_int("heap_max_size", self.heap_max_size, 1 << 16, 1 << 40)
            if size & (size - 1):
                raise ParseError(f"heap_max_size must be a power of two, got {size:#x}")
            object.__setattr__(self, "heap_max_size", size)
        for name in ("auto_layout", "resync", "trust_version"):
            if not isinstance(getattr(self, name), bool):
                raise ParseError(f"{name} must be a bool")
        for name in ("version_source", "alignment_source"):
            if not isinstance(getattr(self, name), str):
                raise ParseError(f"{name} must be a string")
        notes = self.setting_notes
        if not isinstance(notes, tuple) or not all(isinstance(note, str) for note in notes):
            raise ParseError("setting_notes must be a tuple of strings")

    @property
    def params(self) -> HeapParams:
        return HeapParams(ptrsize=self.ptrsize, endian=self.endian, glibc_version=self.glibc_version,
                          malloc_alignment=self.malloc_alignment)


@dataclass(frozen=True)
class HeapReport:
    """Everything :func:`analyze_heap` found.

    ``chunk_states`` is parallel to :attr:`chunks` and holds ``"top"``,
    ``"fencepost"``, ``"free: <lists>"``, ``"in use"`` (``"in use
    (tcache_perthread_struct)"`` for the tcache), ``"mmapped"``, ``"free (in
    no walked bin)"`` or ``"unknown (next header unreadable)"``.  ``params``
    is the target description actually used (after the layout and tcache
    checks); ``arena_kind`` is ``"main"``, ``"thread"`` or ``None``;
    ``heaps`` are the regions that were walked.
    """

    params: HeapParams
    options: AnalysisOptions
    heap_start: Optional[int]
    walk: Optional[HeapWalk]
    arena_addr: Optional[int]
    arena: Optional[Arena]
    tcache_addr: Optional[int]
    tcache: Optional[TcacheState]
    bins: Tuple[BinWalk, ...]
    safe_linking: bool
    safe_linking_source: str
    issues: Tuple[Issue, ...]
    notes: Tuple[str, ...]
    chunk_states: Tuple[str, ...] = field(default=())
    arena_kind: Optional[str] = None
    arena_source: str = ""
    heaps: Tuple[HeapRegion, ...] = ()
    mp: Optional[MallocPar] = None
    tcache_count: Optional[int] = None
    tcache_count_source: str = ""
    global_max_fast: Optional[int] = None
    layout: Optional[LayoutCheck] = None
    version_source: str = ""
    ring: Tuple[int, ...] = ()
    ring_status: str = ""
    tcache_key: Optional[int] = None

    @property
    def chunks(self) -> Tuple[Chunk, ...]:
        return self.walk.chunks if self.walk is not None else ()

    @property
    def error_count(self) -> int:
        return sum(1 for issue in self.issues if issue.severity == SEVERITY_ERROR)

    @property
    def warning_count(self) -> int:
        return sum(1 for issue in self.issues if issue.severity == SEVERITY_WARNING)

    def free_lists(self) -> Dict[int, Tuple[str, ...]]:
        """Chunk address -> labels of the free lists that hold it."""
        return {addr: tuple(labels) for addr, labels in _membership(self.bins).items()}

    def issues_at(self) -> Dict[int, Tuple[str, ...]]:
        """Address -> kinds of the issues reported there."""
        found: Dict[int, List[str]] = {}
        for issue in self.issues:
            found.setdefault(issue.addr, []).append(issue.kind)
        return {addr: tuple(dict.fromkeys(kinds)) for addr, kinds in found.items()}


@dataclass(frozen=True)
class ArenaSet:
    """Result of :func:`analyze_arenas`: the ``next`` ring and one report per arena."""

    main_arena: int
    ring: Tuple[int, ...]
    ring_status: str
    ring_detail: str
    reports: Tuple[HeapReport, ...]
    params: HeapParams

    @property
    def error_count(self) -> int:
        return sum(report.error_count for report in self.reports)

    @property
    def warning_count(self) -> int:
        return sum(report.warning_count for report in self.reports)


def _optional_address(name: str, value: object, mask: int) -> Optional[int]:
    return None if value is None else check_int(name, value, 0, mask)


def _membership(walks: Sequence[BinWalk]) -> Dict[int, List[str]]:
    members: Dict[int, List[str]] = {}
    for walk in walks:
        for addr in walk.chunk_addrs:
            members.setdefault(addr, []).append(walk.label)
    return members


# --- arena and heap discovery -------------------------------------------------


@dataclass(frozen=True)
class _ThreadHint:
    heap: int
    info: HeapInfo
    how: str


def _plausible_heap_info(reader: ByteReader, params: HeapParams, info: HeapInfo, heap_max: int) -> bool:
    return (info.struct_size < info.size <= heap_max and info.size % 4096 == 0
            and info.size <= info.mprotect_size <= heap_max and info.ar_ptr != 0
            and reader.contains(info.ar_ptr, layout_for(params).size))


def _thread_hint(reader: ByteReader, params: HeapParams, start: int, heap_max: int) -> Optional[_ThreadHint]:
    """A thread heap that ``start`` belongs to, judged from its ``heap_info`` and chunk flags."""
    heap = heap_for_ptr(start, heap_max)
    try:
        info = read_heap_info(reader, params, heap)
    except ParseError:
        return None
    if not _plausible_heap_info(reader, params, info, heap_max):
        return None
    if start == heap:
        return _ThreadHint(heap, info, f"{start:#x} is the start of a thread heap (its heap_info)")
    near_start = start <= heap + info.struct_size + layout_for(params).size + params.malloc_alignment
    flagged = False
    if reader.contains(start, 2 * params.ptrsize):
        chunk = read_chunk(reader, start)
        flagged = chunk.non_main_arena and not chunk.is_mmapped
    if flagged:
        return _ThreadHint(heap, info, f"the chunk at {start:#x} has NON_MAIN_ARENA set")
    if near_start:
        return _ThreadHint(heap, info, f"{start:#x} is at the start of the thread heap at {heap:#x}")
    return None


def _arena_kind(params: HeapParams, arena: Optional[Arena], addr: Optional[int], main_arena: Optional[int],
                heap_max: int) -> Optional[str]:
    if addr is None:
        return None
    if main_arena is not None:
        return ARENA_MAIN if addr == main_arena else ARENA_THREAD
    if arena is None:
        return None
    offset = addr - heap_for_ptr(addr, heap_max)
    sizes = {params.with_version(version).heap_info_size for version in ((2, 34), (2, 35))}
    if arena.flags & NONCONTIGUOUS_BIT and offset in sizes:
        return ARENA_THREAD
    return ARENA_MAIN


def _heap_info_version(params: HeapParams, arena_addr: int, heap_max: int,
                       layout: Optional[LayoutCheck], decoded: bool = False) -> Tuple[HeapParams, str]:
    """Correct the version when the arena does not sit right after a ``heap_info`` of this version.

    A thread arena's ``malloc_state`` follows its first heap's ``heap_info``
    directly, and ``heap_info`` grew a ``pagesize`` field in glibc 2.35, so
    the arena's offset in its heap tells the two layouts apart.  ``decoded``
    says the arena was already decoded with ``params``: the version then
    stays in that ``malloc_state`` layout group (see :func:`_version_range`).
    """
    offset = arena_addr - heap_for_ptr(arena_addr, heap_max)
    if offset == params.heap_info_size:
        return params, ""
    lo, hi = _version_range(params, layout, decoded)
    for candidate_lo, candidate_hi in (((2, 0), (2, 34)), ((2, 35), (2, 999))):
        version = max(candidate_lo, lo, min(candidate_hi, hi, params.glibc_version))
        if not (max(candidate_lo, lo) <= version <= min(candidate_hi, hi)):
            continue
        candidate = params.with_version(version)
        if candidate.heap_info_size == offset and candidate != params:
            return candidate, (f"the thread arena {arena_addr:#x} sits {offset:#x} bytes into its heap, the size of "
                               f"a heap_info {'with' if candidate.heap_info_has_pagesize else 'without'} the pagesize "
                               f"field; glibc {format_glibc_version(version)} is used instead of "
                               f"{format_glibc_version(params.glibc_version)}")
    return params, ""


def locate_arena_by_top(reader: ByteReader, params: HeapParams, top: int,
                        hits: Sequence[int]) -> Optional[Tuple[int, HeapParams, int]]:
    """Find the arena whose ``top`` field holds ``top``, given addresses where that value is stored.

    ``hits`` are the addresses at which the pointer value ``top`` was found
    (for example by searching memory for it).  Each hit is tried as the
    ``top`` field of every candidate ``malloc_state`` layout; a candidate is
    accepted when its ``top`` is ``top`` and at least 16 empty bins link to
    themselves.  Returns ``(arena address, layout params, self-linked bins)``
    of the best candidate, or ``None``.  Layouts that only differ before the
    fastbins fit equally well 8 bytes apart; such ties keep the glibc version
    group and ``MALLOC_ALIGNMENT`` of ``params``.
    """
    variants = []
    alignments = [params.malloc_alignment] + ([value for value in (8, 16) if value != params.malloc_alignment]
                                              if params.ptrsize == 4 else [])
    for alignment in alignments:
        for lo, hi, _ in LAYOUT_GROUPS:
            variants.append(HeapParams(params.ptrsize, params.endian, max(lo, min(hi, params.glibc_version)),
                                       alignment))
    group = next(index for index, (lo, hi, _) in enumerate(LAYOUT_GROUPS) if lo <= params.glibc_version <= hi)
    best: Optional[Tuple[Tuple[int, ...], int, HeapParams, int]] = None
    for hit in hits:
        for position, candidate in enumerate(variants):
            addr = hit - layout_for(candidate).top
            if addr < 0:
                continue
            try:
                arena = read_arena(reader, candidate, addr)
            except ParseError:
                continue
            score = arena.self_linked_count()
            if arena.top != top or score < 16:
                continue
            same_group = LAYOUT_GROUPS[group][0] <= candidate.glibc_version <= LAYOUT_GROUPS[group][1]
            key = (score, int(same_group), int(candidate.malloc_alignment == params.malloc_alignment), -position)
            if best is None or key > best[0]:
                best = (key, addr, candidate, score)
    return None if best is None else best[1:]


def main_heap_start(reader: ByteReader, params: HeapParams, arena: Arena,
                    mp: Optional[MallocPar] = None) -> Optional[Tuple[int, str]]:
    """Where the main arena's heap starts, and how that was found.

    ``mp_.sbrk_base`` when readable; for a contiguous arena, the end of the
    top chunk minus ``system_mem``; else the start of the readable segment
    that holds the top chunk (that segment alone: a ``[heap]`` mapped right
    after the program's data must not start at ``.bss``).  The address
    returned is the first chunk (aligned like glibc aligns it).
    """
    p = params.ptrsize
    if mp is not None:
        base = mp.sbrk_base
        if base and reader.contains(base, 2 * p):
            return params.first_chunk_at(base), f"mp_.sbrk_base ({base:#x})"
    top = arena.top
    if not reader.contains(top, 2 * p):
        return None
    top_chunk = read_chunk(reader, top)
    if arena.contiguous and arena.system_mem:
        base = top + top_chunk.size - arena.system_mem
        if 0 <= base <= top and reader.contains(base, 2 * p):
            return params.first_chunk_at(base), (f"top chunk end {top + top_chunk.size:#x} minus system_mem "
                                                 f"{arena.system_mem:#x}")
    bounds = reader.memory.segment_bounds(top)
    if bounds is not None:
        return params.first_chunk_at(bounds[0]), f"start of the memory region that holds the top chunk {top:#x}"
    return None  # pragma: no cover - contains(top) implies readable bounds


# --- tcache layout --------------------------------------------------------------


def _version_range(params: HeapParams, layout: Optional[LayoutCheck],
                   decoded: bool = False) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    """Versions compatible with the verified arena layout.

    Without evidence from the layout check every version is allowed, unless
    the arena was already ``decoded`` with ``params``: then only the versions
    of that ``malloc_state`` layout group, so that a later correction never
    moves the version to a layout the arena was not read with.
    """
    if (layout is None or layout.score < 4) and not decoded:
        return (2, 0), (2, 999)
    for lo, hi, _ in LAYOUT_GROUPS:
        if lo <= params.glibc_version <= hi:
            return lo, hi
    return (2, 0), (2, 999)  # pragma: no cover - every version is in a group


def _tcache_model(
    params: HeapParams, opts: AnalysisOptions, size: int, layout: Optional[LayoutCheck], decoded: bool = False,
) -> Tuple[Optional[Tuple[int, int, bool]], HeapParams, str]:
    """Pick the tcache layout whose chunk size is ``size``.

    Returns ``(model or None, params, note)``: ``model`` is ``(nbins,
    counts width, num_slots)`` when ``size`` is a tcache chunk, ``params``
    possibly with a corrected glibc version (``decoded``: see
    :func:`_version_range`).
    """
    nbins = opts.tcache_bins
    default = (nbins or params.tcache_nbins, params.tcache_counts_size, params.tcache_uses_slots)
    if params.has_tcache and size == params.tcache_chunk_size(default[0], default[1]):
        return default, params, ""
    if nbins is not None:
        return None, params, ""
    lo_ok, hi_ok = _version_range(params, layout, decoded)
    for bins, width, slots, lo, hi in _TCACHE_MODELS:
        if size != params.tcache_chunk_size(bins, width):
            continue
        what = (f"{bins} bins with {'uint16_t num_slots' if slots else ('uint8_t' if width == 1 else 'uint16_t') + ' counts'}"
                f" (glibc {format_glibc_version(lo)}{'+' if hi[1] == 999 else '-' + format_glibc_version(hi)})")
        lo2, hi2 = max(lo, lo_ok), min(hi, hi_ok)
        if lo2 > hi2:
            return None, params, (f"the first chunk has size {size:#x}, the size of a tcache_perthread_struct with "
                                  f"{what}, but the arena layout rules those versions out; no tcache is assumed")
        if opts.trust_version:
            return None, params, (f"the first chunk has size {size:#x}, the size of a tcache_perthread_struct with "
                                  f"{what}, which contradicts the configured glibc "
                                  f"{format_glibc_version(params.glibc_version)}; check heap_lens.glibcVersion")
        version = max(lo2, min(hi2, params.glibc_version))
        adjusted = params.with_version(version)
        return (bins, width, slots), adjusted, (
            f"the first chunk has size {size:#x}, the size of a tcache_perthread_struct with {what}; glibc "
            f"{format_glibc_version(version)} is used instead of {format_glibc_version(params.glibc_version)}")
    return None, params, ""


def _infer_tcache_count(state: TcacheState, default: int) -> Optional[int]:
    """``tcache_count`` read off ``num_slots[]`` of the empty bins (glibc 2.42+), if they agree."""
    values: Dict[int, int] = {}
    for count, head in zip(state.counts, state.entries):
        if not head:
            values[count] = values.get(count, 0) + 1
    if not values:
        return None
    best = max(sorted(values), key=lambda value: values[value])
    if values[best] >= 8 and values[best] * 2 > sum(values.values()) and 0 < best <= TCACHE_COUNT_LIMIT:
        return best
    return None


# --- heap walking -------------------------------------------------------------------


def _header_ok(reader: ByteReader, params: HeapParams, addr: int, limit: int) -> Optional[Chunk]:
    if addr + 2 * params.ptrsize > limit or not reader.contains(addr, 2 * params.ptrsize):
        return None
    chunk = read_chunk(reader, addr)
    if chunk.size < params.minsize or chunk.size & params.align_mask or addr + chunk.size > limit:
        return None
    return chunk


def _trusted_chain(reader: ByteReader, params: HeapParams, addr: int, limit: int, anchors: Set[int]) -> bool:
    """``CHAIN_PROOF`` valid headers in a row from ``addr``, or a valid chain that reaches an anchor."""
    position = addr
    for _ in range(CHAIN_PROOF):
        chunk = _header_ok(reader, params, position, limit)
        if chunk is None:
            return False
        position = chunk.next_addr
        if position in anchors or position == limit:
            return True
    return True


class _ScanBudget:
    """Address space the resynchronisation scans of one analysis may still cover (shared by all regions/arenas).

    Without it a crafted heap whose every scan window fails near its end
    makes each region (and each arena that points into it) scan
    ``MAX_RESYNCS`` times ``SCAN_LIMIT`` bytes while yielding few chunks.
    """

    __slots__ = ("left", "exhausted", "noted")

    def __init__(self, total: Optional[int] = None) -> None:
        self.left = SCAN_BUDGET if total is None else total
        self.exhausted = False
        self.noted = False


def _resume_point(reader: ByteReader, params: HeapParams, bad: int, limit: int, known: Sequence[int],
                  anchors: Set[int], scan: bool, ticker: Ticker,
                  budget: Optional[_ScanBudget] = None) -> Optional[Tuple[int, str]]:
    """Where the walk resumes after the corrupted header at ``bad`` (``known`` is sorted)."""
    index = bisect_right(known, bad)
    while index < len(known) and known[index] < limit and not reader.contains(known[index], 2 * params.ptrsize):
        index += 1
    first_known = known[index] if index < len(known) and known[index] < limit else None
    if scan:
        stop = min(limit, bad + SCAN_LIMIT, first_known if first_known is not None else limit)
        position = params.first_chunk_at(bad + params.malloc_alignment)
        scanned = 0
        while position < stop:
            if budget is not None:
                if budget.left <= 0:
                    budget.exhausted = True
                    break
                budget.left -= params.malloc_alignment
            scanned += 1
            ticker.tick(scanned, "positions scanned while resynchronising")
            if _trusted_chain(reader, params, position, limit, anchors):
                return position, "found by scanning for a run of valid chunk headers"
            position += params.malloc_alignment
    if first_known is not None:
        return first_known, "the next chunk a free list or the arena points to"
    return None


def _walk_region(
    reader: ByteReader, params: HeapParams, region: HeapRegion, *, top: Optional[int], max_chunks: int,
    known: Sequence[int], resync: bool, ticker: Ticker, scan_budget: Optional[_ScanBudget] = None,
) -> Tuple[HeapWalk, List[Issue], List[str]]:
    issues: List[Issue] = []
    notes: List[str] = []
    walks: List[HeapWalk] = []
    gaps: List[Tuple[int, int, str]] = []
    start = region.start
    remaining = max_chunks
    anchors = set(known)
    if top is not None:
        anchors.add(top)
    for _ in range(MAX_RESYNCS + 1):
        walk = walk_heap(reader, params, start, end=region.end, top=top, max_chunks=remaining, progress=ticker)
        walks.append(walk)
        remaining -= len(walk.chunks)
        resyncable = walk.status in (WALK_INVALID_SIZE, WALK_MISALIGNED, WALK_OVERFLOW, WALK_TRUNCATED)
        if resync and resyncable and remaining <= 0:
            detail = (f"the chunk budget heap_lens.maxChunks was used up at {walk.stop_addr:#x}; the walk did not "
                      f"resynchronise past the stop there ({walk.detail}), so the rest of the region was not walked")
            notes.append(detail)
            issues.append(Issue("chunk_limit", walk.stop_addr, detail, SEVERITY_WARNING))
        if not resync or remaining <= 0 or not resyncable:
            break
        bounds = reader.memory.region_bounds(start)
        limit = region.end if region.end is not None else (bounds[1] if bounds else walk.stop_addr)
        if region.end is not None and bounds is not None:
            limit = min(limit, bounds[1])
        bad = walk.stop_addr
        if walk.status == WALK_TRUNCATED and bad + 2 * params.ptrsize > limit:
            break  # no room for another chunk header before the region end
        found = _resume_point(reader, params, bad, limit, known, anchors, scan=walk.status != WALK_TRUNCATED,
                              ticker=ticker, budget=scan_budget)
        if found is None:
            break
        resume, how = found
        reason = walk.detail
        gaps.append((bad, resume, reason))
        if walk.status == WALK_TRUNCATED:  # unreadable memory, not corruption
            issues.append(Issue("heap_truncated", bad, f"{reason}; the walk resumed at {resume:#x}, {how}",
                                SEVERITY_WARNING))
        else:
            if walk.status == WALK_OVERFLOW:
                issues.append(Issue("chunk_overflow", bad, walk.detail))
            issues.append(Issue("corrupted_region", bad,
                                f"no valid chunk chain from {bad:#x} to {resume:#x} ({reason}); the walk resumed "
                                f"at {resume:#x}, {how}"))
        start = resume
    if scan_budget is not None and scan_budget.exhausted and not scan_budget.noted:
        scan_budget.noted = True
        notes.append("the resynchronisation scan budget (shared by all heap regions and arenas) was used up; later "
                     "corrupted regions resume only at chunks a free list or the arena points to")
    merged = merge_walks(walks, gaps) if len(walks) > 1 else walks[0]
    return merged, issues, notes


def _region_issues(walk: HeapWalk, region: HeapRegion, resynced: bool) -> Tuple[List[Issue], List[str]]:
    issues: List[Issue] = []
    notes: List[str] = []
    status = walk.status
    if status == WALK_UNMAPPED:
        issues.append(Issue("heap_unmapped", walk.stop_addr, walk.detail))
    elif status == WALK_TRUNCATED:
        issues.append(Issue("heap_truncated", walk.stop_addr, walk.detail, SEVERITY_WARNING))
    elif status == WALK_LIMIT:
        issues.append(Issue("chunk_limit", walk.stop_addr, walk.detail, SEVERITY_WARNING))
    elif status == WALK_OVERFLOW and not resynced:
        issues.append(Issue("chunk_overflow", walk.stop_addr, walk.detail))
    elif status in (WALK_INVALID_SIZE, WALK_MISALIGNED):
        notes.append(f"heap walk stopped: {walk.detail}")
    elif status == WALK_FENCEPOST:
        notes.append(f"heap walk stopped at the fenceposts at {walk.stop_addr:#x}: this heap region ends there")
    return issues, notes


def _top_issues(params: HeapParams, opts: AnalysisOptions, arena: Arena, walks: Sequence[HeapWalk],
                reader: ByteReader) -> Tuple[List[Issue], List[str]]:
    issues: List[Issue] = []
    notes: List[str] = []
    top = arena.top
    reached = [walk for walk in walks if walk.status == WALK_TOP and walk.chunks and walk.chunks[-1].addr == top]
    if reached:
        chunk = reached[-1].chunks[-1]
        end = top + chunk.size
        if arena.system_mem and chunk.size > arena.system_mem:
            issues.append(Issue("corrupted_top_size", top,
                                f"top size {chunk.size:#x} exceeds the arena's system_mem {arena.system_mem:#x} "
                                f"(House of Force)"))
        elif chunk.size < params.minsize:
            issues.append(Issue("corrupted_top_size", top,
                                f"top size {chunk.size:#x} is below MINSIZE {params.minsize:#x}; sysmalloc() asserts "
                                f"old_size >= MINSIZE"))
        else:
            region = reader.memory.region_bounds(top)
            if region is not None and end > region[1]:
                issues.append(Issue("corrupted_top_size", top,
                                    f"top chunk of size {chunk.size:#x} extends past the end of readable memory "
                                    f"{region[1]:#x}", SEVERITY_WARNING))
        if end & (opts.page_size - 1):
            issues.append(Issue("top_end_misaligned", top,
                                f"the top chunk ends at {end & params.ptr_mask:#x}, which is not "
                                f"{opts.page_size:#x}-byte page aligned; sysmalloc() asserts a page-aligned end, "
                                f"so the top size was overwritten (House of Orange, House of Force)"))
        return issues, notes
    inside = any(start <= top < end for walk in walks for start, end in walk.segments)
    if top == arena.unsorted_header:
        notes.append(f"the arena's top is still initial_top ({top:#x}): it has no heap memory of its own yet")
    elif inside:
        last = walks[-1]
        issues.append(Issue("top_not_reached", top,
                            f"the walk ended at {last.stop_addr:#x} without reaching the top chunk {top:#x}",
                            SEVERITY_WARNING))
    elif walks and walks[-1].status == WALK_FENCEPOST:
        notes.append(f"the top chunk {top:#x} lies in another region than the walked one(s)")
    elif walks:
        # A crafted heap_info chain can give thousands of spans: list the first few, count the rest.
        segments = [segment for walk in walks for segment in walk.segments]
        spans = ", ".join(f"{start:#x}-{end:#x}" for start, end in segments[:SPANS_SHOWN]) or "none"
        if len(segments) > SPANS_SHOWN:
            spans += f" and {len(segments) - SPANS_SHOWN} more"
        issues.append(Issue("top_outside_heap", top,
                            f"the arena's top chunk {top:#x} lies outside the walked heap region(s) ({spans})"))
    return issues, notes


# --- arena state ------------------------------------------------------------------


def _arena_state_issues(params: HeapParams, arena: Arena, walks: Sequence[BinWalk], heap: Optional[HeapWalk],
                        reader: ByteReader, global_max_fast: Optional[int]) -> List[Issue]:
    issues: List[Issue] = []
    where = arena.addr
    for walk in walks:
        if walk.index is None or walk.kind in (KIND_TCACHE, KIND_FASTBIN) or walk.index < 2 or not walk.entries:
            continue
        if not arena.binmap_bit(walk.index):
            issues.append(Issue("arena_inconsistent", arena.bin_header(walk.index),
                                f"binmap bit {walk.index} is clear although {walk.label} holds {len(walk.entries)} "
                                f"chunk(s); malloc()'s bin search would skip this bin", SEVERITY_WARNING))
    flagged = arena.fastchunks_flagged
    fast_used = [walk for walk in walks if walk.kind == KIND_FASTBIN and walk.entries]
    if flagged is False and fast_used:
        field_text = "have_fastchunks is 0" if arena.have_fastchunks is not None else "FASTCHUNKS_BIT says none"
        issues.append(Issue("arena_inconsistent", where,
                            f"{field_text} although {fast_used[0].label} holds chunks; malloc_consolidate() would "
                            f"not run for them", SEVERITY_WARNING))
    if arena.max_system_mem and arena.system_mem > arena.max_system_mem:
        issues.append(Issue("arena_inconsistent", where,
                            f"system_mem {arena.system_mem:#x} is above max_system_mem {arena.max_system_mem:#x}",
                            SEVERITY_WARNING))
    if heap is not None and heap.ok and arena.last_remainder:
        if not any(start <= arena.last_remainder < end for start, end in heap.segments):
            issues.append(Issue("arena_inconsistent", where,
                                f"last_remainder {arena.last_remainder:#x} lies outside the walked heap", SEVERITY_WARNING))
    ring, status, detail = arena_ring(reader, params, arena.addr)
    if status != RING_OK:
        issues.append(Issue("arena_inconsistent", where, f"arena next ring: {detail}", SEVERITY_WARNING))
    if global_max_fast is not None and params.has_fastbins:
        if global_max_fast > params.max_fast_limit:
            issues.append(Issue("arena_inconsistent", where,
                                f"global_max_fast is {global_max_fast:#x}, above the largest value mallopt() can set "
                                f"({params.max_fast_limit:#x}): it was overwritten (a classic unsorted-bin attack "
                                f"target), so free() puts large chunks in out-of-range fastbins"))
        for walk in fast_used:
            for addr, size in zip(walk.entries, walk.sizes):
                if size is not None and size > global_max_fast:
                    issues.append(Issue("bin_size_mismatch", addr,
                                        f"{walk.label} holds chunk {addr:#x} of size {size:#x}, above global_max_fast "
                                        f"{global_max_fast:#x}", SEVERITY_WARNING))
    return issues


KEYED_TCACHE: Tuple[int, int] = (2, 29)
"""First glibc version whose ``tcache_put`` stores a key in every entry (2.26-2.28 share its tcache layout)."""


def _tcache_keys(reader: ByteReader, params: HeapParams, walks: Sequence[BinWalk]) -> List[Tuple[BinWalk, int, int]]:
    """``(walk, entry, key)`` for every readable ``tcache_entry.key`` field of the walked tcache bins."""
    samples: List[Tuple[BinWalk, int, int]] = []
    for walk in walks:
        if walk.kind != KIND_TCACHE:
            continue
        for entry in walk.entries:
            key = reader.try_ptr(entry + params.ptrsize)
            if key is not None:
                samples.append((walk, entry, key))
    return samples


def _key_version(reader: ByteReader, params: HeapParams, opts: AnalysisOptions, tcache: Optional[TcacheState],
                 walks: Sequence[BinWalk], layout: Optional[LayoutCheck], decoded: bool) -> Tuple[HeapParams, str]:
    """Settle a version that was not given on the right side of glibc 2.29 from the tcache entries.

    glibc 2.26-2.28 and 2.29 share the tcache layout (64 bins, ``uint8_t``
    counts), so the tcache chunk size cannot tell them apart; only 2.29+
    stores the owning ``tcache_perthread_struct`` in every entry's key field.
    When the analysis was not told the version and the data allows both, the
    entries decide: none holding the struct address means 2.28, all of them
    holding it means 2.29.  A mix is left alone, so that the key check can
    report it.
    """
    if opts.trust_version or tcache is None or tcache.slots or tcache.counts_size != 1:
        return params, ""
    if params.tcache_key_kind not in (None, "struct"):
        return params, ""
    keys = [key for _, _, key in _tcache_keys(reader, params, walks)]
    if not keys:
        return params, ""
    lo, hi = _version_range(params, layout, decoded)
    lo, hi = max(lo, (2, 26)), min(hi, KEYED_TCACHE)
    holding = sum(1 for key in keys if key == tcache.addr)
    before = (KEYED_TCACHE[0], KEYED_TCACHE[1] - 1)
    if params.tcache_key_kind == "struct" and holding == 0 and lo <= before <= hi:
        return params.with_version(before), (
            f"no tcache entry holds the tcache_perthread_struct address {tcache.addr:#x} in its key field, which "
            f"glibc 2.29+ stores there; glibc {format_glibc_version(before)} is used instead of "
            f"{format_glibc_version(params.glibc_version)}")
    if params.tcache_key_kind is None and holding == len(keys) and lo <= KEYED_TCACHE <= hi:
        return params.with_version(KEYED_TCACHE), (
            f"every tcache entry holds the tcache_perthread_struct address {tcache.addr:#x} in its key field, as "
            f"glibc 2.29+ stores it; glibc {format_glibc_version(KEYED_TCACHE)} is used instead of "
            f"{format_glibc_version(params.glibc_version)}")
    return params, ""


def _tcache_key_issues(reader: ByteReader, params: HeapParams, tcache: TcacheState,
                       walks: Sequence[BinWalk]) -> Tuple[List[Issue], Optional[int]]:
    """Check ``tcache_entry.key`` (glibc 2.29+), which ``tcache_put`` sets on every free.

    glibc 2.29-2.33 store the owning ``tcache_perthread_struct`` address,
    2.34+ a per-process random ``tcache_key`` that all entries share.  Returns
    the issues and the key value entries should carry (``None`` when unknown).
    """
    kind = params.tcache_key_kind
    if kind is None:
        return [], None
    samples = _tcache_keys(reader, params, walks)
    if not samples:
        return [], (tcache.addr if kind == "struct" else None)
    if kind == "struct":
        expected, source = tcache.addr, "the tcache_perthread_struct address"
    else:
        counts: Dict[int, int] = {}
        for _, _, key in samples:
            if key:  # tcache_get clears the key, so 0 never marks a cached entry
                counts[key] = counts.get(key, 0) + 1
        expected = max(sorted(counts), key=lambda key: counts[key]) if counts else 0
        source = "the tcache_key shared by the other entries"
    issues: List[Issue] = []
    for walk, entry, key in samples:
        if key != expected or key == 0:
            issues.append(Issue("tcache_key_mismatch", walk.chunk_of(entry),
                                f"{walk.label} entry {entry:#x} has key {key:#x}; expected {source} {expected:#x}",
                                SEVERITY_WARNING))
    return issues, (expected or None)


def _chunk_states(
    chunks: Sequence[Chunk], members: Dict[int, List[str]], top: Optional[int], tcache_addr: Optional[int],
    posts: FrozenSet[int], fast_limit: int = 0,
) -> Tuple[str, ...]:
    """State of each chunk; ``fast_limit`` > 0 means fastbins were not walked (no arena) up to that size."""
    by_addr = {chunk.addr: chunk for chunk in reversed(chunks)}
    states: List[str] = []
    for chunk in chunks:
        labels = members.get(chunk.addr)
        if top is not None and chunk.addr == top:
            states.append("top")
        elif chunk.addr in posts:
            states.append("fencepost")
        elif labels:
            states.append("free: " + ", ".join(labels))
        elif chunk.is_mmapped:
            states.append("mmapped")
        else:
            nxt = by_addr.get(chunk.addr + chunk.size)
            if nxt is None or nxt is chunk:
                states.append("unknown (next header unreadable)")
            elif nxt.prev_inuse:
                if tcache_addr is not None and chunk.mem == tcache_addr:
                    states.append("in use (tcache_perthread_struct)")
                elif chunk.size <= fast_limit:
                    states.append("in use, or in a fastbin (fastbins were not walked)")
                else:
                    states.append("in use")
            else:
                states.append("free (in no walked bin)")
    return tuple(states)


def _mmapped_note(mp: MallocPar) -> str:
    """What ``mp_`` says about mmapped chunks, which no walk visits (empty when it counts none)."""
    count = mp.values.get("n_mmaps", 0)
    total = mp.values.get("mmapped_mem", 0)
    if not count and not total:
        return ""
    return (f"mp_ reports {count} mmapped chunk(s) ({total:#x} bytes); Heap Lens does not enumerate or check "
            f"mmapped chunks (use Show Chunk on one to decode it)")


def _memory_notes(memory: object, regions: Sequence[HeapRegion]) -> List[str]:
    if not isinstance(memory, PagedMemory):
        return []
    notes = []
    if memory.budget_stop is not None:
        notes.append(f"the read budget of {memory.budget:#x} bytes was used up: memory at {memory.budget_stop:#x} "
                     f"and above was not read (raise heap_lens.maxReadBytes)")
    holes = memory.short_reads
    if holes:
        shown = ", ".join(f"{addr:#x}" for addr in holes[:8])
        more = f" and {len(holes) - 8} more" if len(holes) > 8 else ""
        notes.append(f"{len(holes)} read(s) came back short; memory is unreadable from {shown}{more}")
    return notes


def _settle_tcache_count(tcache: TcacheState, tcache_count: int, count_source: str,
                         notes: List[str]) -> Tuple[TcacheState, int, str]:
    inferred = _infer_tcache_count(tcache, tcache_count)
    if inferred is None or inferred == tcache_count:
        return tcache, tcache_count, count_source
    notes.append(f"tcache_count {inferred} read off num_slots[] of the empty tcache bins (the glibc default is "
                 f"{tcache_count})")
    return replace(tcache, tcache_count=inferred), inferred, "num_slots[] of the empty tcache bins"


def _linking_mode(reader: ByteReader, params: HeapParams, opts: AnalysisOptions, tcache: Optional[TcacheState],
                  live: Optional[Arena]) -> Tuple[bool, str]:
    if opts.safe_linking is not None:
        return opts.safe_linking, SOURCE_OPTION
    p = params.ptrsize
    samples: List[Tuple[int, int, int]] = []
    if tcache is not None:
        samples.extend((head, 0, 2 * p) for head in tcache.entries if head)
    if live is not None:
        samples.extend((head, 2 * p, 0) for head in live.fastbins if head)
    inferred = infer_safe_linking(reader, params, samples)
    if inferred is None:
        return params.safe_linking, SOURCE_VERSION
    return inferred, SOURCE_INFERRED


class _Budget:
    """Free-list entries one analysis may still walk: ``max_chain`` is shared by all of its lists.

    Each walk may take what is left; a non-empty list met after the budget
    is used up is not walked and only counted in :attr:`skipped`.  (Without
    a shared budget a crafted snapshot whose list heads all point into one
    long chain multiplies the work by the number of lists.)
    """

    __slots__ = ("total", "left", "skipped")

    def __init__(self, total: int) -> None:
        self.total = total
        self.left = total
        self.skipped = 0

    def take(self, walk: BinWalk) -> BinWalk:
        self.left -= len(walk.entries)
        return walk


def _tcache_walks(reader: ByteReader, params: HeapParams, tcache: Optional[TcacheState], mode: bool,
                  ticker: Ticker, budget: _Budget) -> List[BinWalk]:
    walks: List[BinWalk] = []
    if tcache is None:
        return walks
    for index, head in enumerate(tcache.entries):
        expected = tcache.expected_length(index)
        if not head and expected == 0:
            continue
        if head and budget.left <= 0:
            budget.skipped += 1
            continue
        # an empty list (head NULL, count not 0) reads nothing and is still checked against its count
        walks.append(budget.take(tcache_chain(reader, params, head, index=index, safe_linking=mode,
                                              max_entries=max(budget.left, 1), expected_count=expected,
                                              slot_addr=tcache.slot_addr(index), count_field=tcache.counts[index],
                                              count_kind=tcache.count_kind, progress=ticker)))
    return walks


def _arena_walks(reader: ByteReader, params: HeapParams, live: Optional[Arena], mode: bool,
                 ticker: Ticker, budget: _Budget) -> List[BinWalk]:
    walks: List[BinWalk] = []
    if live is None or live.layout is None:
        return walks
    p = params.ptrsize
    for index, head in enumerate(live.fastbins):
        if not head:
            continue
        if budget.left <= 0:
            budget.skipped += 1
            continue
        walks.append(budget.take(fastbin_chain(reader, params, head, index=index, safe_linking=mode,
                                               max_entries=budget.left,
                                               slot_addr=live.addr + live.layout.fastbins + index * p,
                                               progress=ticker)))
    for index in range(1, NBINS):
        if live.bin_is_empty(index):
            continue
        if budget.left <= 0:
            budget.skipped += 1
            continue
        walks.append(budget.take(bin_chain(reader, params, live.bin_header(index), index=index,
                                           max_entries=budget.left, progress=ticker)))
    return walks


def _cap_issues(issues: Sequence[Issue], notes: List[str]) -> Tuple[Issue, ...]:
    """At most :data:`MAX_ISSUES_PER_KIND` issues of each kind, in address order; a note per kind cut short."""
    limit = MAX_ISSUES_PER_KIND
    seen: Dict[str, int] = {}
    kept: List[Issue] = []
    for issue in issues:
        count = seen.get(issue.kind, 0)
        seen[issue.kind] = count + 1
        if count < limit:
            kept.append(issue)
    for kind in sorted(seen):
        dropped = seen[kind] - limit
        if dropped > 0:
            notes.append(f"{dropped} more {kind} issue(s) were dropped: a report keeps at most {limit} issues of "
                         f"one kind (the lowest addresses)")
    return tuple(kept)


def _tcache_plausible(reader: ByteReader, params: HeapParams, state: TcacheState,
                      segments: Sequence[Tuple[int, int]]) -> bool:
    """Does ``state`` look like a live ``tcache_perthread_struct`` (used when searching for one)?"""
    used = 0
    for count, head in zip(state.counts, state.entries):
        if head:
            used += 1
            if not params.aligned(head) or not any(start <= head < end for start, end in segments):
                return False
            if state.slots and count >= state.tcache_count:
                return False
            if not state.slots and not 0 < count <= max(state.tcache_count, 1) * 4:
                return False
        elif state.slots and count != state.tcache_count:
            return False
        elif not state.slots and count:
            return False
    return used > 0 or state.slots


def _search_tcache(reader: ByteReader, params: HeapParams, walk: HeapWalk, model: Tuple[int, int, bool],
                   tcache_count: int, notes: List[str], ticker: Ticker) -> Optional[TcacheState]:
    """Find the ``tcache_perthread_struct`` among the walked chunks.

    glibc 2.43+ allocates it at the first ``free()`` (or the first small-bin
    request), so it need not be the heap's first chunk; threads that share an
    arena also keep their tcaches in it.  The first plausible chunk of the
    struct's size is used; other candidates are listed in the notes.  The
    search stops after :data:`TCACHE_CANDIDATES` plausible ones.
    """
    nbins, width, slots = model
    size = params.tcache_chunk_size(nbins, width)
    found: List[TcacheState] = []
    checked = 0
    for chunk in walk.chunks:
        if chunk.size != size or chunk.is_mmapped:
            continue
        checked += 1
        ticker.tick(checked, "chunks checked for a tcache_perthread_struct")
        try:
            state = read_tcache(reader, params, chunk.mem, nbins=nbins, counts_size=width, slots=slots,
                                tcache_count=tcache_count)
        except ParseError:
            continue
        if slots:
            inferred = _infer_tcache_count(state, tcache_count)
            if inferred is not None:
                state = replace(state, tcache_count=inferred)
        if _tcache_plausible(reader, params, state, walk.segments):
            found.append(state)
            if len(found) == TCACHE_CANDIDATES:
                break
    if not found:
        return None
    first = found[0]
    notes.append(f"tcache_perthread_struct found at {first.addr:#x}: the chunk of size {size:#x} at "
                 f"{first.addr - 2 * params.ptrsize:#x} holds one (it is not the heap's first chunk; glibc 2.43+ "
                 f"allocates it at the first free())")
    if len(found) > 1:
        others = ", ".join(f"{state.addr:#x}" for state in found[1:TCACHE_CANDIDATES])
        notes.append(f"other tcache_perthread_struct candidates (tcaches of other threads?): {others}; inspect them "
                     f"with 'Inspect tcache_perthread_struct Here'")
    return first


# --- the analysis ---------------------------------------------------------------------


def analyze_heap(
    data: object,
    heap_start: Optional[int] = None,
    *,
    arena_addr: Optional[int] = None,
    tcache_addr: Optional[int] = None,
    options: Optional[AnalysisOptions] = None,
    base: int = 0,
    main_arena: Optional[int] = None,
    mp_addr: Optional[int] = None,
    global_max_fast_addr: Optional[int] = None,
    discover: bool = False,
    progress: object = None,
) -> HeapReport:
    """Analyse a heap snapshot.

    ``data`` is a :class:`~.memory.Memory` (or :class:`~.memory.PagedMemory`)
    or a bytes-like image mapped at ``base``.  ``heap_start`` is the first
    chunk of the heap, or the ``heap_info`` at the start of a thread heap.
    ``arena_addr`` is the ``malloc_state`` that owns it; when it is not given,
    a thread heap's ``heap_info.ar_ptr`` is used, else ``main_arena``.
    ``main_arena`` (the symbol, if known) tells main and thread arenas apart,
    ``mp_addr`` locates ``mp_`` (``sbrk_base``, ``tcache_count``) and
    ``global_max_fast_addr`` the ``global_max_fast`` variable.  ``tcache_addr``
    is the ``tcache_perthread_struct`` (by default the user data of the first
    chunk when that chunk has the size of a tcache struct).  With
    ``discover``, an arena without a heap start has its heap(s) located and
    walked too.  ``progress`` receives stage descriptions and may cancel
    (:class:`~.errors.AnalysisCancelled`).  At least one address is
    required; only invalid arguments raise :class:`~.errors.ParseError`.
    """
    return _analyze_heap(data, heap_start, arena_addr=arena_addr, tcache_addr=tcache_addr, options=options,
                         base=base, main_arena=main_arena, mp_addr=mp_addr, global_max_fast_addr=global_max_fast_addr,
                         discover=discover, progress=progress, scan_budget=_ScanBudget())


def _analyze_heap(
    data: object,
    heap_start: Optional[int] = None,
    *,
    arena_addr: Optional[int] = None,
    tcache_addr: Optional[int] = None,
    options: Optional[AnalysisOptions] = None,
    base: int = 0,
    main_arena: Optional[int] = None,
    mp_addr: Optional[int] = None,
    global_max_fast_addr: Optional[int] = None,
    discover: bool = False,
    progress: object = None,
    scan_budget: _ScanBudget,
) -> HeapReport:
    """:func:`analyze_heap` with a resynchronisation scan budget the caller may share between analyses."""
    opts = AnalysisOptions() if options is None else options
    if not isinstance(opts, AnalysisOptions):
        raise ParseError(f"options must be AnalysisOptions, not {type(opts).__name__}")
    if not isinstance(discover, bool):
        raise ParseError("discover must be a bool")
    ticker = as_ticker(progress)
    params = opts.params
    memory = as_memory(data, base)
    reader = ByteReader(memory, params.ptrsize, params.endian)
    mask = params.ptr_mask
    heap_start = _optional_address("heap_start", heap_start, mask)
    arena_addr = _optional_address("arena_addr", arena_addr, mask)
    tcache_addr = _optional_address("tcache_addr", tcache_addr, mask)
    main_arena = _optional_address("main_arena", main_arena, mask)
    mp_addr = _optional_address("mp_addr", mp_addr, mask)
    global_max_fast_addr = _optional_address("global_max_fast_addr", global_max_fast_addr, mask)
    if heap_start is None and arena_addr is None and tcache_addr is None and not (discover and main_arena is not None):
        raise ParseError("nothing to analyse: pass heap_start, arena_addr or tcache_addr")
    heap_max = opts.heap_max_size or params.default_heap_max_size
    p = params.ptrsize
    issues: List[Issue] = []
    notes: List[str] = list(opts.setting_notes)
    version_source = opts.version_source

    # 1. which arena
    ticker.report("locating the arena")
    hint = _thread_hint(reader, params, heap_start, heap_max) if heap_start is not None else None
    chosen, arena_source = arena_addr, "given" if arena_addr is not None else ""
    if chosen is None and hint is not None:
        chosen, arena_source = hint.info.ar_ptr, f"heap_info.ar_ptr at {hint.heap:#x}"
        notes.append(f"{hint.how}: the heap belongs to the thread arena {chosen:#x} named by its heap_info")
    elif chosen is None and main_arena is not None and (heap_start is not None or discover):
        chosen, arena_source = main_arena, "main_arena"
    elif chosen is not None and hint is not None and hint.info.ar_ptr != chosen:
        notes.append(f"{hint.how}, and its heap_info names the arena {hint.info.ar_ptr:#x}, not the arena "
                     f"{chosen:#x} that was given")

    # 2. layout check and the arena itself
    layout: Optional[LayoutCheck] = None
    if chosen is not None and opts.auto_layout:
        layout = check_layout(reader, params, chosen, prefer_version=opts.trust_version)
        if layout.changed:
            params = layout.params
            notes.append(layout.note)
            version_source = "the malloc_state layout check"
            reader = ByteReader(memory, params.ptrsize, params.endian)
    arena: Optional[Arena] = None
    if chosen is not None:
        try:
            arena = read_arena(reader, params, chosen)
        except ParseError as exc:
            issues.append(Issue("arena_unreadable", chosen, str(exc)))
    live = arena if arena is not None and arena.is_initialized else None
    if arena is not None and live is None:
        notes.append(f"the arena at {arena.addr:#x} is not initialised yet (no allocation has happened)")
    kind = _arena_kind(params, arena, chosen, main_arena, heap_max)
    if kind == ARENA_THREAD and chosen is not None:
        params, note = _heap_info_version(params, chosen, heap_max, layout, decoded=arena is not None)
        if note:
            notes.append(note)
            version_source = "the position of the arena after its heap_info"
            reader = ByteReader(memory, params.ptrsize, params.endian)

    # 3. regions to walk
    ticker.report("locating the heap")
    regions: List[HeapRegion] = []
    if kind == ARENA_THREAD and live is not None:
        # Every walked region costs at least one unit of the chunk budget, so more heaps than
        # max_chunks could never be walked: do not read (and report on) more heap_info headers.
        found, problems = arena_heaps(reader, params, live.addr, live.top, heap_max,
                                      max_heaps=min(DEFAULT_MAX_HEAPS, max(1, opts.max_chunks)))
        for problem_kind, addr, detail in problems:
            severity = SEVERITY_WARNING if problem_kind == "heap_info_cycle" else SEVERITY_ERROR
            issues.append(Issue(problem_kind, addr, detail, severity))
        regions = found
        if heap_start is not None and not any(
                region.heap_info is not None and region.heap_info.addr <= heap_start < region.heap_info.end
                for region in regions):
            start = heap_start
            if hint is not None and heap_start == hint.heap:
                start = (thread_first_chunk(params, hint.info.ar_ptr) if hint.heap + hint.info.struct_size ==
                         hint.info.ar_ptr else hint.heap + hint.info.struct_size)
            regions.insert(0, HeapRegion(start, None, None, "the given heap start"))
            notes.append(f"the heap start {heap_start:#x} is not inside any heap of the arena {live.addr:#x}; it "
                         f"was walked as given")
        if regions:
            notes.append(f"thread arena {live.addr:#x}: walked {len(regions)} heap(s) found through heap_info")
    elif heap_start is not None:
        start = heap_start
        if hint is not None and heap_start == hint.heap:
            if hint.heap + hint.info.struct_size == hint.info.ar_ptr:
                start = thread_first_chunk(params, hint.info.ar_ptr)
            else:
                start = hint.heap + hint.info.struct_size
            notes.append(f"the walk starts at the first chunk {start:#x}, after the heap_info"
                         + (" and the malloc_state" if hint.heap + hint.info.struct_size == hint.info.ar_ptr else ""))
        elif start % 4096 == 0 and params.misaligned_chunk(start):
            # A page-aligned mapping start whose first chunk glibc shifts so that the user
            # pointer is aligned (i386: MALLOC_ALIGNMENT 16 with an 8-byte header).
            corrected = params.first_chunk_at(start)
            if corrected <= mask:
                notes.append(f"heap start moved from {start:#x} to {corrected:#x}: glibc aligns the first "
                             f"chunk's user pointer to {params.malloc_alignment} bytes")
                start = corrected
        regions = [HeapRegion(start, None, None, "the given heap start")]
    elif discover and live is not None:
        mp_for_start = None
        if mp_addr is not None:
            try:
                mp_for_start = read_malloc_par(reader, params, mp_addr)
            except ParseError:
                mp_for_start = None
        found_start = main_heap_start(reader, params, live, mp_for_start)
        if found_start is not None:
            regions = [HeapRegion(found_start[0], None, None, found_start[1])]
            notes.append(f"main heap located at {found_start[0]:#x} from {found_start[1]}")
        else:
            notes.append(f"the heap of the arena {live.addr:#x} could not be located (its top chunk "
                         f"{live.top:#x} is not readable)")

    # 4. tcache layout from the first chunk, then mp_
    tcache_model: Optional[Tuple[int, int, bool]] = None
    probe = None
    if tcache_addr is not None and reader.contains(tcache_addr - 2 * p, 2 * p) and tcache_addr >= 2 * p:
        probe = read_chunk(reader, tcache_addr - 2 * p)
    elif tcache_addr is None and regions and reader.contains(regions[0].start, 2 * p):
        probe = read_chunk(reader, regions[0].start)
    if probe is not None:
        tcache_model, adjusted, note = _tcache_model(params, opts, probe.size, layout, decoded=arena is not None)
        if note:
            notes.append(note)
        if adjusted != params:
            params = adjusted
            version_source = "the size of the tcache chunk"
            reader = ByteReader(memory, params.ptrsize, params.endian)
    if tcache_addr is None and tcache_model is not None and probe is not None and params.has_tcache:
        tcache_addr = probe.mem
        notes.append(f"tcache_perthread_struct taken from the first chunk at {probe.addr:#x} (size {probe.size:#x})")
    mp: Optional[MallocPar] = None
    if mp_addr is not None:
        try:
            mp = read_malloc_par(reader, params, mp_addr)
        except ParseError as exc:
            notes.append(f"mp_ at {mp_addr:#x} could not be read: {exc}")
        else:
            problems = mp.problems(params)
            if problems:
                notes.append(f"mp_ at {mp_addr:#x} does not look like malloc_par ({'; '.join(problems)}); ignored")
                mp = None
            else:
                note = _mmapped_note(mp)
                if note:
                    notes.append(note)
    global_max_fast: Optional[int] = None
    if global_max_fast_addr is not None:
        global_max_fast = reader.try_ptr(global_max_fast_addr)
        if global_max_fast is None:
            notes.append(f"global_max_fast at {global_max_fast_addr:#x} could not be read")

    count_source = ""
    if opts.tcache_count is not None:
        tcache_count, count_source = opts.tcache_count, "setting"
    elif mp is not None and mp.tcache_count is not None:
        tcache_count, count_source = mp.tcache_count, f"mp_.tcache_count at {mp.addr:#x}"
    else:
        tcache_count = params.tcache_fill_count
        count_source = f"glibc {format_glibc_version(params.glibc_version)} default"
    model = tcache_model if tcache_model is not None else (
        opts.tcache_bins or params.tcache_nbins, params.tcache_counts_size, params.tcache_uses_slots)
    tcache: Optional[TcacheState] = None
    if tcache_addr is not None:
        try:
            tcache = read_tcache(reader, params, tcache_addr, nbins=model[0], counts_size=model[1], slots=model[2],
                                 tcache_count=tcache_count)
        except ParseError as exc:
            issues.append(Issue("tcache_unreadable", tcache_addr, str(exc)))
        if tcache is not None and tcache.slots and opts.tcache_count is None and mp is None:
            tcache, tcache_count, count_source = _settle_tcache_count(tcache, tcache_count, count_source, notes)

    # 5. safe-linking and free lists: one entry budget for every list
    mode, source = _linking_mode(reader, params, opts, tcache, live)
    ticker.report("walking the free lists")
    budget = _Budget(opts.max_chain)
    walks = _tcache_walks(reader, params, tcache, mode, ticker, budget)
    walks += _arena_walks(reader, params, live, mode, ticker, budget)

    # 6. heap walks
    ticker.report("walking the chunks")
    known = sorted({addr for walk in walks for addr in walk.chunk_addrs}
                   | ({live.top, live.last_remainder} - {0} if live is not None else set()))
    region_walks: List[HeapWalk] = []
    remaining = opts.max_chunks
    top_addr = live.top if live is not None else None
    for region in regions:
        if remaining <= 0:
            break
        walked, walk_issues, walk_notes = _walk_region(reader, params, region, top=top_addr, max_chunks=remaining,
                                                       known=known, resync=opts.resync, ticker=ticker,
                                                       scan_budget=scan_budget)
        # A region that ends before its first chunk header still costs one unit, so that a chain of
        # thousands of empty heap regions cannot be walked for free.
        remaining -= max(1, len(walked.chunks))
        region_walks.append(walked)
        issues.extend(walk_issues)
        notes.extend(walk_notes)
        more_issues, more_notes = _region_issues(walked, region, bool(walked.gaps))
        issues.extend(more_issues)
        notes.extend(more_notes)
    unwalked = len(regions) - len(region_walks)
    if unwalked > 0:
        # A walk can end at a fencepost (or another stop) with exactly the budget used, so the
        # regions after it would be dropped without the chunk_limit issue a WALK_LIMIT stop gives.
        notes.append(f"the chunk budget heap_lens.maxChunks ({opts.max_chunks}) was used up; at least {unwalked} "
                     f"heap region(s) were not walked")
        if not any(issue.kind == "chunk_limit" for issue in issues):
            issues.append(Issue("chunk_limit", regions[len(region_walks)].start,
                                f"the chunk budget heap_lens.maxChunks ({opts.max_chunks}) was used up; at least "
                                f"{unwalked} heap region(s) were not walked", SEVERITY_WARNING))
    walk: Optional[HeapWalk] = None
    if region_walks:
        walk = region_walks[0] if len(region_walks) == 1 else merge_walks(region_walks)
    if live is not None and region_walks:
        top_issues, top_notes = _top_issues(params, opts, live, region_walks, reader)
        issues.extend(top_issues)
        notes.extend(top_notes)
    if tcache is None and tcache_addr is None and walk is not None and params.has_tcache:
        found_tcache = _search_tcache(reader, params, walk, model, tcache_count, notes, ticker)
        if found_tcache is not None:
            tcache, tcache_addr = found_tcache, found_tcache.addr
            if tcache.slots and opts.tcache_count is None and mp is None:
                tcache, tcache_count, count_source = _settle_tcache_count(tcache, tcache_count, count_source, notes)
            arena_lists = [walk_ for walk_ in walks if walk_.kind != KIND_TCACHE]
            rewalk = False
            if source == SOURCE_VERSION:
                new_mode, new_source = _linking_mode(reader, params, opts, tcache, live)
                rewalk = new_mode != mode
                mode, source = new_mode, new_source
            # The tcache lists come first, from a fresh budget.  The arena lists walked before
            # are kept only when they fit in what is left and none was cut short or skipped,
            # so that the result is the same as walking them again.
            fresh = _Budget(opts.max_chain)
            tcache_lists = _tcache_walks(reader, params, tcache, mode, ticker, fresh)
            kept = sum(len(walk_.entries) for walk_ in arena_lists)
            if rewalk or budget.left <= 0 or kept >= fresh.left:
                arena_lists = _arena_walks(reader, params, live, mode, ticker, fresh)
            else:
                fresh.left -= kept
            walks = tcache_lists + arena_lists
            budget = fresh
    if budget.skipped:
        notes.append(f"the free-list budget heap_lens.maxChainLength ({budget.total} entries for all lists "
                     f"together) was used up; {budget.skipped} non-empty list(s) were not walked")
        owner = tcache.addr if tcache is not None else (live.addr if live is not None else 0)
        issues.append(Issue("chain_limit", owner,
                            f"the free lists hold more than {budget.total} entries (heap_lens.maxChainLength, for all "
                            f"lists together); {budget.skipped} non-empty list(s) were not walked: their entries are "
                            f"not checked, and the chunks only they hold show as in use or as free in no walked bin",
                            SEVERITY_WARNING))

    # 7. consistency
    ticker.report("checking consistency")
    params, key_note = _key_version(reader, params, opts, tcache, walks, layout, decoded=arena is not None)
    if key_note:
        notes.append(key_note)
        version_source = "the key field of the tcache entries"
    chunks = walk.chunks if walk is not None else ()
    top: Optional[int] = top_addr
    if top is None and walk is not None and walk.status == WALK_END and chunks:
        top = chunks[-1].addr
        notes.append(f"no usable arena: the last chunk {top:#x}, which ends at the end of the mapped heap, "
                     f"is treated as the top chunk")
    posts = fenceposts(chunks, params) | (walk.fenceposts if walk is not None else frozenset())
    issues.extend(check_consistency(
        chunks, walks, params=params, top=top, complete=live is not None and not budget.skipped,
        arena_kind=kind if live is not None else None,
        system_mem=live.system_mem if live is not None and live.system_mem else None,
        fencepost_addrs=posts, tcache_count=tcache_count if tcache is not None else None,
        tcache_bins=tcache.nbins if tcache is not None else None,
    ))
    tcache_key: Optional[int] = None
    if tcache is not None:
        key_issues, tcache_key = _tcache_key_issues(reader, params, tcache, walks)
        issues.extend(key_issues)
    ring: Tuple[int, ...] = ()
    ring_status = ""
    if live is not None:
        issues.extend(_arena_state_issues(params, live, walks, walk, reader, global_max_fast))
        ring, ring_status, _ = arena_ring(reader, params, live.addr)
    if chosen is None and walk is not None:  # only walked chunks can be misread as in use
        notes.append("no arena given: the fastbins and the unsorted, small and large bins were not walked, so "
                     "chunks held only by them show as in use")
    notes.extend(_memory_notes(memory, regions))
    members = _membership(walks)
    fast_limit = params.default_max_fast if chosen is None and params.has_fastbins else 0
    states = _chunk_states(chunks, members, top, tcache.addr if tcache is not None else None, posts, fast_limit)
    kept_issues = _cap_issues(sort_issues(issues), notes)
    return HeapReport(
        params=params,
        options=opts,
        heap_start=regions[0].start if regions else heap_start,
        walk=walk,
        arena_addr=chosen,
        arena=arena,
        tcache_addr=tcache_addr,
        tcache=tcache,
        bins=tuple(walks),
        safe_linking=mode,
        safe_linking_source=source,
        issues=kept_issues,
        notes=tuple(notes),
        chunk_states=states,
        arena_kind=kind,
        arena_source=arena_source,
        heaps=tuple(regions),
        mp=mp,
        tcache_count=tcache_count if tcache is not None else None,
        tcache_count_source=count_source if tcache is not None else "",
        global_max_fast=global_max_fast,
        layout=layout,
        version_source=version_source,
        ring=ring,
        ring_status=ring_status,
        tcache_key=tcache_key,
    )


def analyze_arenas(
    data: object,
    main_arena: int,
    *,
    options: Optional[AnalysisOptions] = None,
    base: int = 0,
    mp_addr: Optional[int] = None,
    global_max_fast_addr: Optional[int] = None,
    max_arenas: int = 256,
    progress: object = None,
) -> ArenaSet:
    """Analyse every arena of the ``main_arena.next`` ring, each with its heap(s).

    ``max_chunks`` and ``max_chain`` of the options are budgets for the whole
    ring: each arena gets what the arenas before it left (every walked heap
    region costs at least one chunk).  When either is used up, or the arenas
    analysed hold :data:`MAX_ISSUES_PER_SET` issues, the remaining arenas are
    not analysed and the last report says so (arenas whose ``top`` points
    into the same heap would otherwise walk it again and again).
    """
    opts = AnalysisOptions() if options is None else options
    if not isinstance(opts, AnalysisOptions):
        raise ParseError(f"options must be AnalysisOptions, not {type(opts).__name__}")
    ticker = as_ticker(progress)
    memory = as_memory(data, base)
    params = opts.params
    main_arena = check_int("main_arena", main_arena, 0, params.ptr_mask)
    max_arenas = check_int("max_arenas", max_arenas, 1, 4096)
    reader = ByteReader(memory, params.ptrsize, params.endian)
    if opts.auto_layout:
        layout = check_layout(reader, params, main_arena, prefer_version=opts.trust_version)
        if layout.changed:
            params = layout.params
            reader = ByteReader(memory, params.ptrsize, params.endian)
            opts = replace(opts, glibc_version=params.glibc_version, malloc_alignment=params.malloc_alignment,
                           version_source=f"the malloc_state layout check of main_arena ({layout.note})")
    ring, status, detail = arena_ring(reader, params, main_arena, max_arenas=max_arenas)
    if not ring:
        ring = (main_arena,)
    reports: List[HeapReport] = []
    scan_budget = _ScanBudget()
    chunks_left, entries_left, issues_left = opts.max_chunks, opts.max_chain, MAX_ISSUES_PER_SET
    for position, addr in enumerate(ring):
        if reports and (chunks_left <= 0 or entries_left <= 0 or issues_left <= 0):
            if chunks_left <= 0 or entries_left <= 0:
                note = (f"the chunk/free-list budget (heap_lens.maxChunks / heap_lens.maxChainLength, shared by all "
                        f"arenas) was used up after arena {position} of {len(ring)}; the remaining arenas were not "
                        f"analysed")
            else:
                note = (f"the issue budget ({MAX_ISSUES_PER_SET} issues, shared by all arenas) was used up after "
                        f"arena {position} of {len(ring)} (the arenas analysed hold {MAX_ISSUES_PER_SET - issues_left} "
                        f"issues); the remaining arenas were not analysed")
            reports[-1] = replace(reports[-1], notes=tuple(reports[-1].notes) + (note,))
            break
        ticker.report(f"arena {position + 1} of {len(ring)} at {addr:#x}")
        report = _analyze_heap(memory, arena_addr=addr, options=replace(opts, max_chunks=chunks_left,
                                                                         max_chain=entries_left),
                               main_arena=main_arena, mp_addr=mp_addr if addr == main_arena else None,
                               global_max_fast_addr=global_max_fast_addr, discover=True, progress=ticker,
                               scan_budget=scan_budget)
        chunks_left -= max(len(report.chunks), len(report.heaps))  # an empty heap region costs one chunk
        entries_left -= sum(len(walk.entries) for walk in report.bins)
        issues_left -= len(report.issues)
        source = "main_arena" if addr == main_arena else f"main_arena.next ring, arena {position + 1}"
        reports.append(replace(report, arena_source=source))
    return ArenaSet(main_arena=main_arena, ring=ring, ring_status=status, ring_detail=detail,
                    reports=tuple(reports), params=params)
