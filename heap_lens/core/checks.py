"""Heap consistency checks.

:func:`check_consistency` cross-checks a list of parsed chunks against the
free lists that reference them, in the spirit of glibc's own integrity
checks (``malloc_printerr``), and returns :class:`Issue` records sorted by
address.  Issue kinds:

``invalid_size``          chunk size below ``MINSIZE``, or not below the arena's ``system_mem``
``misaligned_size``       chunk size not a multiple of ``MALLOC_ALIGNMENT``
``misaligned_chunk``      user pointer of a chunk or bin entry not aligned
``prev_inuse_mismatch``   ``PREV_INUSE`` disagrees with the free state of the previous chunk
``prev_size_mismatch``    ``prev_size`` of a chunk after a free chunk differs from that chunk's size
``adjacent_free_chunks``  a chunk in a regular bin borders another one, or the top chunk (glibc merges them)
``double_free``           chunk linked into several free lists, or a list looping back on itself
``corrupted_fd``          forward link (``fd``/``next``) unreadable, or NULL inside a circular bin
``corrupted_bk``          ``bk`` link not pointing at the previous node
``corrupted_fd_nextsize`` large-bin ``fd_nextsize`` skip-list link wrong
``corrupted_bk_nextsize`` large-bin ``bk_nextsize`` skip-list link wrong
``bin_size_mismatch``     chunk size does not belong to the bin holding it
``largebin_order``        large bin not sorted by decreasing size along ``fd``
``tcache_order``          large tcache bin (glibc 2.42+) not sorted by increasing size
``tcache_count_mismatch`` ``counts[i]``/``num_slots[i]`` disagrees with the length of tcache bin ``i``
``tcache_count_exceeded`` a tcache bin holds more than ``mp_.tcache_count`` entries (warning)
``non_main_arena_mismatch`` ``NON_MAIN_ARENA`` flag disagrees with the arena that owns the chunk
``mmapped_in_arena``      an ``IS_MMAPPED`` chunk inside an arena heap or in a free list
``chain_limit``           free list longer than the walk limit (warning)
``orphan_bin_entry``      bin entry inside the heap that does not start a walked chunk
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Tuple

from .bins import (
    KIND_BIN,
    KIND_FASTBIN,
    KIND_LARGEBIN,
    KIND_SMALLBIN,
    KIND_TCACHE,
    KIND_UNSORTED,
    STATUS_CYCLE,
    STATUS_LIMIT,
    STATUS_NULL,
    STATUS_UNMAPPED,
    BinWalk,
    TcacheWalk,
)
from .chunk import Chunk, is_fencepost_pair
from .errors import ParseError
from .memory import check_int
from .params import IS_MMAPPED, NON_MAIN_ARENA, TCACHE_SMALL_BINS, HeapParams

__all__ = (
    "ARENA_MAIN",
    "ARENA_THREAD",
    "CHECK_KINDS",
    "SEVERITY_ERROR",
    "SEVERITY_WARNING",
    "Issue",
    "check_consistency",
    "fenceposts",
    "sort_issues",
)

SEVERITY_ERROR = "error"
SEVERITY_WARNING = "warning"

ARENA_MAIN = "main"
ARENA_THREAD = "thread"

CHECK_KINDS = (
    "invalid_size",
    "misaligned_size",
    "misaligned_chunk",
    "prev_inuse_mismatch",
    "prev_size_mismatch",
    "adjacent_free_chunks",
    "double_free",
    "corrupted_fd",
    "corrupted_bk",
    "corrupted_fd_nextsize",
    "corrupted_bk_nextsize",
    "bin_size_mismatch",
    "largebin_order",
    "tcache_order",
    "tcache_count_mismatch",
    "tcache_count_exceeded",
    "non_main_arena_mismatch",
    "mmapped_in_arena",
    "chain_limit",
    "orphan_bin_entry",
)

FAST_KINDS = frozenset({KIND_FASTBIN, KIND_TCACHE})
REGULAR_KINDS = frozenset({KIND_UNSORTED, KIND_SMALLBIN, KIND_LARGEBIN, KIND_BIN})
_LABEL_RE = re.compile(r"(fastbin|tcache|smallbin|largebin|bin)\[(\d{1,4})\]", re.ASCII)


@dataclass(frozen=True)
class Issue:
    """One finding: ``kind`` (see :data:`CHECK_KINDS`), the address it concerns and a description."""

    kind: str
    addr: int
    detail: str
    severity: str = SEVERITY_ERROR

    def to_dict(self) -> Dict[str, object]:
        return {"kind": self.kind, "addr": self.addr, "detail": self.detail, "severity": self.severity}


def sort_issues(issues: Iterable[Issue]) -> List[Issue]:
    """Deduplicate and order issues by address, kind and detail (deterministic)."""
    unique = {(issue.addr, issue.kind, issue.detail, issue.severity): issue for issue in issues}
    return [unique[key] for key in sorted(unique)]


@dataclass(frozen=True)
class _BinView:
    label: str
    kind: str
    index: Optional[int]
    chunks: Tuple[int, ...]
    sizes: Tuple[Optional[int], ...]
    walk: Optional[BinWalk]


def _parse_label(label: str) -> Tuple[str, Optional[int]]:
    if label == KIND_UNSORTED:
        return KIND_UNSORTED, 1
    match = _LABEL_RE.fullmatch(label)
    if match is None:
        return "other", None
    return match.group(1), int(match.group(2))


def _coerce_chunks(chunks: object) -> List[Chunk]:
    if chunks is None:
        return []
    if isinstance(chunks, Chunk):
        return [chunks]
    try:
        items = list(chunks)  # type: ignore[call-overload]
    except TypeError:
        raise ParseError("chunks must be an iterable of Chunk objects") from None
    for item in items:
        if not isinstance(item, Chunk):
            raise ParseError(f"chunks must contain Chunk objects, not {type(item).__name__}")
    return items


def _coerce_bins(bins: object) -> List[_BinView]:
    if bins is None:
        return []
    views: List[_BinView] = []
    if isinstance(bins, Mapping):
        for label, addrs in bins.items():
            if not isinstance(label, str):
                raise ParseError(f"bin labels must be strings, not {type(label).__name__}")
            kind, index = _parse_label(label)
            if isinstance(addrs, (str, bytes)) or not isinstance(addrs, Iterable):
                raise ParseError(f"bin {label!r} must map to an iterable of chunk addresses")
            entries = tuple(check_int(f"{label} entry", addr) for addr in addrs)
            views.append(_BinView(label, kind, index, entries, (None,) * len(entries), None))
        return views
    if isinstance(bins, (BinWalk, TcacheWalk)):
        bins = [bins]
    try:
        items = list(bins)  # type: ignore[call-overload]
    except TypeError:
        raise ParseError("bins must be a mapping of label -> chunk addresses or an iterable of BinWalk") from None
    for item in items:
        walks: Sequence[BinWalk]
        if isinstance(item, TcacheWalk):
            walks = item.bins
        elif isinstance(item, BinWalk):
            walks = (item,)
        else:
            raise ParseError(f"bins must contain BinWalk objects, not {type(item).__name__}")
        for walk in walks:
            views.append(_BinView(walk.label, walk.kind, walk.index, walk.chunk_addrs, walk.sizes, walk))
    return views


_KIND_ORDER = (KIND_TCACHE, KIND_FASTBIN, KIND_UNSORTED, KIND_SMALLBIN, KIND_LARGEBIN, KIND_BIN)


def _label_key(label: str) -> Tuple[int, int, str]:
    kind, index = _parse_label(label)
    rank = _KIND_ORDER.index(kind) if kind in _KIND_ORDER else len(_KIND_ORDER)
    return rank, -1 if index is None else index, label


def _labels(labels: Sequence[str]) -> str:
    """Canonical (input order independent) list of labels with repeat counts."""
    counts: Dict[str, int] = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    return ", ".join(label if counts[label] == 1 else f"{label} (x{counts[label]})"
                     for label in sorted(counts, key=_label_key))


def _expected_bin(params: HeapParams, kind: str, index: Optional[int], size: int,
                  tcache_bins: Optional[int] = None) -> Optional[str]:
    """Description of the mismatch when ``size`` does not belong in the bin, else ``None``."""
    if size < params.minsize:
        return f"size {size:#x} is below MINSIZE {params.minsize:#x}"
    if index is None:
        return None
    if kind == KIND_FASTBIN:
        actual = params.fastbin_index(size)
        if actual != index:
            return f"size {size:#x} belongs in fastbin[{actual}]"
    elif kind == KIND_TCACHE:
        nbins = max(tcache_bins or params.tcache_nbins, index + 1)
        actual = params.tcache_index(size, nbins)
        if actual != index:
            where = f"tcache[{actual}]" if actual is not None else "no tcache bin"
            return f"size {size:#x} belongs in {where}"
    elif kind == KIND_SMALLBIN:
        if not params.in_smallbin_range(size):
            return f"size {size:#x} is too large for a small bin (belongs in largebin[{params.largebin_index(size)}])"
        actual = params.smallbin_index(size)
        if actual != index:
            return f"size {size:#x} belongs in smallbin[{actual}]"
    elif kind == KIND_LARGEBIN:
        if params.in_smallbin_range(size):
            return f"size {size:#x} is too small for a large bin (belongs in smallbin[{params.smallbin_index(size)}])"
        actual = params.largebin_index(size)
        if actual != index:
            return f"size {size:#x} belongs in largebin[{actual}]"
    return None


def fenceposts(chunks: Sequence[Chunk], params: HeapParams) -> FrozenSet[int]:
    """Addresses of the chunks that form glibc fencepost pairs (see :func:`~.chunk.is_fencepost_pair`)."""
    by_addr = {chunk.addr: chunk for chunk in reversed(chunks)}
    found = set()
    for chunk in chunks:
        follower = by_addr.get(chunk.addr + chunk.size) if chunk.size else None
        if is_fencepost_pair(params, chunk, follower):
            found.add(chunk.addr)
            found.add(chunk.addr + chunk.size)
    return frozenset(found)


def _count_detail(walk: BinWalk, view: _BinView, count: int, version: Tuple[int, int]) -> str:
    field = f"{walk.count_kind}[{walk.index}]"
    raw = walk.count_field if walk.count_field is not None else walk.expected_count
    implied = "" if walk.count_kind == "counts" else f" (so {walk.expected_count} entries are expected)"
    base = f"{view.label}: {field} is {raw}{implied} but the list holds {count}"
    expected = walk.expected_count or 0
    if count == 0 and expected > 0:
        return (base + "; entries[] is NULL although the struct says entries are cached: the count was "
                "corrupted, or entries were taken without updating it")
    if expected == 0 and count > 0:
        if version >= (2, 30):
            return (base + "; glibc 2.30+ never hands these entries out because it checks the count first "
                    "(typical of a count underflow, or of entries linked in by hand)")
        return (base + "; glibc before 2.30 still hands them out and decrements the count below zero")
    return base


def _walk_issues(view: _BinView, walk: BinWalk, params: HeapParams) -> List[Issue]:
    issues: List[Issue] = []
    link = "next" if walk.kind == KIND_TCACHE else "fd"
    count = len(walk.entries)
    if walk.status == STATUS_CYCLE and walk.bad_value is not None:
        target = walk.chunk_of(walk.bad_value)
        issues.append(Issue("double_free", target,
                            f"{view.label} loops back to chunk {target:#x} after {count} entries"))
    elif walk.status == STATUS_UNMAPPED and walk.bad_value is not None:
        if walk.bad_from is None:
            where = walk.slot_addr if walk.slot_addr is not None else walk.bad_value
            issues.append(Issue("corrupted_fd", where,
                                f"{view.label} head {walk.bad_value:#x} points outside readable memory"))
        else:
            issues.append(Issue("corrupted_fd", walk.chunk_of(walk.bad_from),
                                f"{view.label}: {link} of chunk {walk.chunk_of(walk.bad_from):#x} points to "
                                f"unreadable {walk.bad_value:#x}"))
    elif walk.status == STATUS_NULL and walk.bad_from is not None:
        issues.append(Issue("corrupted_fd", walk.chunk_of(walk.bad_from),
                            f"{view.label}: fd of {walk.bad_from:#x} is NULL inside a circular bin list"))
    elif walk.status == STATUS_LIMIT and walk.bad_from is not None:
        issues.append(Issue("chain_limit", walk.chunk_of(walk.bad_from),
                            f"{view.label}: stopped after {count} entries (walk limit)", SEVERITY_WARNING))
    for node, expected, actual in walk.bk_errors:
        issues.append(Issue("corrupted_bk", node,
                            f"{view.label}: bk of {node:#x} is {actual:#x}, expected {expected:#x}"))
    for kind, node, detail in walk.nextsize_errors:
        issues.append(Issue(kind, node, detail))
    complete = walk.status not in (STATUS_CYCLE, STATUS_UNMAPPED, STATUS_LIMIT)
    where = walk.slot_addr if walk.slot_addr is not None else walk.head
    if walk.kind == KIND_TCACHE and walk.count_kind == "num_slots" and walk.expected_count is None \
            and walk.count_field is not None:
        issues.append(Issue("tcache_count_mismatch", where,
                            f"{view.label}: num_slots[{walk.index}] is {walk.count_field}, more than tcache_count "
                            f"allows; glibc counts num_slots down from mp_.tcache_count"))
    elif walk.expected_count is not None and complete and count != walk.expected_count:
        issues.append(Issue("tcache_count_mismatch", where, _count_detail(walk, view, count, params.glibc_version)))
    return issues


def check_consistency(
    chunks: object,
    bins: object = None,
    *,
    ptrsize: Optional[int] = None,
    malloc_alignment: Optional[int] = None,
    top: Optional[int] = None,
    complete: bool = False,
    params: Optional[HeapParams] = None,
    arena_kind: Optional[str] = None,
    system_mem: Optional[int] = None,
    fencepost_addrs: Optional[Iterable[int]] = None,
    tcache_count: Optional[int] = None,
    tcache_bins: Optional[int] = None,
) -> List[Issue]:
    """Cross-check ``chunks`` against the free lists in ``bins``.

    ``chunks`` is an iterable of :class:`~.chunk.Chunk`.  ``bins`` is either
    an iterable of :class:`~.bins.BinWalk` / :class:`~.bins.TcacheWalk`
    (from the walkers) or a mapping from a label such as ``"fastbin[0]"``,
    ``"tcache[3]"``, ``"unsorted"``, ``"smallbin[5]"`` or ``"largebin[70]"``
    to the *chunk* addresses in that list (labels select the bin-specific
    checks; other labels only take part in the double-free check).

    ``params`` fixes the target (otherwise ``ptrsize`` defaults to that of the
    first chunk or walk and ``malloc_alignment`` to ``2 * ptrsize``, with the
    default glibc version).  ``top`` is the arena's top chunk: glibc does not
    keep its size aligned (it is not on i386) but always keeps its
    ``PREV_INUSE`` bit set.  ``complete`` says that ``bins`` covers every
    regular bin of the arena (empty bins may be left out), so a chunk marked
    free that is in none of them is reported even when no regular bin holds
    anything.  ``arena_kind`` (:data:`ARENA_MAIN` or :data:`ARENA_THREAD`)
    enables the ``NON_MAIN_ARENA`` and ``IS_MMAPPED`` checks of walked chunks,
    ``system_mem`` the size ceiling glibc enforces, ``fencepost_addrs`` adds
    fenceposts found by the walker, and ``tcache_count`` the
    ``mp_.tcache_count`` ceiling.
    """
    chunk_list = _coerce_chunks(chunks)
    views = _coerce_bins(bins)
    top = None if top is None else check_int("top", top)
    if not isinstance(complete, bool):
        raise ParseError(f"complete must be a bool, not {type(complete).__name__}")
    if arena_kind not in (None, ARENA_MAIN, ARENA_THREAD):
        raise ParseError(f"arena_kind must be None, {ARENA_MAIN!r} or {ARENA_THREAD!r}, not {arena_kind!r}")
    system_mem = None if system_mem is None else check_int("system_mem", system_mem)
    tcache_count = None if tcache_count is None else check_int("tcache_count", tcache_count, 0, 0xFFFF)
    if params is None:
        if ptrsize is None:
            if chunk_list:
                ptrsize = chunk_list[0].ptrsize
            elif views and views[0].walk is not None:
                ptrsize = views[0].walk.ptrsize
            else:
                ptrsize = 8
        params = HeapParams(ptrsize=ptrsize, malloc_alignment=malloc_alignment)  # type: ignore[arg-type]
    elif not isinstance(params, HeapParams):
        raise ParseError(f"params must be HeapParams, not {type(params).__name__}")
    issues: List[Issue] = []

    by_addr: Dict[int, Chunk] = {}
    for chunk in chunk_list:
        by_addr.setdefault(chunk.addr, chunk)
    posts = set(fenceposts(chunk_list, params))
    if fencepost_addrs is not None:
        posts.update(check_int("fencepost address", addr) for addr in fencepost_addrs)
    ceiling = system_mem if system_mem else None

    members: Dict[int, List[str]] = {}
    fast: Dict[int, List[str]] = {}
    regular: Dict[int, List[str]] = {}
    for view in views:
        for addr in view.chunks:
            members.setdefault(addr, []).append(view.label)
            if view.kind in FAST_KINDS:
                fast.setdefault(addr, []).append(view.label)
            elif view.kind in REGULAR_KINDS:
                regular.setdefault(addr, []).append(view.label)
    know_regular = complete or any(view.kind in REGULAR_KINDS for view in views)

    for chunk in chunk_list:
        if chunk.addr in posts:
            continue  # glibc's own markers: undersized and, on i386, unaligned by design
        if chunk.size < params.minsize:
            issues.append(Issue("invalid_size", chunk.addr,
                                f"size {chunk.size:#x} is below MINSIZE {params.minsize:#x}"))
        elif ceiling is not None and chunk.addr != top and not chunk.is_mmapped and chunk.size >= ceiling:
            issues.append(Issue("invalid_size", chunk.addr,
                                f"size {chunk.size:#x} is not below the arena's system_mem {ceiling:#x}; glibc aborts "
                                f"with 'free(): invalid next size' or 'malloc(): invalid size (unsorted)'"))
        if chunk.size & params.align_mask and chunk.addr != top:
            issues.append(Issue("misaligned_size", chunk.addr,
                                f"size {chunk.size:#x} is not a multiple of MALLOC_ALIGNMENT {params.malloc_alignment:#x}"))
        if chunk.addr == top and not chunk.prev_inuse:
            issues.append(Issue("prev_inuse_mismatch", chunk.addr,
                                "the top chunk has PREV_INUSE clear; glibc merges free chunks that border top"))
        if params.misaligned_chunk(chunk.addr):
            issues.append(Issue("misaligned_chunk", chunk.addr,
                                f"user pointer {chunk.mem:#x} is not {params.malloc_alignment}-byte aligned"))
        if arena_kind is not None:
            if chunk.is_mmapped:
                issues.append(Issue("mmapped_in_arena", chunk.addr,
                                    "IS_MMAPPED is set on a chunk inside an arena heap: free() would hand it to "
                                    "munmap_chunk() and calloc() would skip zeroing it"))
            if arena_kind == ARENA_MAIN and chunk.non_main_arena:
                issues.append(Issue("non_main_arena_mismatch", chunk.addr,
                                    "NON_MAIN_ARENA is set on a chunk of the main arena: free() would look for a "
                                    "heap_info at heap_for_ptr() of this chunk (House of Mind)"))
            elif (arena_kind == ARENA_THREAD and not chunk.non_main_arena and chunk.addr != top
                  and chunk.addr in fast):
                issues.append(Issue("non_main_arena_mismatch", chunk.addr,
                                    f"NON_MAIN_ARENA is clear on a chunk of a thread arena that is in "
                                    f"{_labels(fast[chunk.addr])}; malloc() would hand it out as a main-arena "
                                    f"chunk and free() would return it to main_arena"))

    if arena_kind == ARENA_THREAD:
        for prev in chunk_list:
            nxt = by_addr.get(prev.addr + prev.size) if prev.size else None
            if (nxt is None or nxt is prev or not nxt.prev_inuse or prev.non_main_arena or prev.is_mmapped
                    or prev.addr == top or prev.addr in posts or prev.addr in members or nxt.addr in posts):
                continue
            issues.append(Issue("non_main_arena_mismatch", prev.addr,
                                "NON_MAIN_ARENA is clear on an in-use chunk of a thread arena; free() would "
                                "return it to main_arena"))

    for prev in chunk_list:
        if prev.is_mmapped or prev.size == 0:
            continue
        nxt = by_addr.get(prev.addr + prev.size)
        if nxt is None or nxt.is_mmapped or nxt is prev:
            continue
        if not nxt.prev_inuse:
            if nxt.prev_size != prev.size:
                issues.append(Issue("prev_size_mismatch", nxt.addr,
                                    f"prev_size {nxt.prev_size:#x} differs from the size {prev.size:#x} "
                                    f"of the free chunk at {prev.addr:#x}"))
            if prev.addr in fast:
                issues.append(Issue("prev_inuse_mismatch", nxt.addr,
                                    f"PREV_INUSE is clear but the previous chunk {prev.addr:#x} is in "
                                    f"{_labels(fast[prev.addr])}, which keeps it set"))
            elif know_regular and prev.addr not in regular:
                issues.append(Issue("prev_inuse_mismatch", nxt.addr,
                                    f"PREV_INUSE is clear but the previous chunk {prev.addr:#x} is not in any "
                                    f"walked bin", SEVERITY_WARNING))
        elif prev.addr in regular:
            issues.append(Issue("prev_inuse_mismatch", nxt.addr,
                                f"PREV_INUSE is set but the previous chunk {prev.addr:#x} is free in "
                                f"{_labels(regular[prev.addr])}"))
        if prev.addr in regular and (nxt.addr in regular or nxt.addr == top):
            neighbour = "the top chunk" if nxt.addr == top else f"free chunk {nxt.addr:#x}"
            issues.append(Issue("adjacent_free_chunks", nxt.addr,
                                f"free chunk {prev.addr:#x} borders {neighbour}; glibc would have merged them"))

    span_lo = min((chunk.addr for chunk in chunk_list), default=0)
    span_hi = max((chunk.addr + chunk.size for chunk in chunk_list), default=0)
    for view in views:
        walk = view.walk
        if walk is not None:
            issues.extend(_walk_issues(view, walk, params))
        previous_size: Optional[int] = None
        flag_bits = walk.flag_bits if walk is not None else ()
        for position, (addr, walked_size) in enumerate(zip(view.chunks, view.sizes)):
            chunk = by_addr.get(addr)
            if chunk is None:
                if params.misaligned_chunk(addr):
                    issues.append(Issue("misaligned_chunk", addr,
                                        f"{view.label} entry {addr:#x} has a misaligned user pointer"))
                if chunk_list and span_lo <= addr < span_hi:
                    issues.append(Issue("orphan_bin_entry", addr,
                                        f"{view.label} entry {addr:#x} does not start a chunk of the walked heap "
                                        f"(overlapping or fake chunk)"))
                bits = flag_bits[position] if position < len(flag_bits) else None
                if bits is not None:
                    if bits & IS_MMAPPED:
                        issues.append(Issue("mmapped_in_arena", addr,
                                            f"{view.label} entry {addr:#x} has IS_MMAPPED set; free() never puts "
                                            f"mmapped chunks in a free list"))
                    if arena_kind == ARENA_MAIN and bits & NON_MAIN_ARENA:
                        issues.append(Issue("non_main_arena_mismatch", addr,
                                            f"{view.label} entry {addr:#x} of the main arena has NON_MAIN_ARENA set"))
            elif chunk.is_mmapped and arena_kind is None:
                issues.append(Issue("mmapped_in_arena", addr,
                                    f"{view.label} entry {addr:#x} has IS_MMAPPED set; free() never puts mmapped "
                                    f"chunks in a free list"))
            size = chunk.size if chunk is not None else walked_size
            if size is None:
                continue
            problem = _expected_bin(params, view.kind, view.index, size, tcache_bins)
            if problem is not None:
                issues.append(Issue("bin_size_mismatch", addr, f"{view.label} holds chunk {addr:#x}: {problem}"))
            elif chunk is None and ceiling is not None and size >= ceiling:
                issues.append(Issue("invalid_size", addr,
                                    f"{view.label} entry {addr:#x} has size {size:#x}, not below the arena's "
                                    f"system_mem {ceiling:#x}; glibc aborts with 'malloc(): invalid size (unsorted)'"))
            if view.kind == KIND_LARGEBIN and previous_size is not None and size > previous_size:
                issues.append(Issue("largebin_order", addr,
                                    f"{view.label}: size {size:#x} follows smaller size {previous_size:#x}"))
            if (view.kind == KIND_TCACHE and view.index is not None and view.index >= TCACHE_SMALL_BINS
                    and previous_size is not None and size < previous_size):
                issues.append(Issue("tcache_order", addr,
                                    f"{view.label}: size {size:#x} follows larger size {previous_size:#x}; large "
                                    f"tcache bins are kept sorted by increasing size"))
            previous_size = size
        if (walk is not None and walk.kind == KIND_TCACHE and tcache_count is not None):
            held = len(walk.entries)
            stated = walk.count_field if walk.count_kind == "counts" else None
            if held > tcache_count or (stated is not None and stated > tcache_count):
                worst = max(held, stated or 0)
                issues.append(Issue("tcache_count_exceeded", walk.slot_addr if walk.slot_addr is not None else walk.head,
                                    f"{view.label} holds {worst} entries but tcache_put() stops at mp_.tcache_count "
                                    f"({tcache_count}); only corruption or a changed tunable explains this",
                                    SEVERITY_WARNING))

    for addr, labels in members.items():
        if len(labels) > 1:
            issues.append(Issue("double_free", addr, f"chunk {addr:#x} is linked into {_labels(labels)}"))
    return sort_issues(issues)
