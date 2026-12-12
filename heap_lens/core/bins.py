"""Free-list walkers: fastbins, regular (unsorted/small/large) bins and the tcache.

* Fastbins are singly linked through ``fd`` (at ``chunk + 2 * SIZE_SZ``) and
  NULL terminated; heads live in ``malloc_state.fastbinsY``.
* Regular bins are circular doubly linked lists through ``fd``/``bk`` whose
  head is the bin's pseudo chunk ``bin_at(av, i)`` inside the arena.
* tcache bins are singly linked through ``tcache_entry.next``; entries and
  links point at user memory (``chunk + 2 * SIZE_SZ``) and the heads live in
  ``tcache_perthread_struct.entries`` next to ``counts``.

Since glibc 2.32 fastbin ``fd`` and tcache ``next`` links are protected
(:mod:`.safe_linking`).  Walks never recurse, stop on cycles, unreadable
links and a configurable length cap, and report why they stopped instead of
raising.

Large bins are also a skip list: the first chunk of each size group links to
the first chunk of the next smaller group through ``fd_nextsize`` (and back
through ``bk_nextsize``), the smallest group wrapping around to the largest;
later chunks of a group keep both links NULL.  :func:`bin_chain` checks that
ring the way glibc's ``unlink_chunk`` and large-bin insertion do.

From glibc 2.42 the tcache has 76 bins and ``tcache_perthread_struct``
holds ``num_slots[]`` (free slots left, counting down from
``mp_.tcache_count``) instead of ``counts[]``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .errors import ParseError
from .memory import ByteReader, Memory, as_memory, check_endian, check_int
from .params import NBINS, NSMALLBINS, SIZE_BITS, TCACHE_BINS_LIMIT, TCACHE_COUNT_LIMIT, HeapParams
from .progress import as_ticker

__all__ = (
    "DEFAULT_MAX_CHAIN",
    "KIND_BIN",
    "KIND_FASTBIN",
    "KIND_LARGEBIN",
    "KIND_SMALLBIN",
    "KIND_TCACHE",
    "KIND_UNSORTED",
    "MAX_CHAIN_LIMIT",
    "STATUS_CYCLE",
    "STATUS_LIMIT",
    "STATUS_NULL",
    "STATUS_OK",
    "STATUS_UNMAPPED",
    "BinWalk",
    "NEXTSIZE_BK",
    "NEXTSIZE_FD",
    "TcacheState",
    "TcacheWalk",
    "bin_chain",
    "bin_kind",
    "bin_label",
    "encode_tcache",
    "fastbin_chain",
    "infer_safe_linking",
    "parse_tcache",
    "read_tcache",
    "tcache_chain",
    "trace_bin",
    "trace_fastbin",
    "trace_tcache",
    "walk_bin",
    "walk_fastbin",
    "walk_tcache",
)

DEFAULT_MAX_CHAIN = 100_000
MAX_CHAIN_LIMIT = 5_000_000

STATUS_OK = "ok"
STATUS_CYCLE = "cycle"
STATUS_UNMAPPED = "unmapped"
STATUS_NULL = "null_link"
STATUS_LIMIT = "limit"

NEXTSIZE_FD = "corrupted_fd_nextsize"
NEXTSIZE_BK = "corrupted_bk_nextsize"

KIND_FASTBIN = "fastbin"
KIND_TCACHE = "tcache"
KIND_UNSORTED = "unsorted"
KIND_SMALLBIN = "smallbin"
KIND_LARGEBIN = "largebin"
KIND_BIN = "bin"


def bin_kind(index: int) -> str:
    """Kind of regular bin ``index``: 1 is unsorted, 2..63 small, 64..127 large."""
    index = check_int("bin index", index, 1, NBINS - 1)
    if index == 1:
        return KIND_UNSORTED
    if index < NSMALLBINS:
        return KIND_SMALLBIN
    return KIND_LARGEBIN


def bin_label(kind: str, index: Optional[int]) -> str:
    """Human readable bin name such as ``"tcache[3]"`` or ``"unsorted"``."""
    if kind == KIND_UNSORTED or index is None:
        return kind
    return f"{kind}[{index}]"


@dataclass(frozen=True)
class BinWalk:
    """One walked free list.

    ``entries`` are the visited nodes in list order: chunk addresses for
    fastbins and regular bins, user pointers (``tcache_entry *``) for tcache
    bins.  ``sizes`` holds each node's chunk size (flags stripped) or
    ``None`` when the size field was unreadable.  ``status`` says why the walk
    ended; for anything but ``"ok"``, ``bad_from`` is the node whose link was
    bad (``None`` when the head pointer itself was bad) and ``bad_value`` the
    offending pointer.  ``bk_errors`` lists ``(node, expected_bk, actual_bk)``
    for doubly linked bins.  ``slot_addr`` is where the head pointer is
    stored, ``expected_count`` the list length the tcache struct implies
    (``counts[i]``, or ``tcache_count - num_slots[i]`` from glibc 2.42) and
    ``count_field`` the raw ``counts[i]``/``num_slots[i]`` value
    (``count_kind`` says which).  ``flag_bits`` holds each node's size-field
    flags (``None`` when unreadable).  For large bins ``nextsize`` holds each
    node's ``(fd_nextsize, bk_nextsize)`` (``None`` when unreadable) and
    ``nextsize_errors`` the ``(kind, address, detail)`` skip-list problems.
    """

    kind: str
    label: str
    index: Optional[int]
    head: int
    entries: Tuple[int, ...]
    sizes: Tuple[Optional[int], ...]
    status: str
    bad_from: Optional[int] = None
    bad_value: Optional[int] = None
    safe_linking: bool = False
    bk_errors: Tuple[Tuple[int, int, int], ...] = ()
    expected_count: Optional[int] = None
    slot_addr: Optional[int] = None
    ptrsize: int = 8
    entry_offset: int = 0
    flag_bits: Tuple[Optional[int], ...] = ()
    nextsize: Tuple[Optional[Tuple[int, int]], ...] = ()
    nextsize_errors: Tuple[Tuple[str, int, str], ...] = ()
    nextsize_ring: Tuple[int, ...] = ()
    count_field: Optional[int] = None
    count_kind: str = "counts"

    @property
    def ok(self) -> bool:
        return self.status == STATUS_OK and not self.bk_errors and not self.nextsize_errors

    @property
    def chunk_addrs(self) -> Tuple[int, ...]:
        """Entries converted to chunk addresses (tcache user pointers minus the header)."""
        if not self.entry_offset:
            return self.entries
        return tuple(self.chunk_of(entry) for entry in self.entries)

    def chunk_of(self, node: int) -> int:
        """Chunk address for a node of this list.

        A bogus tcache entry below ``2 * SIZE_SZ`` has no chunk address; the
        entry itself is returned so that addresses never become negative.
        """
        return node - self.entry_offset if node >= self.entry_offset else node


def _check_mode(safe_linking: object) -> Optional[bool]:
    if safe_linking is None or isinstance(safe_linking, bool):
        return safe_linking
    raise ParseError(f"safe_linking must be True, False or None, not {safe_linking!r}")


def _size_field(reader: ByteReader, chunk: int) -> Optional[int]:
    return reader.try_ptr(chunk + reader.ptrsize) if chunk >= 0 else None


def _chunk_size(reader: ByteReader, chunk: int) -> Optional[int]:
    value = _size_field(reader, chunk)
    if value is None:
        return None
    return value & ~SIZE_BITS & reader.ptr_mask


def _plausible_node(reader: ByteReader, params: HeapParams, value: int, link_offset: int, entry_offset: int) -> bool:
    """A node pointer whose link field is readable and whose user pointer is aligned."""
    if not reader.contains(value + link_offset, reader.ptrsize):
        return False
    return params.aligned(value - entry_offset + params.chunk_hdr_sz)


def _reveal(link_addr: int, stored: int, mask: int) -> int:
    return ((link_addr >> 12) ^ stored) & mask


def _vote(reader: ByteReader, params: HeapParams, head: int, link_offset: int, entry_offset: int) -> Optional[bool]:
    """Evidence from one list head: True = protected, False = raw, None = undecided."""
    link = head + link_offset
    stored = reader.try_ptr(link)
    if stored is None:
        return None
    if stored == 0:
        return False  # a protected NULL is never 0 for a link stored above 4 KiB
    raw_ok = _plausible_node(reader, params, stored, link_offset, entry_offset)
    revealed = _reveal(link, stored, reader.ptr_mask)
    revealed_ok = revealed == 0 or _plausible_node(reader, params, revealed, link_offset, entry_offset)
    if revealed_ok and not raw_ok:
        return True
    if raw_ok and not revealed_ok:
        return False
    return None


def infer_safe_linking(
    reader: ByteReader, params: HeapParams, heads: Iterable[Tuple[int, int, int]]
) -> Optional[bool]:
    """Decide whether links are protected from ``(head, link_offset, entry_offset)`` samples.

    Each non-NULL list head contributes one vote (see :func:`_vote`).
    Returns ``None`` when there is no evidence or the votes tie.
    """
    protected = raw = 0
    for head, link_offset, entry_offset in heads:
        if not head:
            continue
        vote = _vote(reader, params, head, link_offset, entry_offset)
        if vote is True:
            protected += 1
        elif vote is False:
            raw += 1
    if protected == raw:
        return None
    return protected > raw


def _singly_linked(
    reader: ByteReader,
    params: HeapParams,
    head: int,
    *,
    kind: str,
    index: Optional[int],
    link_offset: int,
    entry_offset: int,
    safe_linking: Optional[bool],
    max_entries: int,
    expected_count: Optional[int] = None,
    slot_addr: Optional[int] = None,
    count_field: Optional[int] = None,
    count_kind: str = "counts",
    progress: object = None,
) -> BinWalk:
    ticker = as_ticker(progress)
    entries: List[int] = []
    sizes: List[Optional[int]] = []
    flags: List[Optional[int]] = []
    seen = set()
    mode = safe_linking
    mask = reader.ptr_mask
    cur = head
    prev: Optional[int] = None
    status = STATUS_OK
    bad_value: Optional[int] = None
    while cur != 0:
        if len(entries) >= max_entries:
            status, bad_value = STATUS_LIMIT, cur
            break
        if cur in seen:
            status, bad_value = STATUS_CYCLE, cur
            break
        link = cur + link_offset
        if not reader.contains(link, reader.ptrsize):
            status, bad_value = STATUS_UNMAPPED, cur
            break
        entries.append(cur)
        seen.add(cur)
        ticker.tick(len(entries), "free-list entries walked")
        field_value = _size_field(reader, cur - entry_offset)
        sizes.append(None if field_value is None else field_value & ~SIZE_BITS & mask)
        flags.append(None if field_value is None else field_value & SIZE_BITS)
        stored = reader.ptr(link)
        if mode is None:
            mode = bool(_vote(reader, params, cur, link_offset, entry_offset))
        prev = cur
        cur = _reveal(link, stored, mask) if mode else stored
    return BinWalk(
        kind=kind,
        label=bin_label(kind, index),
        index=index,
        head=head,
        entries=tuple(entries),
        sizes=tuple(sizes),
        status=status,
        bad_from=prev if status != STATUS_OK else None,
        bad_value=bad_value,
        safe_linking=bool(mode),
        expected_count=expected_count,
        slot_addr=slot_addr,
        ptrsize=reader.ptrsize,
        entry_offset=entry_offset,
        flag_bits=tuple(flags),
        count_field=count_field,
        count_kind=count_kind,
    )


def fastbin_chain(
    reader: ByteReader,
    params: HeapParams,
    head: int,
    *,
    index: Optional[int] = None,
    safe_linking: Optional[bool] = None,
    max_entries: int = DEFAULT_MAX_CHAIN,
    slot_addr: Optional[int] = None,
    progress: object = None,
) -> BinWalk:
    """Walk a fastbin from its head chunk (reader level API)."""
    return _singly_linked(
        reader, params, head, kind=KIND_FASTBIN, index=index, link_offset=2 * params.ptrsize, entry_offset=0,
        safe_linking=safe_linking, max_entries=max_entries, slot_addr=slot_addr, progress=progress,
    )


def tcache_chain(
    reader: ByteReader,
    params: HeapParams,
    head: int,
    *,
    index: Optional[int] = None,
    safe_linking: Optional[bool] = None,
    max_entries: int = DEFAULT_MAX_CHAIN,
    expected_count: Optional[int] = None,
    slot_addr: Optional[int] = None,
    count_field: Optional[int] = None,
    count_kind: str = "counts",
    progress: object = None,
) -> BinWalk:
    """Walk a tcache bin from its head ``tcache_entry *`` (reader level API).

    ``expected_count`` is the list length the struct implies; ``count_field``
    and ``count_kind`` record the raw ``counts[i]``/``num_slots[i]`` value.
    """
    return _singly_linked(
        reader, params, head, kind=KIND_TCACHE, index=index, link_offset=0, entry_offset=2 * params.ptrsize,
        safe_linking=safe_linking, max_entries=max_entries, expected_count=expected_count, slot_addr=slot_addr,
        count_field=expected_count if count_field is None else count_field, count_kind=count_kind,
        progress=progress,
    )


def _nextsize_check(
    reader: ByteReader, label: str, entries: Sequence[int], sizes: Sequence[Optional[int]],
    links: Sequence[Optional[Tuple[int, int]]], max_entries: int,
) -> Tuple[Tuple[int, ...], Tuple[Tuple[str, int, str], ...]]:
    """Validate the ``fd_nextsize``/``bk_nextsize`` skip list of one large bin.

    Returns the ring as walked through ``fd_nextsize`` from the first chunk
    and the problems found: leaders (first chunk of a size group) must link
    to the next smaller and the previous larger leader, wrapping around,
    ``fd_nextsize->bk_nextsize`` and ``bk_nextsize->fd_nextsize`` must point
    back (glibc: "corrupted double-linked list (not small)"), and later chunks
    of a group must keep NULL links.
    """
    p = reader.ptrsize
    errors: List[Tuple[str, int, str]] = []
    known = [i for i, size in enumerate(sizes) if size is not None]
    if len(known) != len(entries) or not entries:
        return (), ()
    leaders = [entries[i] for i in range(len(entries)) if i == 0 or sizes[i] != sizes[i - 1]]
    # Position of each leader in the ring, looked up in constant time: a linear search per
    # leader would make the check quadratic when every chunk starts its own size group.
    leader_pos: Dict[int, int] = {}
    for i, leader in enumerate(leaders):
        leader_pos.setdefault(leader, i)  # the first position, as leaders.index() would give
    count = len(leaders)
    for position, node in enumerate(entries):
        link = links[position]
        if link is None:
            continue
        fdn, bkn = link
        if node not in leader_pos:
            if fdn or bkn:
                errors.append((NEXTSIZE_FD if fdn else NEXTSIZE_BK, node,
                               f"{label}: chunk {node:#x} is not the first of its size {sizes[position]:#x} but has "
                               f"fd_nextsize {fdn:#x} and bk_nextsize {bkn:#x}; glibc keeps both NULL there"))
            continue
        index = leader_pos[node]
        want_fd = leaders[(index + 1) % count]
        want_bk = leaders[(index - 1) % count]
        for kind, name, value, want, back_offset, back_name in (
            (NEXTSIZE_FD, "fd_nextsize", fdn, want_fd, 5 * p, "bk_nextsize"),
            (NEXTSIZE_BK, "bk_nextsize", bkn, want_bk, 4 * p, "fd_nextsize"),
        ):
            if value == want:
                continue
            if value == 0:
                errors.append((kind, node, f"{label}: {name} of size-group leader {node:#x} is NULL (expected "
                                           f"{want:#x}); glibc then treats it as a later chunk of its size"))
                continue
            back = reader.try_ptr(value + back_offset)
            if back is None:
                tail = f"{value:#x} is not readable"
            elif back != node:
                tail = (f"{value:#x}->{back_name} is {back:#x}, not {node:#x}; glibc aborts with 'corrupted "
                        f"double-linked list (not small)' when the chunk is unlinked")
            else:
                tail = f"{value:#x} points back, but it is not the {'next smaller' if kind == NEXTSIZE_FD else 'previous larger'} size group"
            where = "" if value in leader_pos else " (not a size-group leader of this bin)"
            errors.append((kind, node, f"{label}: {name} of {node:#x} is {value:#x}{where}, expected {want:#x}; "
                                       f"{tail}"))
    ring: List[int] = []
    seen = set()
    current: Optional[int] = leaders[0]
    while current is not None and current not in seen and len(ring) < max_entries:
        ring.append(current)
        seen.add(current)
        nxt = reader.try_ptr(current + 4 * p)
        current = None if not nxt or nxt == leaders[0] else nxt
    return tuple(ring), tuple(errors)


def bin_chain(
    reader: ByteReader,
    params: HeapParams,
    head: int,
    *,
    index: Optional[int] = None,
    max_entries: int = DEFAULT_MAX_CHAIN,
    progress: object = None,
) -> BinWalk:
    """Walk a circular doubly linked bin from its header pseudo chunk (reader level API).

    Every node's ``bk`` must point at the previous node and the header's
    ``bk`` at the last node; mismatches are collected in ``bk_errors``.  For
    large bins (index 64 and up) the ``fd_nextsize``/``bk_nextsize`` skip list
    is read and checked too (:attr:`BinWalk.nextsize_errors`).
    """
    ticker = as_ticker(progress)
    p = params.ptrsize
    kind = KIND_BIN if index is None else bin_kind(index)
    fd_offset, bk_offset = 2 * p, 3 * p
    entries: List[int] = []
    sizes: List[Optional[int]] = []
    flags: List[Optional[int]] = []
    links: List[Optional[Tuple[int, int]]] = []
    seen = set()
    bk_errors: List[Tuple[int, int, int]] = []
    label = bin_label(kind, index)
    if not reader.contains(head + fd_offset, 2 * p):
        return BinWalk(
            kind=kind, label=label, index=index, head=head, entries=(), sizes=(), status=STATUS_UNMAPPED,
            bad_value=head, slot_addr=head + fd_offset, ptrsize=p,
        )
    large = kind == KIND_LARGEBIN
    prev = head
    cur = reader.ptr(head + fd_offset)
    status = STATUS_OK
    bad_value: Optional[int] = None
    while cur != head:
        if cur == 0:
            status, bad_value = STATUS_NULL, 0
            break
        if len(entries) >= max_entries:
            status, bad_value = STATUS_LIMIT, cur
            break
        if cur in seen:
            status, bad_value = STATUS_CYCLE, cur
            break
        if not reader.contains(cur + fd_offset, 2 * p):
            status, bad_value = STATUS_UNMAPPED, cur
            break
        entries.append(cur)
        seen.add(cur)
        ticker.tick(len(entries), "bin entries walked")
        field_value = _size_field(reader, cur)
        sizes.append(None if field_value is None else field_value & ~SIZE_BITS & reader.ptr_mask)
        flags.append(None if field_value is None else field_value & SIZE_BITS)
        if large:
            links.append((reader.ptr(cur + 4 * p), reader.ptr(cur + 5 * p))
                         if reader.contains(cur + 4 * p, 2 * p) else None)
        bk = reader.ptr(cur + bk_offset)
        if bk != prev:
            bk_errors.append((cur, prev, bk))
        prev = cur
        cur = reader.ptr(cur + fd_offset)
    if status == STATUS_OK:
        head_bk = reader.ptr(head + bk_offset)
        if head_bk != prev:
            bk_errors.append((head, prev, head_bk))
    nextsize_errors: Tuple[Tuple[str, int, str], ...] = ()
    ring: Tuple[int, ...] = ()
    if large and entries:
        ring, nextsize_errors = _nextsize_check(reader, label, entries, sizes, links, max_entries)
    return BinWalk(
        kind=kind,
        label=label,
        index=index,
        head=head,
        entries=tuple(entries),
        sizes=tuple(sizes),
        status=status,
        bad_from=prev if status != STATUS_OK else None,
        bad_value=bad_value,
        bk_errors=tuple(bk_errors),
        slot_addr=head + fd_offset,
        ptrsize=p,
        flag_bits=tuple(flags),
        nextsize=tuple(links),
        nextsize_errors=nextsize_errors,
        nextsize_ring=ring,
    )


def _reader_for(data: object, base: int, ptrsize: int, endian: str, malloc_alignment: object,
                glibc_version: object = None) -> Tuple[ByteReader, HeapParams]:
    params = HeapParams(ptrsize=ptrsize, endian=endian, glibc_version=glibc_version,  # type: ignore[arg-type]
                        malloc_alignment=malloc_alignment)  # type: ignore[arg-type]
    return ByteReader(as_memory(data, base), params.ptrsize, params.endian), params


def trace_fastbin(
    data: object,
    head: int,
    ptrsize: int,
    *,
    base: int = 0,
    endian: str = "little",
    safe_linking: Optional[bool] = None,
    malloc_alignment: Optional[int] = None,
    max_entries: int = DEFAULT_MAX_CHAIN,
    index: Optional[int] = None,
) -> BinWalk:
    """Walk a fastbin and report how the walk ended.

    ``head`` is the fastbin head (a chunk address, as stored in
    ``fastbinsY``).  ``safe_linking``: ``True``/``False`` force protected/raw
    links, ``None`` decides from the first link.
    """
    reader, params = _reader_for(data, base, ptrsize, endian, malloc_alignment)
    head = check_int("head", head, 0, params.ptr_mask)
    return fastbin_chain(
        reader, params, head,
        index=None if index is None else check_int("index", index, 0, 63),
        safe_linking=_check_mode(safe_linking),
        max_entries=check_int("max_entries", max_entries, 1, MAX_CHAIN_LIMIT),
    )


def walk_fastbin(
    data: object,
    head: int,
    ptrsize: int,
    *,
    base: int = 0,
    endian: str = "little",
    safe_linking: Optional[bool] = None,
    malloc_alignment: Optional[int] = None,
    max_entries: int = DEFAULT_MAX_CHAIN,
) -> List[int]:
    """Chunk addresses of a fastbin, following ``fd`` from ``head``.

    Same options as :func:`trace_fastbin`; the list ends early (without an
    exception) at a cycle, an unreadable link or the length cap - use
    :func:`trace_fastbin` to learn why.
    """
    walk = trace_fastbin(data, head, ptrsize, base=base, endian=endian, safe_linking=safe_linking,
                         malloc_alignment=malloc_alignment, max_entries=max_entries)
    return list(walk.entries)


def trace_bin(
    data: object,
    head: int,
    ptrsize: int,
    *,
    base: int = 0,
    endian: str = "little",
    malloc_alignment: Optional[int] = None,
    max_entries: int = DEFAULT_MAX_CHAIN,
    index: Optional[int] = None,
) -> BinWalk:
    """Walk an unsorted, small or large bin and report how the walk ended.

    ``head`` is the bin header address (:meth:`.arena.Arena.bin_header`), the
    pseudo chunk whose ``fd``/``bk`` live at ``head + 2/3 * ptrsize``.
    """
    reader, params = _reader_for(data, base, ptrsize, endian, malloc_alignment)
    head = check_int("head", head, 0, params.ptr_mask)
    return bin_chain(
        reader, params, head,
        index=None if index is None else check_int("index", index, 1, NBINS - 1),
        max_entries=check_int("max_entries", max_entries, 1, MAX_CHAIN_LIMIT),
    )


def walk_bin(
    data: object,
    head: int,
    ptrsize: int,
    *,
    base: int = 0,
    endian: str = "little",
    malloc_alignment: Optional[int] = None,
    max_entries: int = DEFAULT_MAX_CHAIN,
) -> List[int]:
    """Chunk addresses of an unsorted/small/large bin, following ``fd`` from the header ``head``.

    Same options as :func:`trace_bin`, which also reports ``bk`` mismatches
    and why a walk ended early.
    """
    walk = trace_bin(data, head, ptrsize, base=base, endian=endian, malloc_alignment=malloc_alignment,
                     max_entries=max_entries)
    return list(walk.entries)


@dataclass(frozen=True)
class TcacheState:
    """A decoded ``tcache_perthread_struct``: ``counts[n]`` then ``entries[n]``.

    With ``slots`` (glibc 2.42+) the first array is ``num_slots[]``: the
    number of entries each bin can still take, counting down from
    ``tcache_count`` (``mp_.tcache_count``).
    """

    addr: int
    counts: List[int] = field(hash=False)
    entries: List[int] = field(hash=False)
    counts_size: int = 2
    ptrsize: int = 8
    slots: bool = False
    tcache_count: int = 7

    @property
    def count_kind(self) -> str:
        return "num_slots" if self.slots else "counts"

    def expected_length(self, index: int) -> Optional[int]:
        """List length bin ``index`` should have, or ``None`` when ``num_slots`` exceeds ``tcache_count``."""
        value = self.counts[check_int("tcache bin index", index, 0, self.nbins - 1)]
        if not self.slots:
            return value
        return self.tcache_count - value if value <= self.tcache_count else None

    @property
    def nbins(self) -> int:
        return len(self.entries)

    @property
    def entries_offset(self) -> int:
        raw = self.counts_size * self.nbins
        return (raw + self.ptrsize - 1) // self.ptrsize * self.ptrsize

    @property
    def size(self) -> int:
        """``sizeof(tcache_perthread_struct)``."""
        return self.entries_offset + self.nbins * self.ptrsize

    def slot_addr(self, index: int) -> int:
        """Address of ``entries[index]``."""
        index = check_int("tcache bin index", index, 0, self.nbins - 1)
        return self.addr + self.entries_offset + index * self.ptrsize


def _check_counts_size(params: HeapParams, counts_size: object) -> int:
    if counts_size is None:
        return params.tcache_counts_size
    value = check_int("counts_size", counts_size, 1, 2)
    return value


def read_tcache(
    reader: ByteReader,
    params: HeapParams,
    addr: int,
    *,
    nbins: Optional[int] = None,
    counts_size: Optional[int] = None,
    slots: Optional[bool] = None,
    tcache_count: Optional[int] = None,
) -> TcacheState:
    """Decode the ``tcache_perthread_struct`` at ``addr`` (reader level API).

    ``nbins``, ``counts_size`` and ``slots`` default to the glibc version of
    ``params``; ``tcache_count`` (for ``num_slots`` semantics) to its
    ``TCACHE_FILL_COUNT``.
    """
    nbins = check_int("tcache_bins", params.tcache_nbins if nbins is None else nbins, 1, TCACHE_BINS_LIMIT)
    width = _check_counts_size(params, counts_size)
    use_slots = params.tcache_uses_slots if slots is None else bool(slots)
    fill = check_int("tcache_count", params.tcache_fill_count if tcache_count is None else tcache_count, 0,
                     TCACHE_COUNT_LIMIT)
    entries_offset = params.tcache_entries_offset(nbins, width)
    size = entries_offset + nbins * params.ptrsize
    if not reader.contains(addr, size):
        raise ParseError(f"truncated tcache_perthread_struct at {addr:#x}: {size:#x} bytes needed")
    blob = reader.read(addr, size)
    local = ByteReader(Memory.from_bytes(blob, 0), params.ptrsize, params.endian)
    return TcacheState(
        addr=addr,
        counts=[local.uint(i * width, width) for i in range(nbins)],
        entries=[local.ptr(entries_offset + i * params.ptrsize) for i in range(nbins)],
        counts_size=width,
        ptrsize=params.ptrsize,
        slots=use_slots,
        tcache_count=fill,
    )


def parse_tcache(
    data: object,
    tcache_addr: int,
    ptrsize: int,
    *,
    base: int = 0,
    endian: str = "little",
    glibc_version: object = None,
    tcache_bins: Optional[int] = None,
    counts_size: Optional[int] = None,
) -> TcacheState:
    """Parse the ``tcache_perthread_struct`` at address ``tcache_addr``.

    ``counts`` entries are ``uint8_t`` before glibc 2.30 and ``uint16_t``
    from 2.30 on (``counts_size`` overrides the version); the struct has 64
    bins before glibc 2.42 and 76 since (``tcache_bins`` overrides).
    ``tcache_addr`` is the struct address, i.e. the user pointer of the
    heap's first chunk.
    """
    reader, params = _reader_for(data, base, ptrsize, endian, None, glibc_version)
    addr = check_int("tcache_addr", tcache_addr, 0, params.ptr_mask)
    return read_tcache(reader, params, addr, nbins=tcache_bins, counts_size=counts_size)


def encode_tcache(state: TcacheState, *, endian: str = "little") -> bytes:
    """Serialise a :class:`TcacheState` (inverse of :func:`parse_tcache`)."""
    if not isinstance(state, TcacheState):
        raise ParseError(f"expected a TcacheState, not {type(state).__name__}")
    endian = check_endian(endian)
    width = check_int("counts_size", state.counts_size, 1, 2)
    p = state.ptrsize
    if p not in (4, 8):
        raise ParseError(f"unsupported pointer size {p!r}")
    nbins = len(state.entries)
    if not 1 <= nbins <= TCACHE_BINS_LIMIT or len(state.counts) != nbins:
        raise ParseError("counts and entries must have the same length (1..1024)")
    buf = bytearray(state.size)
    for i, count in enumerate(state.counts):
        value = check_int(f"counts[{i}]", count, 0, (1 << (8 * width)) - 1)
        buf[i * width:(i + 1) * width] = value.to_bytes(width, endian)
    offset = state.entries_offset
    for i, entry in enumerate(state.entries):
        value = check_int(f"entries[{i}]", entry, 0, (1 << (8 * p)) - 1)
        buf[offset + i * p:offset + (i + 1) * p] = value.to_bytes(p, endian)
    return bytes(buf)


@dataclass(frozen=True)
class TcacheWalk:
    """A tcache struct plus one :class:`BinWalk` per bin (empty bins included)."""

    state: TcacheState
    bins: Tuple[BinWalk, ...]
    safe_linking: bool


def trace_tcache(
    data: object,
    tcache_addr: int,
    ptrsize: int,
    *,
    base: int = 0,
    endian: str = "little",
    glibc_version: object = None,
    safe_linking: Optional[bool] = None,
    malloc_alignment: Optional[int] = None,
    max_entries: int = DEFAULT_MAX_CHAIN,
    tcache_bins: Optional[int] = None,
    counts_size: Optional[int] = None,
) -> TcacheWalk:
    """Parse a ``tcache_perthread_struct`` and walk every bin.

    With ``safe_linking=None`` the mode is inferred from all list heads
    together and falls back to the glibc version (protected from 2.32 on).
    """
    reader, params = _reader_for(data, base, ptrsize, endian, malloc_alignment, glibc_version)
    addr = check_int("tcache_addr", tcache_addr, 0, params.ptr_mask)
    mode = _check_mode(safe_linking)
    max_entries = check_int("max_entries", max_entries, 1, MAX_CHAIN_LIMIT)
    state = read_tcache(reader, params, addr, nbins=tcache_bins, counts_size=counts_size)
    if mode is None:
        p2 = 2 * params.ptrsize
        mode = infer_safe_linking(reader, params, ((head, 0, p2) for head in state.entries))
        if mode is None:
            mode = params.safe_linking
    bins = tuple(
        tcache_chain(reader, params, head, index=i, safe_linking=mode, max_entries=max_entries,
                     expected_count=state.expected_length(i), slot_addr=state.slot_addr(i),
                     count_field=state.counts[i], count_kind=state.count_kind)
        for i, head in enumerate(state.entries)
    )
    return TcacheWalk(state=state, bins=bins, safe_linking=mode)


def walk_tcache(
    data: object,
    tcache_addr: int,
    ptrsize: int,
    *,
    base: int = 0,
    endian: str = "little",
    glibc_version: object = None,
    safe_linking: Optional[bool] = None,
    malloc_alignment: Optional[int] = None,
    max_entries: int = DEFAULT_MAX_CHAIN,
    tcache_bins: Optional[int] = None,
    counts_size: Optional[int] = None,
) -> List[List[int]]:
    """Entries (user pointers) of every tcache bin, in bin order.

    ``tcache_addr`` is the address of the ``tcache_perthread_struct``
    (``counts[64]`` followed by ``entries[64]``, 76 of each from glibc 2.42).  Same options as
    :func:`trace_tcache`.
    """
    walk = trace_tcache(data, tcache_addr, ptrsize, base=base, endian=endian, glibc_version=glibc_version,
                        safe_linking=safe_linking, malloc_alignment=malloc_alignment, max_entries=max_entries,
                        tcache_bins=tcache_bins, counts_size=counts_size)
    return [list(bin_walk.entries) for bin_walk in walk.bins]
