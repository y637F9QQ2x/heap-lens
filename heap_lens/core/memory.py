"""Bounds-checked access to heap snapshots.

A :class:`Memory` is an immutable, sparse address space assembled from
``(start_address, bytes)`` regions.  :class:`PagedMemory` offers the same
interface for memory that is read on demand, page by page, through a
callback (the Binary Ninja adapter uses it so that unreadable pages become
holes instead of truncating whole segments).  A :class:`ByteReader` reads unsigned
integers and pointers from a :class:`Memory` with a fixed pointer size and
byte order.  Every access is range checked and failures raise
:class:`~.errors.ParseError`; nothing in this module can raise ``IndexError``
or ``struct.error`` (``struct`` is not used at all).
"""

from __future__ import annotations

from bisect import bisect_right
from typing import Callable, Dict, Iterable, List, Optional, Tuple, Union

from .errors import ParseError

__all__ = (
    "ENDIANS",
    "MAX_ADDRESS",
    "MAX_READ",
    "MAX_REGIONS",
    "POINTER_SIZES",
    "ByteReader",
    "Memory",
    "PagedMemory",
    "as_memory",
    "check_endian",
    "check_int",
    "check_ptrsize",
    "to_bytes",
)

MAX_ADDRESS = (1 << 64) - 1
"""Highest address of the 64-bit address space."""

MAX_REGIONS = 65_536
"""Hard cap on the number of regions a :class:`Memory` accepts."""

MAX_READ = 1 << 24
"""Hard cap (16 MiB) on the size of a single read."""

ENDIANS = ("little", "big")
POINTER_SIZES = (4, 8)

BytesLike = Union[bytes, bytearray, memoryview]


def check_int(name: str, value: object, lo: int = 0, hi: int = MAX_ADDRESS) -> int:
    """Return ``value`` as a plain ``int`` if it is an integer within ``[lo, hi]``.

    ``bool`` is rejected on purpose: ``True`` is an ``int`` subclass but never
    a meaningful address or size.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise ParseError(f"{name} must be an integer, not {type(value).__name__}")
    if value < lo or value > hi:
        raise ParseError(f"{name} out of range: {value:#x} (allowed {lo:#x}..{hi:#x})")
    return int(value)


def check_ptrsize(ptrsize: object) -> int:
    """Validate a pointer size (4 or 8 bytes)."""
    if isinstance(ptrsize, bool) or not isinstance(ptrsize, int) or ptrsize not in POINTER_SIZES:
        raise ParseError(f"unsupported pointer size {ptrsize!r}; expected 4 or 8")
    return int(ptrsize)


def check_endian(endian: object) -> str:
    """Validate a byte order name (``"little"`` or ``"big"``)."""
    if not isinstance(endian, str) or endian not in ENDIANS:
        raise ParseError(f"unsupported byte order {endian!r}; expected 'little' or 'big'")
    return endian


def to_bytes(data: object) -> bytes:
    """Return an immutable ``bytes`` copy of a bytes-like object."""
    if isinstance(data, bytes):
        return data
    if isinstance(data, (bytearray, memoryview)):
        try:
            return bytes(data)
        except (TypeError, ValueError) as exc:  # e.g. a released memoryview
            raise ParseError(f"unreadable buffer: {exc}") from None
    raise ParseError(f"expected bytes, bytearray or memoryview, not {type(data).__name__}")


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


class Memory:
    """Immutable sparse address space built from ``(start, data)`` regions.

    Regions are sorted; adjacent regions are joined and overlapping regions
    are merged when their overlapping bytes agree (``ParseError`` otherwise).
    Empty regions are ignored.
    """

    __slots__ = ("_starts", "_ends", "_blobs")

    def __init__(self, regions: Iterable[Tuple[int, BytesLike]] = ()) -> None:
        try:
            iterator = iter(regions)
        except TypeError:
            raise ParseError("regions must be an iterable of (start, data) pairs") from None
        pending: List[Tuple[int, bytes]] = []
        count = 0
        for item in iterator:
            count += 1
            if count > MAX_REGIONS:
                raise ParseError(f"too many memory regions (limit {MAX_REGIONS})")
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise ParseError("each region must be a (start, data) pair")
            start = check_int("region start", item[0])
            blob = to_bytes(item[1])
            if not blob:
                continue
            if start + len(blob) - 1 > MAX_ADDRESS:
                raise ParseError(f"region at {start:#x} runs past the end of the 64-bit address space")
            pending.append((start, blob))
        pending.sort(key=lambda entry: entry[0])

        # [start, end, data]: data stays the original bytes until the entry is extended, then it
        # becomes one bytearray that grows in place, so merging is linear in the total size.
        merged: List[list] = []
        for start, blob in pending:
            end = start + len(blob)
            if merged and start <= merged[-1][1]:
                entry = merged[-1]
                overlap = min(entry[1], end) - start
                if overlap > 0:
                    offset = start - entry[0]
                    if entry[2][offset:offset + overlap] != blob[:overlap]:
                        raise ParseError(f"overlapping regions disagree at {start:#x}")
                if end > entry[1]:
                    if not isinstance(entry[2], bytearray):
                        entry[2] = bytearray(entry[2])
                    entry[2] += blob[overlap:]
                    entry[1] = end
            else:
                merged.append([start, end, blob])

        self._starts: Tuple[int, ...] = tuple(entry[0] for entry in merged)
        self._ends: Tuple[int, ...] = tuple(entry[1] for entry in merged)
        self._blobs: Tuple[bytes, ...] = tuple(
            bytes(entry[2]) if isinstance(entry[2], bytearray) else entry[2] for entry in merged
        )

    @classmethod
    def from_bytes(cls, data: BytesLike, base: int = 0) -> "Memory":
        """A memory with ``data`` mapped at ``base``."""
        return cls(((check_int("base", base), to_bytes(data)),))

    @property
    def regions(self) -> Tuple[Tuple[int, int], ...]:
        """``(start, end)`` pairs (end exclusive) of the mapped regions, in address order."""
        return tuple(zip(self._starts, self._ends))

    @property
    def total_size(self) -> int:
        """Number of mapped bytes."""
        return sum(end - start for start, end in zip(self._starts, self._ends))

    def __repr__(self) -> str:
        spans = ", ".join(f"{start:#x}-{end:#x}" for start, end in self.regions)
        return f"Memory([{spans}])"

    def _index(self, addr: int) -> int:
        index = bisect_right(self._starts, addr) - 1
        if index >= 0 and addr < self._ends[index]:
            return index
        return -1

    def region_bounds(self, addr: object) -> Optional[Tuple[int, int]]:
        """``(start, end)`` of the region that contains ``addr``, or ``None``."""
        if not _is_int(addr) or addr < 0:  # type: ignore[operator]
            return None
        index = self._index(addr)  # type: ignore[arg-type]
        if index < 0:
            return None
        return self._starts[index], self._ends[index]

    segment_bounds = region_bounds
    """The original region that holds ``addr``; for an eager memory, the same as :meth:`region_bounds`."""

    def contains(self, addr: object, size: object = 1) -> bool:
        """True when ``size`` bytes starting at ``addr`` lie inside one region."""
        if not _is_int(addr) or not _is_int(size) or addr < 0 or size < 0:  # type: ignore[operator]
            return False
        index = self._index(addr)  # type: ignore[arg-type]
        return index >= 0 and addr + size <= self._ends[index]  # type: ignore[operator]

    def read(self, addr: int, size: int) -> bytes:
        """Read exactly ``size`` bytes at ``addr``; ``ParseError`` if not fully mapped."""
        addr = check_int("address", addr)
        size = check_int("read size", size, 0, MAX_READ)
        if size == 0:
            return b""
        index = self._index(addr)
        if index < 0 or addr + size > self._ends[index]:
            raise ParseError(f"cannot read {size} byte(s) at {addr:#x}: outside mapped memory")
        offset = addr - self._starts[index]
        return self._blobs[index][offset:offset + size]


class PagedMemory(Memory):
    """Address space read lazily through ``fetch(addr, size) -> bytes``.

    ``spans`` are the ``(start, end)`` ranges that may be read (for example the
    readable segments of a view).  Memory is fetched in ``page_size`` pieces
    on first access and cached.  A fetch that raises or returns fewer bytes
    than asked leaves the rest of that page unreadable, so one hole never hides
    the memory after it.  At most ``max_bytes`` are fetched in total; the
    lowest address refused because of that budget is :attr:`budget_stop`, and
    :attr:`short_reads` lists where fetches came back short.  Adjacent spans
    are joined for reading; :meth:`segment_bounds` still knows the spans as
    they were given.
    """

    __slots__ = ("_spans", "_span_starts", "_segments", "_segment_starts", "_fetch", "_page", "_cache", "_budget",
                 "_used", "_stop", "_short")

    def __init__(
        self,
        spans: Iterable[Tuple[int, int]],
        fetch: Callable[[int, int], object],
        *,
        page_size: int = 4096,
        max_bytes: int = 1 << 28,
    ) -> None:
        if not callable(fetch):
            raise ParseError("fetch must be callable")
        page = check_int("page_size", page_size, 16, MAX_READ)
        if page & (page - 1):
            raise ParseError(f"page_size must be a power of two, got {page}")
        self._page = page
        self._budget = check_int("max_bytes", max_bytes, 0, 1 << 62)
        try:
            items = list(spans)
        except TypeError:
            raise ParseError("spans must be an iterable of (start, end) pairs") from None
        if len(items) > MAX_REGIONS:
            raise ParseError(f"too many memory spans (limit {MAX_REGIONS})")
        cleaned: List[Tuple[int, int]] = []
        for item in items:
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise ParseError("each span must be a (start, end) pair")
            start = check_int("span start", item[0])
            end = check_int("span end", item[1], 0, MAX_ADDRESS + 1)
            if end > start:
                cleaned.append((start, end))
        cleaned.sort()
        self._segments: Tuple[Tuple[int, int], ...] = tuple(cleaned)
        self._segment_starts: Tuple[int, ...] = tuple(start for start, _ in cleaned)
        merged: List[List[int]] = []
        for start, end in cleaned:
            if merged and start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        self._spans: Tuple[Tuple[int, int], ...] = tuple((start, end) for start, end in merged)
        self._span_starts: Tuple[int, ...] = tuple(start for start, _ in self._spans)
        self._fetch = fetch
        self._cache: Dict[int, bytes] = {}
        self._used = 0
        self._stop: Optional[int] = None
        self._short: List[int] = []
        self._starts = ()
        self._ends = ()
        self._blobs = ()

    # --- bookkeeping --------------------------------------------------------
    @property
    def regions(self) -> Tuple[Tuple[int, int], ...]:
        """The readable spans, whether or not they have been fetched yet."""
        return self._spans

    @property
    def total_size(self) -> int:
        return sum(end - start for start, end in self._spans)

    @property
    def bytes_read(self) -> int:
        """Bytes fetched so far."""
        return self._used

    @property
    def budget(self) -> int:
        return self._budget

    @property
    def budget_stop(self) -> Optional[int]:
        """Lowest address that was not read because the byte budget was used up."""
        return self._stop

    @property
    def short_reads(self) -> Tuple[int, ...]:
        """Addresses where a fetch returned fewer bytes than requested (the first missing byte)."""
        return tuple(sorted(set(self._short)))

    def __repr__(self) -> str:
        spans = ", ".join(f"{start:#x}-{end:#x}" for start, end in self._spans)
        return f"PagedMemory([{spans}], read {self._used:#x} of {self._budget:#x})"

    # --- paging -------------------------------------------------------------
    def _span(self, addr: int) -> Optional[Tuple[int, int]]:
        index = bisect_right(self._span_starts, addr) - 1
        if index >= 0 and addr < self._spans[index][1]:
            return self._spans[index]
        return None

    def _load(self, page: int, span: Tuple[int, int]) -> bytes:
        """Bytes available from ``max(page, span start)``; cached, possibly short."""
        lo = max(page, span[0])  # two spans can share a page, so the cache is keyed by the first byte
        cached = self._cache.get(lo)
        if cached is not None:
            return cached
        want = min(page + self._page, span[1]) - lo
        if self._used + want > self._budget:
            if self._stop is None or lo < self._stop:
                self._stop = lo
            return b""
        try:
            data = to_bytes(self._fetch(lo, want) or b"")[:want]
        except Exception:  # an unreadable page is a hole, whatever the callback raised
            data = b""
        self._used += want
        if len(data) < want:
            self._short.append(lo + len(data))
        self._cache[lo] = data
        return data

    def _available(self, addr: int) -> int:
        """Readable bytes from ``addr`` to the end of its page (0 when unreadable)."""
        span = self._span(addr)
        if span is None:
            return 0
        page = addr & ~(self._page - 1)
        data = self._load(page, span)
        return max(0, len(data) - (addr - max(page, span[0])))

    def region_bounds(self, addr: object) -> Optional[Tuple[int, int]]:
        if not _is_int(addr) or addr < 0:  # type: ignore[operator]
            return None
        span = self._span(addr)  # type: ignore[arg-type]
        if span is None or self._available(addr) == 0:  # type: ignore[arg-type]
            return None
        return span

    def segment_bounds(self, addr: object) -> Optional[Tuple[int, int]]:
        """``(start, end)`` of the span as given (not joined with adjacent ones) that holds ``addr``.

        Of overlapping spans the last one in address order is returned.
        ``None`` when no span holds ``addr`` or ``addr`` is not readable.
        """
        if not _is_int(addr) or addr < 0:  # type: ignore[operator]
            return None
        index = bisect_right(self._segment_starts, addr) - 1  # type: ignore[arg-type]
        while index >= 0:
            start, end = self._segments[index]
            if addr < end:  # type: ignore[operator]
                return (start, end) if self._available(addr) else None  # type: ignore[arg-type]
            index -= 1
        return None

    def contains(self, addr: object, size: object = 1) -> bool:
        if not _is_int(addr) or not _is_int(size) or addr < 0 or size < 0:  # type: ignore[operator]
            return False
        start, length = int(addr), int(size)  # type: ignore[call-overload]
        span = self._span(start)
        if span is None or start + length > span[1] or length > MAX_READ:
            return False
        position, end = start, start + length
        while position < end:
            available = self._available(position)
            if available == 0:
                return False
            position += available
        return True

    def read(self, addr: int, size: int) -> bytes:
        addr = check_int("address", addr)
        size = check_int("read size", size, 0, MAX_READ)
        if size == 0:
            return b""
        if not self.contains(addr, size):
            raise ParseError(f"cannot read {size} byte(s) at {addr:#x}: outside readable memory")
        span = self._span(addr)
        assert span is not None
        pieces: List[bytes] = []
        position, end = addr, addr + size
        while position < end:
            lo = max(position & ~(self._page - 1), span[0])
            data = self._cache[lo]
            offset = position - lo
            take = min(len(data) - offset, end - position)
            pieces.append(data[offset:offset + take])
            position += take
        return b"".join(pieces)


def as_memory(data: object, base: int = 0) -> Memory:
    """Normalise ``data`` (bytes-like or :class:`Memory`) into a :class:`Memory`.

    For bytes-like input, ``data[0]`` is mapped at ``base``.  A :class:`Memory`
    already carries absolute addresses, so ``base`` must then be 0.
    """
    if isinstance(data, Memory):
        if check_int("base", base) != 0:
            raise ParseError("base must be 0 when data is already a Memory (its addresses are absolute)")
        return data
    return Memory.from_bytes(to_bytes(data), check_int("base", base))


class ByteReader:
    """Typed, bounds-checked reads from a :class:`Memory`.

    The reader fixes the pointer size and byte order of the target.  All
    integers are unsigned.
    """

    __slots__ = ("memory", "ptrsize", "endian", "ptr_mask")

    def __init__(self, memory: Memory, ptrsize: int = 8, endian: str = "little") -> None:
        if not isinstance(memory, Memory):
            raise ParseError(f"ByteReader needs a Memory, not {type(memory).__name__}")
        self.memory = memory
        self.ptrsize = check_ptrsize(ptrsize)
        self.endian = check_endian(endian)
        self.ptr_mask = (1 << (8 * self.ptrsize)) - 1

    def contains(self, addr: object, size: object = 1) -> bool:
        return self.memory.contains(addr, size)

    def read(self, addr: int, size: int) -> bytes:
        return self.memory.read(addr, size)

    def uint(self, addr: int, size: int) -> int:
        """Unsigned integer of ``size`` (1, 2, 4 or 8) bytes at ``addr``."""
        if size not in (1, 2, 4, 8) or isinstance(size, bool):
            raise ParseError(f"unsupported integer width {size!r}")
        return int.from_bytes(self.memory.read(addr, size), self.endian)

    def u8(self, addr: int) -> int:
        return self.uint(addr, 1)

    def u16(self, addr: int) -> int:
        return self.uint(addr, 2)

    def u32(self, addr: int) -> int:
        return self.uint(addr, 4)

    def u64(self, addr: int) -> int:
        return self.uint(addr, 8)

    def ptr(self, addr: int) -> int:
        """Pointer-sized unsigned integer at ``addr``."""
        return int.from_bytes(self.memory.read(addr, self.ptrsize), self.endian)

    def try_ptr(self, addr: object) -> Optional[int]:
        """Like :meth:`ptr` but ``None`` instead of an exception when unmapped."""
        if not self.memory.contains(addr, self.ptrsize):
            return None
        return self.ptr(addr)  # type: ignore[arg-type]
