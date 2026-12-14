"""glibc malloc parameters and the size/index arithmetic of ``malloc/malloc.c``.

:class:`HeapParams` captures everything that changes the heap layout between
targets: pointer size (``SIZE_SZ``), byte order, ``MALLOC_ALIGNMENT`` and the
glibc version (which decides the ``malloc_state``, ``heap_info`` and tcache
layouts).  The methods mirror the corresponding glibc macros
(``request2size``, ``fastbin_index``, ``smallbin_index``, ``largebin_index``,
``csize2tidx``, ``large_csize2tidx``, ...) but compute with full-width
integers instead of glibc's ``unsigned int`` casts, which makes the
consistency checks stricter, never looser.

Version history encoded here (from glibc's ``malloc/malloc.c`` and
``malloc/arena.c`` of each release):

* 2.23: ``malloc_state.attached_threads``
* 2.26: tcache (64 bins, ``char counts[]``)
* 2.27: ``malloc_state.have_fastchunks``
* 2.29: ``tcache_entry.key`` (the owning ``tcache_perthread_struct``)
* 2.30: ``uint16_t counts[]``
* 2.32: safe-linking of tcache and fastbin links
* 2.34: random ``tcache_key``
* 2.35: ``heap_info.pagesize``
* 2.42: 76 tcache bins (12 sorted large bins) whose ``num_slots[]`` count the
  free slots left instead of the entries held
* 2.43: fastbins removed; ``TCACHE_FILL_COUNT`` 16; mmapped chunks are built
  by ``mmap_set_chunk``: their size leaves out a trailing ``CHUNK_HDR_SZ``
  (``mmap_size = offset + size + CHUNK_HDR_SZ``) and bit 0 of ``prev_size``
  (``MMAP_HP``) marks a huge-page mapping
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import FrozenSet, Iterable, Optional, Tuple, Union

from .errors import ParseError
from .memory import check_endian, check_int, check_ptrsize

__all__ = (
    "BINMAPSIZE",
    "DEFAULT_GLIBC",
    "DEFAULT_PAGE_SIZE",
    "FLAG_BITS",
    "FLAG_NAMES",
    "GLIBC_LARGE_TCACHE",
    "GLIBC_MMAP_SET_CHUNK",
    "GLIBC_NO_FASTBINS",
    "IS_MMAPPED",
    "MAX_ALIGNMENT",
    "MMAP_HP",
    "NBINS",
    "NON_MAIN_ARENA",
    "NSMALLBINS",
    "NUM_BIN_SLOTS",
    "PREV_INUSE",
    "SIZE_BITS",
    "TCACHE_BINS_LIMIT",
    "TCACHE_COUNT_LIMIT",
    "TCACHE_LARGE_BINS",
    "TCACHE_MAX_BINS",
    "TCACHE_SMALL_BINS",
    "HeapParams",
    "check_page_size",
    "decode_flags",
    "encode_flags",
    "format_glibc_version",
    "format_size_range",
    "parse_glibc_version",
    "resolve_alignment",
)

PREV_INUSE = 0x1
IS_MMAPPED = 0x2
NON_MAIN_ARENA = 0x4
SIZE_BITS = PREV_INUSE | IS_MMAPPED | NON_MAIN_ARENA
FLAG_BITS: Tuple[Tuple[str, int], ...] = (
    ("PREV_INUSE", PREV_INUSE),
    ("IS_MMAPPED", IS_MMAPPED),
    ("NON_MAIN_ARENA", NON_MAIN_ARENA),
)
FLAG_NAMES: FrozenSet[str] = frozenset(name for name, _ in FLAG_BITS)

NBINS = 128
NSMALLBINS = 64
BINMAPSIZE = 4
NUM_BIN_SLOTS = NBINS * 2 - 2  # pointers in malloc_state.bins
TCACHE_SMALL_BINS = 64
TCACHE_LARGE_BINS = 12  # glibc 2.42+: sorted bins for chunks up to 4 MiB
TCACHE_MAX_BINS = TCACHE_SMALL_BINS  # bins of tcache_perthread_struct before glibc 2.42
TCACHE_BINS_LIMIT = 1024  # sanity cap for a caller-supplied bin count
TCACHE_COUNT_LIMIT = 0xFFFF  # MAX_TCACHE_COUNT (UINT16_MAX)
MAX_ALIGNMENT = 4096
DEFAULT_GLIBC: Tuple[int, int] = (2, 35)
DEFAULT_PAGE_SIZE = 4096
GLIBC_LARGE_TCACHE: Tuple[int, int] = (2, 42)
"""First version with 76 tcache bins whose ``num_slots[]`` count the free slots left."""
GLIBC_NO_FASTBINS: Tuple[int, int] = (2, 43)
"""First version without fastbins (``fastbinsY`` and ``have_fastchunks`` are gone)."""
GLIBC_MMAP_SET_CHUNK: Tuple[int, int] = (2, 43)
"""First version that builds mmapped chunks with ``mmap_set_chunk`` (trailing header, ``MMAP_HP`` flag)."""
MMAP_HP = 0x1
"""``prev_size`` bit of an mmapped chunk whose mapping uses huge pages (glibc 2.43+)."""

_VERSION_RE = re.compile(r"(\d{1,4})\.(\d{1,4})(?:\.(\d{1,4}))?", re.ASCII)


def decode_flags(size_field: int) -> FrozenSet[str]:
    """Names of the flag bits set in a raw ``mchunk_size`` value."""
    return frozenset(name for name, bit in FLAG_BITS if size_field & bit)


def encode_flags(flags: Union[int, Iterable[str]]) -> int:
    """Bit mask for ``flags`` given either as an int (0..7) or as flag names."""
    if isinstance(flags, bool):
        raise ParseError("flags must be an int mask or an iterable of flag names")
    if isinstance(flags, int):
        return check_int("flags", flags, 0, SIZE_BITS)
    if isinstance(flags, (str, bytes)):
        raise ParseError("flags must be an iterable of flag names, not a single string")
    try:
        names = list(flags)
    except TypeError:
        raise ParseError("flags must be an int mask or an iterable of flag names") from None
    mask = 0
    lookup = dict(FLAG_BITS)
    for name in names:
        if not isinstance(name, str) or name not in lookup:
            raise ParseError(f"unknown chunk flag {name!r}")
        mask |= lookup[name]
    return mask


def parse_glibc_version(value: object = None) -> Tuple[int, int]:
    """Normalise a glibc version given as ``"2.35"``, ``(2, 35)`` or ``None`` (default)."""
    if value is None:
        return DEFAULT_GLIBC
    if isinstance(value, str):
        text = value.strip().lower()
        for prefix in ("glibc-", "glibc ", "glibc", "v"):
            if text.startswith(prefix):
                text = text[len(prefix):].strip()
                break
        match = _VERSION_RE.fullmatch(text)
        if match is None:
            raise ParseError(f"cannot parse glibc version {value!r}; expected e.g. '2.35'")
        major, minor = int(match.group(1)), int(match.group(2))
    elif isinstance(value, (tuple, list)):
        if len(value) not in (2, 3):
            raise ParseError(f"glibc version must have two or three components, got {value!r}")
        major = check_int("glibc major version", value[0], 0, 9999)
        minor = check_int("glibc minor version", value[1], 0, 9999)
    else:
        raise ParseError(f"unsupported glibc version value {value!r}")
    if major != 2:
        raise ParseError(f"unsupported glibc major version {major}; only 2.x layouts are known")
    if minor > 999:
        raise ParseError(f"implausible glibc minor version {minor}")
    return (major, minor)


def format_glibc_version(version: Tuple[int, int]) -> str:
    return f"{version[0]}.{version[1]}"


def format_size_range(lo: int, hi: Optional[int]) -> str:
    """``"0x20"``, ``"0x400-0x430"`` or ``"0x80000+"`` (``hi`` ``None``: unbounded)."""
    if hi is None:
        return f"{lo:#x}+"
    if hi == lo:
        return f"{lo:#x}"
    return f"{lo:#x}-{hi:#x}"


def check_page_size(value: object) -> int:
    """A page size: a power of two between 4 KiB and 1 GiB."""
    size = check_int("page size", value, 4096, 1 << 30)
    if size & (size - 1):
        raise ParseError(f"page size must be a power of two, got {size:#x}")
    return size


def resolve_alignment(ptrsize: int, malloc_alignment: object = None) -> int:
    """``MALLOC_ALIGNMENT``: ``None``/0 selects ``2 * SIZE_SZ``.

    Explicit values must be powers of two between 8 and 4096.  glibc itself
    requires at least ``2 * SIZE_SZ``; 8 is accepted for 64-bit targets as a
    deliberately relaxed setting.  Architecture specific defaults (16 on i386,
    32-bit PowerPC and RV32 from glibc 2.26) are chosen by the caller, which
    knows the architecture.
    """
    ptrsize = check_ptrsize(ptrsize)
    if malloc_alignment is None:
        return 2 * ptrsize
    value = check_int("malloc_alignment", malloc_alignment, 0, MAX_ALIGNMENT)
    if value == 0:
        return 2 * ptrsize
    if value < 8:
        raise ParseError(f"malloc_alignment must be at least 8, got {value}")
    if value & (value - 1):
        raise ParseError(f"malloc_alignment must be a power of two, got {value}")
    return value


def _largebin_tail(size: int) -> int:
    if (size >> 9) <= 20:
        return 91 + (size >> 9)
    if (size >> 12) <= 10:
        return 110 + (size >> 12)
    if (size >> 15) <= 4:
        return 119 + (size >> 15)
    if (size >> 18) <= 2:
        return 124 + (size >> 18)
    return 126


@dataclass(frozen=True)
class HeapParams:
    """Target description that fixes the glibc heap layout.

    ``malloc_alignment`` 0/``None`` means ``2 * ptrsize``; ``glibc_version``
    ``None`` means :data:`DEFAULT_GLIBC`.
    """

    ptrsize: int = 8
    endian: str = "little"
    glibc_version: Tuple[int, int] = DEFAULT_GLIBC
    malloc_alignment: int = 0

    def __post_init__(self) -> None:
        ptrsize = check_ptrsize(self.ptrsize)
        object.__setattr__(self, "ptrsize", ptrsize)
        object.__setattr__(self, "endian", check_endian(self.endian))
        object.__setattr__(self, "glibc_version", parse_glibc_version(self.glibc_version))
        object.__setattr__(self, "malloc_alignment", resolve_alignment(ptrsize, self.malloc_alignment))

    # --- basic quantities -------------------------------------------------
    @property
    def size_sz(self) -> int:
        return self.ptrsize

    @property
    def chunk_hdr_sz(self) -> int:
        return 2 * self.ptrsize

    @property
    def align_mask(self) -> int:
        return self.malloc_alignment - 1

    @property
    def ptr_mask(self) -> int:
        return (1 << (8 * self.ptrsize)) - 1

    @property
    def min_chunk_size(self) -> int:
        """``offsetof(struct malloc_chunk, fd_nextsize)``."""
        return 4 * self.ptrsize

    @property
    def minsize(self) -> int:
        """``MINSIZE``: smallest legal chunk size."""
        return (self.min_chunk_size + self.align_mask) & ~self.align_mask

    # --- version dependent layout -----------------------------------------
    @property
    def has_attached_threads(self) -> bool:
        """``malloc_state.attached_threads`` exists (glibc 2.23+)."""
        return self.glibc_version >= (2, 23)

    @property
    def has_fastbins(self) -> bool:
        """Fastbins exist (removed in glibc 2.43)."""
        return self.glibc_version < GLIBC_NO_FASTBINS

    @property
    def has_have_fastchunks(self) -> bool:
        """``malloc_state.have_fastchunks`` exists (glibc 2.27 to 2.42)."""
        return (2, 27) <= self.glibc_version < GLIBC_NO_FASTBINS

    @property
    def has_tcache(self) -> bool:
        """The per-thread cache exists (glibc 2.26+)."""
        return self.glibc_version >= (2, 26)

    @property
    def tcache_counts_size(self) -> int:
        """Width of ``tcache_perthread_struct.counts[]`` entries: 1 before 2.30, 2 since."""
        return 2 if self.glibc_version >= (2, 30) else 1

    @property
    def tcache_nbins(self) -> int:
        """``TCACHE_MAX_BINS``: 64 before glibc 2.42, 64 small plus 12 large bins since."""
        if self.glibc_version >= GLIBC_LARGE_TCACHE:
            return TCACHE_SMALL_BINS + TCACHE_LARGE_BINS
        return TCACHE_SMALL_BINS

    @property
    def tcache_uses_slots(self) -> bool:
        """glibc 2.42+ keeps ``num_slots[]`` (free slots left) instead of ``counts[]`` (entries held)."""
        return self.glibc_version >= GLIBC_LARGE_TCACHE

    @property
    def tcache_fill_count(self) -> int:
        """``TCACHE_FILL_COUNT``, the default ``mp_.tcache_count``: 7, and 16 from glibc 2.43."""
        return 16 if self.glibc_version >= GLIBC_NO_FASTBINS else 7

    @property
    def tcache_key_kind(self) -> Optional[str]:
        """What ``tcache_entry.key`` holds.

        ``None`` before 2.29 (no key), ``"struct"`` for 2.29-2.33 (the owning
        ``tcache_perthread_struct``) and ``"random"`` from 2.34 (``tcache_key``).
        """
        if self.glibc_version < (2, 29):
            return None
        return "struct" if self.glibc_version < (2, 34) else "random"

    @property
    def safe_linking(self) -> bool:
        """glibc 2.32+ protects tcache ``next`` and fastbin ``fd`` pointers."""
        return self.glibc_version >= (2, 32)

    @property
    def heap_info_has_pagesize(self) -> bool:
        """``heap_info.pagesize`` exists (glibc 2.35+)."""
        return self.glibc_version >= (2, 35)

    @property
    def heap_info_size(self) -> int:
        """``sizeof(heap_info)``: the fields plus the pad that aligns the first chunk's user pointer."""
        fields = 5 if self.heap_info_has_pagesize else 4
        raw = fields * self.ptrsize
        return raw + (-(raw + self.chunk_hdr_sz) & self.align_mask)

    @property
    def default_heap_max_size(self) -> int:
        """``HEAP_MAX_SIZE`` (``2 * DEFAULT_MMAP_THRESHOLD_MAX``): 64 MiB on 64-bit, 1 MiB on 32-bit."""
        return (64 << 20) if self.ptrsize == 8 else (1 << 20)

    # --- mmapped chunks ------------------------------------------------------
    @property
    def mmap_set_chunk(self) -> bool:
        """Mmapped chunks come from ``mmap_set_chunk`` (glibc 2.43+): trailing header, ``MMAP_HP`` flag."""
        return self.glibc_version >= GLIBC_MMAP_SET_CHUNK

    def mmap_base_offset(self, prev_size: int) -> int:
        """``mmap_base_offset``: distance from the mapping start to an mmapped chunk (its ``prev_size``)."""
        return prev_size & ~MMAP_HP if self.mmap_set_chunk else prev_size

    def mmap_is_hp(self, prev_size: int) -> bool:
        """``mmap_is_hp``: the mmapped chunk's mapping uses huge pages (always false before glibc 2.43)."""
        return self.mmap_set_chunk and bool(prev_size & MMAP_HP)

    def mmap_size(self, prev_size: int, size: int) -> int:
        """``mmap_size``: length of the mapping that holds an mmapped chunk, the length munmap() gets.

        Before glibc 2.43 it is ``prev_size + size``; from 2.43 the chunk size
        leaves out a trailing ``CHUNK_HDR_SZ``, which is added back.
        """
        extra = self.chunk_hdr_sz if self.mmap_set_chunk else 0
        return self.mmap_base_offset(prev_size) + size + extra

    def mmapped_usable_size(self, size: int) -> int:
        """``malloc_usable_size`` of an mmapped chunk of ``size`` (no memory tagging).

        Before glibc 2.43 the whole chunk except its header is usable
        (``size - CHUNK_HDR_SZ``); from 2.43 the trailing header lets the chunk
        borrow the following ``prev_size`` like any other (``size - SIZE_SZ``).
        """
        usable = size - (self.size_sz if self.mmap_set_chunk else self.chunk_hdr_sz)
        return max(0, usable)

    def set_max_fast(self, value: int) -> int:
        """``global_max_fast`` after ``set_max_fast(value)``."""
        if value == 0:
            return self.min_chunk_size // 2
        return (value + self.size_sz) & ~self.align_mask

    @property
    def default_max_fast(self) -> int:
        """``global_max_fast`` after initialisation (``DEFAULT_MXFAST``)."""
        return self.set_max_fast(64 * self.size_sz // 4)

    @property
    def max_fast_limit(self) -> int:
        """Largest ``global_max_fast`` that ``mallopt(M_MXFAST)`` can set (``MAX_FAST_SIZE``)."""
        return self.set_max_fast(self.max_fast_size)

    # --- size arithmetic --------------------------------------------------
    def request2size(self, req: int) -> int:
        """Chunk size glibc uses for a ``malloc(req)`` request."""
        total = check_int("request", req) + self.size_sz + self.align_mask
        if total < self.minsize:
            return self.minsize
        return total & ~self.align_mask

    @property
    def max_fast_size(self) -> int:
        """``MAX_FAST_SIZE``."""
        return 80 * self.size_sz // 4

    @property
    def nfastbins(self) -> int:
        """``NFASTBINS``: entries in ``malloc_state.fastbinsY`` (0 from glibc 2.43, which has none)."""
        if not self.has_fastbins:
            return 0
        return self.fastbin_index(self.request2size(self.max_fast_size)) + 1

    @property
    def _fastbin_shift(self) -> int:
        return 4 if self.size_sz == 8 else 3

    def fastbin_index(self, size: int) -> int:
        return (size >> self._fastbin_shift) - 2

    def fastbin_size(self, index: int) -> int:
        """Smallest chunk size that maps to fastbin ``index``."""
        return (index + 2) << self._fastbin_shift

    @property
    def smallbin_correction(self) -> int:
        return 1 if self.malloc_alignment > self.chunk_hdr_sz else 0

    @property
    def min_large_size(self) -> int:
        """``MIN_LARGE_SIZE``: smallest size served by a large bin."""
        return (NSMALLBINS - self.smallbin_correction) * self.malloc_alignment

    def in_smallbin_range(self, size: int) -> bool:
        return size < self.min_large_size

    @property
    def _smallbin_shift(self) -> int:
        return 4 if self.malloc_alignment == 16 else 3

    def smallbin_index(self, size: int) -> int:
        return (size >> self._smallbin_shift) + self.smallbin_correction

    def largebin_index(self, size: int) -> int:
        if self.size_sz == 8:
            if (size >> 6) <= 48:
                return 48 + (size >> 6)
        elif self.malloc_alignment == 16:
            if (size >> 6) <= 45:
                return 49 + (size >> 6)
        elif (size >> 6) <= 38:
            return 56 + (size >> 6)
        return _largebin_tail(size)

    def bin_index(self, size: int) -> int:
        """Index of the regular bin (2..126) a free chunk of ``size`` belongs to."""
        if self.in_smallbin_range(size):
            return self.smallbin_index(size)
        return self.largebin_index(size)

    def bin_size_range(self, index: int) -> Tuple[int, Optional[int]]:
        """``(smallest, largest)`` chunk size of regular bin ``index``.

        ``largest`` is ``None`` for the unbounded bins (unsorted and the last
        large bin).  Large-bin bounds are found by bisecting :meth:`bin_index`,
        which never decreases as the size grows.  An index no size maps to
        gives an empty range (``largest < smallest``).
        """
        index = check_int("bin index", index, 1, NBINS - 1)
        step = self.malloc_alignment
        if index == 1:
            return self.minsize, None
        if index < NSMALLBINS:
            size = (index - self.smallbin_correction) << self._smallbin_shift
            return size, size
        top = self.ptr_mask & ~self.align_mask

        def first_at_least(target: int) -> Optional[int]:
            if self.bin_index(top) < target:
                return None
            lo, hi = self.min_large_size, top
            while lo < hi:
                mid = (lo + hi) // 2 & ~self.align_mask
                if self.bin_index(mid) >= target:
                    hi = mid
                else:
                    lo = mid + step
            return lo

        lo = first_at_least(index)
        if lo is None:
            return top + step, top
        if self.bin_index(lo) != index:
            return lo, lo - step
        nxt = first_at_least(index + 1)
        return lo, (None if nxt is None else nxt - step)

    def csize2tidx(self, size: int) -> int:
        """Small tcache bin index for a chunk size (negative for sizes below MINSIZE).

        glibc 2.42 and later round down (``(x - MINSIZE) / MALLOC_ALIGNMENT``);
        earlier versions round up, which only matters for a misaligned size.
        """
        if self.glibc_version >= GLIBC_LARGE_TCACHE:
            return (size - self.minsize) // self.malloc_alignment
        return (size - self.minsize + self.malloc_alignment - 1) // self.malloc_alignment

    def tidx2csize(self, index: int) -> int:
        """Chunk size held by small tcache bin ``index``."""
        return index * self.malloc_alignment + self.minsize

    @property
    def max_tcache_small_size(self) -> int:
        """``MAX_TCACHE_SMALL_SIZE``: the largest chunk size of the small tcache bins."""
        return self.tidx2csize(TCACHE_SMALL_BINS - 1)

    @property
    def tcache_large_pivot(self) -> int:
        """The ``MAX_TCACHE_SMALL_SIZE`` that ``large_csize2tidx`` measures bit widths against.

        glibc 2.42 defines it as ``tidx2usize(63)`` (the usable size, chunk size
        minus SIZE_SZ); glibc 2.43 changed it to ``tidx2csize(63)``.
        """
        if GLIBC_LARGE_TCACHE <= self.glibc_version < GLIBC_NO_FASTBINS:
            return self.max_tcache_small_size - self.size_sz
        return self.max_tcache_small_size

    def tcache_index(self, size: int, nbins: Optional[int] = None) -> Optional[int]:
        """tcache bin for a chunk ``size``, or ``None`` when no bin holds it.

        Small bins (0..63) hold one size each; from glibc 2.42 the large bins
        64..75 hold all sizes of one bit width each (``large_csize2tidx``).
        """
        nbins = self.tcache_nbins if nbins is None else nbins
        if size < self.minsize:
            return None
        index = self.csize2tidx(size)
        if index < TCACHE_SMALL_BINS:
            return index if index < nbins else None
        if nbins <= TCACHE_SMALL_BINS:
            return None
        index = TCACHE_SMALL_BINS + size.bit_length() - self.tcache_large_pivot.bit_length()
        return index if index < nbins else None

    def tcache_size_range(self, index: int) -> Tuple[int, int]:
        """``(smallest, largest)`` chunk size of tcache bin ``index``."""
        index = check_int("tcache bin index", index, 0, TCACHE_BINS_LIMIT - 1)
        if index < TCACHE_SMALL_BINS:
            size = self.tidx2csize(index)
            return size, size
        width = self.tcache_large_pivot.bit_length() + index - TCACHE_SMALL_BINS
        lo = max(1 << (width - 1), self.tidx2csize(TCACHE_SMALL_BINS))
        lo = (lo + self.align_mask) & ~self.align_mask
        hi = ((1 << width) - 1) & ~self.align_mask
        return lo, hi

    # --- tcache structure -------------------------------------------------
    def tcache_entries_offset(self, nbins: Optional[int] = None, counts_size: Optional[int] = None) -> int:
        nbins = self.tcache_nbins if nbins is None else nbins
        width = self.tcache_counts_size if counts_size is None else counts_size
        raw = width * nbins
        return (raw + self.ptrsize - 1) // self.ptrsize * self.ptrsize

    def tcache_struct_size(self, nbins: Optional[int] = None, counts_size: Optional[int] = None) -> int:
        """``sizeof(tcache_perthread_struct)``."""
        nbins = self.tcache_nbins if nbins is None else nbins
        return self.tcache_entries_offset(nbins, counts_size) + nbins * self.ptrsize

    def tcache_chunk_size(self, nbins: Optional[int] = None, counts_size: Optional[int] = None) -> int:
        """Size of the chunk that holds the ``tcache_perthread_struct``."""
        return self.request2size(self.tcache_struct_size(nbins, counts_size))

    # --- alignment ----------------------------------------------------------
    def aligned(self, value: int) -> bool:
        """``aligned_OK``: ``value`` is a multiple of ``MALLOC_ALIGNMENT``."""
        return (value & self.align_mask) == 0

    def misaligned_chunk(self, addr: int) -> bool:
        """``misaligned_chunk``: the user pointer of the chunk at ``addr`` is misaligned."""
        return ((addr + self.chunk_hdr_sz) & self.align_mask) != 0

    def first_chunk_at(self, addr: int) -> int:
        """First address at or above ``addr`` whose user pointer is aligned (glibc's front correction)."""
        return addr + (-(addr + self.chunk_hdr_sz) & self.align_mask)

    def with_version(self, version: object) -> "HeapParams":
        """Copy with another glibc version."""
        return HeapParams(self.ptrsize, self.endian, parse_glibc_version(version), self.malloc_alignment)

    def with_alignment(self, alignment: int) -> "HeapParams":
        """Copy with another ``MALLOC_ALIGNMENT``."""
        return HeapParams(self.ptrsize, self.endian, self.glibc_version, alignment)

    def describe(self) -> str:
        return (
            f"{8 * self.ptrsize}-bit {self.endian}-endian, glibc {format_glibc_version(self.glibc_version)}, "
            f"MALLOC_ALIGNMENT {self.malloc_alignment:#x}, MINSIZE {self.minsize:#x}"
        )
