"""glibc 2.32+ safe-linking ("pointer protection") of tcache and fastbin links.

As glibc's public ``malloc/malloc.c`` describes it (``PROTECT_PTR`` and
``REVEAL_PTR``), a protected link is stored as ``(pos >> 12) XOR ptr``,
where ``pos`` is the address the link itself is stored at (the ``next``
field of a tcache entry, the ``fd`` field of a fastbin chunk); applying the
same operation again reveals the pointer.  Bin heads in the arena and in
``tcache_perthread_struct`` are stored unprotected.
"""

from __future__ import annotations

from typing import Optional

from .errors import ParseError
from .memory import check_int, check_ptrsize

__all__ = (
    "DEFAULT_HEAP_SPAN",
    "PAGE_SHIFT",
    "deobfuscate_ptr",
    "demangle_ptr",
    "detect_safe_linking",
    "protect_ptr",
    "reveal_ptr",
)

PAGE_SHIFT = 12
DEFAULT_HEAP_SPAN = 64 * 1024 * 1024
"""Heap window assumed by :func:`detect_safe_linking` when no end is given (``HEAP_MAX_SIZE`` on 64-bit)."""


def _mask(ptrsize: int) -> int:
    return (1 << (8 * check_ptrsize(ptrsize))) - 1


def protect_ptr(pos: int, ptr: int, *, ptrsize: int = 8) -> int:
    """glibc ``PROTECT_PTR(pos, ptr)``: ``(pos >> 12) ^ ptr``."""
    mask = _mask(ptrsize)
    pos = check_int("pos", pos, 0, mask)
    ptr = check_int("ptr", ptr, 0, mask)
    return ((pos >> PAGE_SHIFT) ^ ptr) & mask


def reveal_ptr(pos: int, stored: int, *, ptrsize: int = 8) -> int:
    """glibc ``REVEAL_PTR``: recover the pointer ``stored`` at address ``pos``.

    Protection is an involution, so this is the same computation as
    :func:`protect_ptr`.
    """
    return protect_ptr(pos, stored, ptrsize=ptrsize)


def demangle_ptr(ptr: int, base: int) -> int:
    """Reveal the safe-linked value ``ptr`` using ``base`` as the storage position.

    Computes ``(base >> 12) ^ ptr``, i.e. glibc's ``REVEAL_PTR`` with
    ``pos = base``.  ``ptr`` is the protected value read from memory and
    ``base`` the address it was read from.  Passing the heap base instead of
    the exact position is only exact for values stored in the heap's first
    4 KiB page, because only bits 12 and up of ``pos`` matter.
    """
    ptr = check_int("ptr", ptr)
    base = check_int("base", base)
    return (base >> PAGE_SHIFT) ^ ptr


def deobfuscate_ptr(stored: int, *, ptrsize: int = 8) -> int:
    """Recover a protected pointer without knowing where it was stored.

    Solves ``stored = ptr ^ (ptr >> 12)`` by fixed-point iteration, which is
    exact whenever the pointer and its storage address share the same page
    number (``pos >> 12 == ptr >> 12``), the common case for a tcache or
    fastbin list inside one heap page.
    """
    mask = _mask(ptrsize)
    stored = check_int("stored", stored, 0, mask)
    width = mask.bit_length()
    value = stored
    for _ in range((width + PAGE_SHIFT - 1) // PAGE_SHIFT):
        value = stored ^ (value >> PAGE_SHIFT)
    return value & mask


def _xor_range_intersects(k_lo: int, k_hi: int, m: int, lo: int, hi: int) -> bool:
    """Is there a ``k`` in ``[k_lo, k_hi]`` with ``lo <= k ^ m < hi``?

    ``[k_lo, k_hi]`` is split into aligned power-of-two blocks; XOR with ``m``
    maps each block onto another aligned block of the same size, which is then
    intersected with ``[lo, hi)``.  O(bit length), no iteration over keys.
    """
    if k_lo > k_hi or lo >= hi:
        return False
    start = k_lo
    end = k_hi + 1
    while start < end:
        size = start & -start
        if size == 0:
            size = 1 << (end - start).bit_length()
        while size > end - start:
            size >>= 1
        block_lo = (start ^ m) & ~(size - 1)
        if block_lo < hi and lo < block_lo + size:
            return True
        start += size
    return False


def detect_safe_linking(
    fastbin_ptr: int,
    heap_base: int,
    *,
    heap_end: Optional[int] = None,
    pos: Optional[int] = None,
    ptrsize: int = 8,
) -> bool:
    """Guess whether a fastbin ``fd`` (or tcache ``next``) value is protected.

    ``fastbin_ptr`` is the link value read from a free chunk, ``heap_base``
    the start of the heap it lives in.  The heap is assumed to span
    ``[heap_base, heap_end)`` (default: :data:`DEFAULT_HEAP_SPAN` bytes).
    Returns ``True`` when the value is *not* a plausible raw link (``NULL`` or
    a pointer into the heap) but *is* a plausible protected one: a protected
    ``NULL`` (``pos >> 12``) or ``(pos >> 12) ^ value`` landing inside the heap
    for some storage position ``pos`` inside the heap (or for the exact
    ``pos`` when given).
    """
    mask = _mask(ptrsize)
    value = check_int("fastbin_ptr", fastbin_ptr, 0, mask)
    heap_base = check_int("heap_base", heap_base, 0, mask)
    if heap_end is None:
        heap_end = min(heap_base + DEFAULT_HEAP_SPAN, mask + 1)
    heap_end = check_int("heap_end", heap_end, 0, mask + 1)
    if heap_end <= heap_base:
        raise ParseError(f"heap_end {heap_end:#x} must be above heap_base {heap_base:#x}")
    if value == 0 or heap_base <= value < heap_end:
        return False
    if pos is not None:
        pos = check_int("pos", pos, 0, mask)
        key_lo = key_hi = pos >> PAGE_SHIFT
    else:
        key_lo, key_hi = heap_base >> PAGE_SHIFT, (heap_end - 1) >> PAGE_SHIFT
    if key_lo <= value <= key_hi:
        return True  # a protected NULL terminator
    return _xor_range_intersects(key_lo, key_hi, value, heap_base, heap_end)
