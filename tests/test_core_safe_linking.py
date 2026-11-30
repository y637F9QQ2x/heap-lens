"""Safe-linking, checked against glibc's definition.

glibc 2.32 malloc/malloc.c::

    #define PROTECT_PTR(pos, ptr) ((__typeof (ptr)) ((((size_t) pos) >> 12) ^ ((size_t) ptr)))
    #define REVEAL_PTR(ptr)  PROTECT_PTR (&ptr, ptr)

The vectors below are evaluated by hand from that definition, e.g.
(0x55555555b2a0 >> 12) ^ 0x55555555b2c0 = 0x55555555b ^ 0x55555555b2c0 = 0x55500000e79b.
"""

from __future__ import annotations

import random

import pytest

from heap_lens.core.errors import ParseError
from heap_lens.core.safe_linking import (
    DEFAULT_HEAP_SPAN,
    _xor_range_intersects,
    deobfuscate_ptr,
    demangle_ptr,
    detect_safe_linking,
    protect_ptr,
    reveal_ptr,
)

HEAP = 0x555555559000

VECTORS = [
    # (ptrsize, pos, ptr, protected)
    (8, 0x55555555B2A0, 0x55555555B2C0, 0x55500000E79B),
    (8, 0x5555555592A0, 0x0, 0x555555559),  # a protected NULL leaks pos >> 12
    (8, 0x5555555592A0, 0x5555555592C0, 0x55500000C799),
    (8, 0x0000000000000FFF, 0x1234, 0x1234),  # positions below 4 KiB do not change the value
    (8, 0x7FFFF7E19C90, 0x7FFFF7E19C90, 0x7FF8081EE289),
    (4, 0x5655A1B0, 0x5655A1C8, 0x5650C492),
]


@pytest.mark.parametrize("ptrsize, pos, ptr, protected", VECTORS)
def test_protect_reveal_known_answers(ptrsize, pos, ptr, protected):
    assert protect_ptr(pos, ptr, ptrsize=ptrsize) == protected
    assert reveal_ptr(pos, protected, ptrsize=ptrsize) == ptr
    assert demangle_ptr(protected, pos) == ptr


def test_demangle_ptr_formula():
    assert demangle_ptr(0x55500000E79B, 0x55555555B2A0) == (0x55555555B2A0 >> 12) ^ 0x55500000E79B
    # with only the heap base, demangling is exact for pointers stored in the heap's first page
    assert demangle_ptr(protect_ptr(HEAP + 0x2A0, HEAP + 0x2C0), HEAP) == HEAP + 0x2C0
    for bad in ((-1, 0), (0, -1), ("1", 0), (0, None), (1 << 64, 0)):
        with pytest.raises(ParseError):
            demangle_ptr(*bad)


def test_protect_validates_width():
    with pytest.raises(ParseError):
        protect_ptr(1 << 32, 0, ptrsize=4)
    with pytest.raises(ParseError):
        protect_ptr(0, 1 << 64)
    with pytest.raises(ParseError):
        protect_ptr(0, 0, ptrsize=2)
    assert protect_ptr((1 << 64) - 1, (1 << 64) - 1) == ((1 << 64) - 1) ^ ((1 << 52) - 1)


def test_protection_is_an_involution():
    rng = random.Random(42)
    for _ in range(2000):
        size = rng.choice((4, 8))
        pos = rng.getrandbits(8 * size)
        ptr = rng.getrandbits(8 * size)
        assert reveal_ptr(pos, protect_ptr(pos, ptr, ptrsize=size), ptrsize=size) == ptr


def test_deobfuscate_same_page():
    assert deobfuscate_ptr(0x55500000E79B) == 0x55555555B2C0
    assert deobfuscate_ptr(0x5650C492, ptrsize=4) == 0x5655A1C8
    rng = random.Random(42)
    for _ in range(2000):
        size = rng.choice((4, 8))
        ptr = rng.getrandbits(8 * size)
        pos = (ptr & ~0xFFF) | rng.getrandbits(12)  # same page as the pointer
        assert deobfuscate_ptr(protect_ptr(pos, ptr, ptrsize=size), ptrsize=size) == ptr
    with pytest.raises(ParseError):
        deobfuscate_ptr(-1)
    with pytest.raises(ParseError):
        deobfuscate_ptr(1 << 32, ptrsize=4)


def test_detect_safe_linking_known_cases():
    assert detect_safe_linking(0x55500000E79B, HEAP) is True
    assert detect_safe_linking(0x555555559, HEAP) is True  # protected NULL terminator
    assert detect_safe_linking(0x55555555B2C0, HEAP) is False  # raw heap pointer
    assert detect_safe_linking(0, HEAP) is False  # raw NULL
    assert detect_safe_linking(0x4141414141414141, HEAP) is False  # garbage
    assert detect_safe_linking(0x55500000E79B, HEAP, pos=0x55555555B2A0) is True
    assert detect_safe_linking(0x55500000E79B, HEAP, pos=0x7FFFF7E19000) is False
    assert detect_safe_linking(0x5650C492, 0x5655A000, ptrsize=4) is True
    assert detect_safe_linking(0x5655A1C8, 0x5655A000, ptrsize=4) is False


def test_detect_respects_heap_end():
    far_target = HEAP + 0x2000000
    stored = protect_ptr(far_target - 0x20, far_target)
    assert detect_safe_linking(stored, HEAP) is True  # within the default 64 MiB window
    assert detect_safe_linking(stored, HEAP, heap_end=HEAP + 0x1000) is False
    assert detect_safe_linking(stored, HEAP, heap_end=HEAP + 0x2001000) is True


def test_detect_argument_errors():
    for kwargs in ({"heap_end": HEAP}, {"heap_end": HEAP - 1}, {"pos": -1}, {"ptrsize": 3}, {"heap_end": "x"}):
        with pytest.raises(ParseError):
            detect_safe_linking(0x1234, HEAP, **kwargs)
    with pytest.raises(ParseError):
        detect_safe_linking(1 << 64, HEAP)
    with pytest.raises(ParseError):
        detect_safe_linking(0, -1)
    assert detect_safe_linking(1, (1 << 64) - DEFAULT_HEAP_SPAN // 2) in (True, False)


def _brute_force(k_lo, k_hi, m, lo, hi):
    return any(lo <= (k ^ m) < hi for k in range(k_lo, k_hi + 1))


def test_xor_range_intersection_matches_brute_force():
    rng = random.Random(42)
    for _ in range(3000):
        bits = rng.choice((4, 6, 8, 10))
        k_lo = rng.getrandbits(bits)
        k_hi = k_lo + rng.randrange(0, 40)
        m = rng.getrandbits(bits + 2)
        lo = rng.getrandbits(bits + 2)
        hi = lo + rng.randrange(0, 64)
        assert _xor_range_intersects(k_lo, k_hi, m, lo, hi) == _brute_force(k_lo, k_hi, m, lo, hi)
    assert _xor_range_intersects(5, 4, 0, 0, 100) is False
    assert _xor_range_intersects(0, 0, 0, 0, 1) is True
    assert _xor_range_intersects(0, 10, 0, 5, 5) is False


def test_detect_matches_definition_on_random_heaps():
    """Positive: a protected in-heap pointer is detected for any storage position inside the heap."""
    rng = random.Random(42)
    hits = 0
    for _ in range(2000):
        base = (rng.getrandbits(36) << 12) | 0x500000000000
        span = rng.choice((0x21000, 0x100000, 0x4000000))
        pos = base + rng.randrange(0, span, 16)
        target = base + rng.randrange(0, span, 16)
        stored = protect_ptr(pos, target)
        result = detect_safe_linking(stored, base, heap_end=base + span)
        if base <= stored < base + span:
            assert result is False
        else:
            assert result is True
            hits += 1
        assert detect_safe_linking(target, base, heap_end=base + span) is False
    assert hits > 1900
