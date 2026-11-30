"""Flag, size-ceiling, tcache-ceiling and order checks of check_consistency."""

from __future__ import annotations

import pytest

from heap_lens.core.bins import BinWalk
from heap_lens.core.checks import ARENA_MAIN, ARENA_THREAD, CHECK_KINDS, check_consistency
from heap_lens.core.chunk import encode_chunk_header, parse_chunk
from heap_lens.core.errors import ParseError
from heap_lens.core.params import HeapParams


def chunk(addr, size, flags=1, prev_size=0):
    return parse_chunk(encode_chunk_header(prev_size, size, flags), 0, 8, base=addr)


def kinds(issues):
    return {(issue.kind, issue.addr) for issue in issues}


def test_every_new_kind_is_documented():
    for kind in ("corrupted_fd_nextsize", "corrupted_bk_nextsize", "tcache_order", "tcache_count_exceeded",
                 "non_main_arena_mismatch", "mmapped_in_arena"):
        assert kind in CHECK_KINDS


def test_non_main_arena_in_the_main_arena():
    chunks = [chunk(0x1000, 0x20), chunk(0x1020, 0x20, 1 | 4), chunk(0x1040, 0x40)]
    assert kinds(check_consistency(chunks, arena_kind=ARENA_MAIN, top=0x1040)) == {
        ("non_main_arena_mismatch", 0x1020)}
    assert check_consistency(chunks, top=0x1040) == []  # unknown arena kind: no flag checks


def test_non_main_arena_in_a_thread_arena():
    flagged = 1 | 4
    chunks = [chunk(0x1000, 0x20, flagged), chunk(0x1020, 0x20, 1), chunk(0x1040, 0x20, flagged),
              chunk(0x1060, 0x40, 1)]
    issues = check_consistency(chunks, {"tcache[0]": [0x1040]}, arena_kind=ARENA_THREAD, top=0x1060)
    assert kinds(issues) == {("non_main_arena_mismatch", 0x1020)}  # in use without the flag; top is exempt
    cached = [chunk(0x1000, 0x20, 1), chunk(0x1020, 0x40, 1)]
    issues = check_consistency(cached, {"fastbin[0]": [0x1000]}, arena_kind=ARENA_THREAD, top=0x1020)
    assert [issue.kind for issue in issues] == ["non_main_arena_mismatch"] and "fastbin[0]" in issues[0].detail
    exempt = check_consistency(chunks, {"tcache[0]": [0x1040]}, arena_kind=ARENA_THREAD, top=0x1060,
                               fencepost_addrs=[0x1020])
    assert exempt == []  # a fencepost written by sysmalloc carries no NON_MAIN_ARENA bit


def test_mmapped_chunks_in_arenas_and_free_lists():
    chunks = [chunk(0x1000, 0x20), chunk(0x1020, 0x40, 1 | 2), chunk(0x1060, 0x40)]
    assert ("mmapped_in_arena", 0x1020) in kinds(check_consistency(chunks, arena_kind=ARENA_MAIN, top=0x1060))
    issues = check_consistency(chunks, {"fastbin[0]": [0x1020]}, top=0x1060)
    assert ("mmapped_in_arena", 0x1020) in kinds(issues)
    walk = BinWalk(kind="unsorted", label="unsorted", index=1, head=0x9000, entries=(0x5000,), sizes=(0x40,),
                   status="ok", flag_bits=(1 | 2 | 4,))
    issues = check_consistency([], [walk], arena_kind=ARENA_MAIN)
    assert kinds(issues) == {("mmapped_in_arena", 0x5000), ("non_main_arena_mismatch", 0x5000)}


def test_sizes_not_below_system_mem():
    chunks = [chunk(0x1000, 0x20), chunk(0x1020, 0x30000), chunk(0x31020, 0x40)]
    issues = check_consistency(chunks, top=0x31020, system_mem=0x21000)
    assert [(issue.kind, issue.addr) for issue in issues if issue.kind == "invalid_size"] == [("invalid_size", 0x1020)]
    assert "free(): invalid next size" in next(issue.detail for issue in issues if issue.kind == "invalid_size")
    walk = BinWalk(kind="unsorted", label="unsorted", index=1, head=0x9000, entries=(0x7000,), sizes=(0x40000,),
                   status="ok")
    issues = check_consistency([], [walk], system_mem=0x21000)
    assert ("invalid_size", 0x7000) in kinds(issues)
    assert "malloc(): invalid size (unsorted)" in issues[0].detail


def test_tcache_count_ceiling_and_detail_patterns():
    entries = tuple(range(0x1010, 0x1010 + 9 * 0x20, 0x20))
    full = BinWalk(kind="tcache", label="tcache[0]", index=0, head=entries[0], entries=entries, sizes=(0x20,) * 9,
                   status="ok", expected_count=9, count_field=9, slot_addr=0x880, entry_offset=16)
    issues = check_consistency([], [full], tcache_count=7)
    assert [(issue.kind, issue.severity) for issue in issues] == [("tcache_count_exceeded", "warning")]
    assert "mp_.tcache_count (7)" in issues[0].detail
    assert check_consistency([], [full], tcache_count=9) == []
    empty = BinWalk(kind="tcache", label="tcache[2]", index=2, head=0, entries=(), sizes=(), status="ok",
                    expected_count=3, count_field=3, slot_addr=0x890, entry_offset=16)
    detail = check_consistency([], [empty])[0].detail
    assert "counts[2] is 3 but the list holds 0" in detail and "entries[] is NULL" in detail
    orphan = BinWalk(kind="tcache", label="tcache[1]", index=1, head=0x1010, entries=(0x1010,), sizes=(0x30,),
                     status="ok", expected_count=0, count_field=0, slot_addr=0x888, entry_offset=16)
    new = check_consistency([], [orphan], params=HeapParams(glibc_version=(2, 35)))
    assert "glibc 2.30+ never hands these entries out" in new[0].detail
    old = check_consistency([], [orphan], params=HeapParams(glibc_version=(2, 27)))
    assert "decrements the count below zero" in old[0].detail
    slots = BinWalk(kind="tcache", label="tcache[0]", index=0, head=0, entries=(), sizes=(), status="ok",
                    expected_count=None, count_field=9, count_kind="num_slots", slot_addr=0x900, entry_offset=16)
    assert "num_slots[0] is 9, more than tcache_count allows" in check_consistency([], [slots])[0].detail
    shown = BinWalk(kind="tcache", label="tcache[0]", index=0, head=0x1010, entries=(0x1010,), sizes=(0x20,),
                    status="ok", expected_count=2, count_field=5, count_kind="num_slots", slot_addr=0x900,
                    entry_offset=16)
    assert "so 2 entries are expected" in check_consistency([], [shown])[0].detail


def test_large_tcache_bins_must_be_sorted():
    params = HeapParams(glibc_version=(2, 42))
    entries = (0x1010, 0x2010)
    walk = BinWalk(kind="tcache", label="tcache[64]", index=64, head=entries[0], entries=entries,
                   sizes=(0x500, 0x440), status="ok", entry_offset=16)
    issues = check_consistency([], [walk], params=params)
    assert [issue.kind for issue in issues] == ["tcache_order"]
    walk_ok = BinWalk(kind="tcache", label="tcache[64]", index=64, head=entries[0], entries=entries,
                      sizes=(0x440, 0x500), status="ok", entry_offset=16)
    assert check_consistency([], [walk_ok], params=params) == []
    wrong_bin = BinWalk(kind="tcache", label="tcache[65]", index=65, head=entries[0], entries=entries[:1],
                        sizes=(0x440,), status="ok", entry_offset=16)
    assert "belongs in tcache[64]" in check_consistency([], [wrong_bin], params=params)[0].detail
    huge = BinWalk(kind="tcache", label="tcache[5]", index=5, head=entries[0], entries=entries[:1],
                   sizes=(0x500000,), status="ok", entry_offset=16)
    assert "belongs in no tcache bin" in check_consistency([], [huge], params=params)[0].detail


def test_nextsize_errors_become_issues():
    walk = BinWalk(kind="largebin", label="largebin[64]", index=64, head=0x9000, entries=(0x1000,), sizes=(0x400,),
                   status="ok", nextsize_errors=(("corrupted_bk_nextsize", 0x1000, "bad"),))
    assert [(issue.kind, issue.detail) for issue in check_consistency([], [walk])] == [("corrupted_bk_nextsize", "bad")]


def test_argument_validation_of_new_options():
    with pytest.raises(ParseError):
        check_consistency([], arena_kind="other")
    with pytest.raises(ParseError):
        check_consistency([], params="64-bit")  # type: ignore[arg-type]
    with pytest.raises(ParseError):
        check_consistency([], system_mem=-1)
    with pytest.raises(ParseError):
        check_consistency([], tcache_count=1 << 20)
    with pytest.raises(ParseError):
        check_consistency([], fencepost_addrs=[-1])
