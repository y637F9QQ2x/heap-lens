from __future__ import annotations

import random

import pytest

from heap_lens.core.bins import (
    STATUS_CYCLE,
    STATUS_LIMIT,
    STATUS_NULL,
    STATUS_OK,
    STATUS_UNMAPPED,
    BinWalk,
    TcacheState,
    TcacheWalk,
)
from heap_lens.core.checks import (
    CHECK_KINDS,
    SEVERITY_ERROR,
    SEVERITY_WARNING,
    Issue,
    check_consistency,
    fenceposts,
    sort_issues,
)
from heap_lens.core.chunk import encode_chunk_header, parse_chunk
from heap_lens.core.errors import ParseError
from heap_lens.core.params import HeapParams

BASE = 0x555555559000


def mk(addr, size, *, prev_inuse=True, prev_size=0, flags=(), ptrsize=8):
    names = set(flags) | ({"PREV_INUSE"} if prev_inuse else set())
    return parse_chunk(encode_chunk_header(prev_size, size, names, ptrsize), 0, ptrsize, base=addr)


def heap(*specs):
    """Consecutive chunks from (size, kwargs) specs starting at BASE."""
    chunks, addr = [], BASE
    for size, kwargs in specs:
        chunks.append(mk(addr, size, **kwargs))
        addr += size
    return chunks


def kinds(issues):
    return [issue.kind for issue in issues]


def walk(label, kind, index, entries, *, status=STATUS_OK, bad_from=None, bad_value=None, sizes=None,
         bk_errors=(), expected_count=None, slot_addr=None, entry_offset=0, ptrsize=8):
    return BinWalk(kind=kind, label=label, index=index, head=entries[0] if entries else 0, entries=tuple(entries),
                   sizes=tuple(sizes) if sizes is not None else (None,) * len(entries), status=status,
                   bad_from=bad_from, bad_value=bad_value, bk_errors=tuple(bk_errors), expected_count=expected_count,
                   slot_addr=slot_addr, entry_offset=entry_offset, ptrsize=ptrsize)


def test_consistent_heap_has_no_issues():
    chunks = heap((0x20, {}), (0x90, {}), (0x20, {"prev_inuse": False, "prev_size": 0x90}), (0x20, {}),
                  (0x1000, {}))
    bins = {"tcache[0]": [chunks[0].addr], "unsorted": [chunks[1].addr], "fastbin[0]": [chunks[3].addr]}
    assert check_consistency(chunks, bins) == []
    assert check_consistency([], None) == [] and check_consistency(None) == []


def test_size_and_alignment_checks():
    chunks = [mk(BASE, 0x10), mk(BASE + 0x10, 0x28), mk(BASE + 0x48, 0x20), mk(BASE + 0x100, 0)]
    issues = check_consistency(chunks)
    found = {(issue.kind, issue.addr) for issue in issues}
    assert ("invalid_size", BASE) in found
    assert ("misaligned_size", BASE + 0x10) in found
    assert ("misaligned_chunk", BASE + 0x48) in found
    assert ("invalid_size", BASE + 0x100) in found
    assert all(issue.severity == SEVERITY_ERROR for issue in issues)


def test_32bit_and_custom_alignment():
    chunks = [mk(0x5655A008, 0x18, ptrsize=4), mk(0x5655A020, 0x10, ptrsize=4)]
    assert check_consistency(chunks) == []  # 8-byte MALLOC_ALIGNMENT
    i386 = check_consistency(chunks, malloc_alignment=16)
    assert ("misaligned_size", 0x5655A008) in {(i.kind, i.addr) for i in i386}
    assert ("misaligned_chunk", 0x5655A020) in {(i.kind, i.addr) for i in i386}
    relaxed = check_consistency([mk(BASE, 0x28)], malloc_alignment=8)
    assert relaxed == []


def test_top_chunk_rules():
    chunks = heap((0x20, {}), (0x1008, {}))
    top = chunks[1].addr
    assert kinds(check_consistency(chunks)) == ["misaligned_size"]
    assert check_consistency(chunks, top=top) == []  # glibc does not align the top size (i386)
    cleared = heap((0x20, {}), (0x1000, {"prev_inuse": False, "prev_size": 0x20}))
    issues = check_consistency(cleared, {"unsorted": []}, top=cleared[1].addr)
    assert ("prev_inuse_mismatch", cleared[1].addr) in {(i.kind, i.addr) for i in issues}
    with pytest.raises(ParseError):
        check_consistency(chunks, top=-1)


def test_fenceposts_are_not_reported():
    main = heap((0x20, {}), (0x10, {}), (0x10, {}))
    assert check_consistency(main) == []
    assert fenceposts(main, HeapParams()) == {main[1].addr, main[2].addr}
    thread = heap((0x40, {}), (0x10, {"prev_inuse": False, "prev_size": 0x40}), (0x0, {}))
    assert check_consistency(thread, {"unsorted": [thread[0].addr]}) == []
    lone = heap((0x20, {}), (0x10, {}), (0x40, {}))
    assert kinds(check_consistency(lone)) == ["invalid_size"]
    i386 = [mk(0x5655A008, 0x10, ptrsize=4), mk(0x5655A018, 0x8, ptrsize=4), mk(0x5655A020, 0x0, ptrsize=4)]
    assert check_consistency(i386, malloc_alignment=16) == []


def test_prev_inuse_clear_after_fast_chunk():
    chunks = heap((0x20, {}), (0x20, {"prev_inuse": False, "prev_size": 0x20}), (0x100, {}))
    issues = check_consistency(chunks, {"tcache[0]": [chunks[0].addr]})
    assert kinds(issues) == ["prev_inuse_mismatch"]
    assert issues[0].addr == chunks[1].addr and "tcache[0]" in issues[0].detail
    issues = check_consistency(chunks, {"fastbin[0]": [chunks[0].addr]})
    assert kinds(issues) == ["prev_inuse_mismatch"]


def test_prev_inuse_set_after_regular_free_chunk():
    chunks = heap((0x90, {}), (0x20, {}), (0x100, {}))
    issues = check_consistency(chunks, {"unsorted": [chunks[0].addr]})
    assert kinds(issues) == ["prev_inuse_mismatch"] and issues[0].severity == SEVERITY_ERROR
    assert "unsorted" in issues[0].detail


def test_prev_inuse_clear_without_bin_membership():
    chunks = heap((0x90, {}), (0x20, {"prev_inuse": False, "prev_size": 0x90}), (0x100, {}))
    issues = check_consistency(chunks, {"unsorted": []})
    assert kinds(issues) == ["prev_inuse_mismatch"] and issues[0].severity == SEVERITY_WARNING
    assert check_consistency(chunks, {"tcache[7]": []}) == []  # no regular bins supplied: nothing to compare
    assert check_consistency(chunks) == []


def test_complete_bins_report_free_chunks_missing_from_every_bin():
    chunks = heap((0x90, {}), (0x20, {"prev_inuse": False, "prev_size": 0x90}), (0x100, {}))
    assert check_consistency(chunks, {"tcache[0]": []}) == []
    issues = check_consistency(chunks, {"tcache[0]": []}, complete=True)
    assert kinds(issues) == ["prev_inuse_mismatch"] and issues[0].severity == SEVERITY_WARNING
    assert kinds(check_consistency(chunks, complete=True)) == ["prev_inuse_mismatch"]
    with pytest.raises(ParseError):
        check_consistency(chunks, complete="yes")  # type: ignore[arg-type]


def test_adjacent_free_chunks():
    chunks = heap((0x90, {}), (0xA0, {"prev_inuse": False, "prev_size": 0x90}),
                  (0x20, {"prev_inuse": False, "prev_size": 0xA0}), (0x100, {}))
    issues = check_consistency(chunks, {"unsorted": [chunks[0].addr], "smallbin[10]": [chunks[1].addr]})
    assert [(issue.kind, issue.addr) for issue in issues] == [("adjacent_free_chunks", chunks[1].addr)]
    assert "glibc would have merged them" in issues[0].detail
    bordering = heap((0x90, {}), (0x1000, {"prev_inuse": False, "prev_size": 0x90}))
    issues = check_consistency(bordering, {"unsorted": [bordering[0].addr]}, top=bordering[1].addr)
    assert {"adjacent_free_chunks", "prev_inuse_mismatch"} == set(kinds(issues))
    assert any("the top chunk" in issue.detail for issue in issues if issue.kind == "adjacent_free_chunks")


def test_prev_size_mismatch():
    chunks = heap((0x90, {}), (0x20, {"prev_inuse": False, "prev_size": 0x80}), (0x100, {}))
    issues = check_consistency(chunks, {"unsorted": [chunks[0].addr]})
    assert kinds(issues) == ["prev_size_mismatch"]
    assert issues[0].addr == chunks[1].addr and "0x80" in issues[0].detail and "0x90" in issues[0].detail


def test_mmapped_chunks_are_not_paired():
    chunks = [mk(BASE, 0x1000, flags=("IS_MMAPPED",), prev_inuse=False),
              mk(BASE + 0x1000, 0x20, prev_inuse=False, prev_size=0x30)]
    assert check_consistency(chunks, {"unsorted": []}) == []


def test_double_free_across_and_within_lists():
    chunks = heap((0x20, {}), (0x20, {}), (0x1000, {}))
    issues = check_consistency(chunks, {"tcache[0]": [chunks[0].addr], "fastbin[0]": [chunks[0].addr]})
    assert kinds(issues) == ["double_free"] and "tcache[0], fastbin[0]" in issues[0].detail
    twice = check_consistency(chunks, {"fastbin[0]": [chunks[1].addr, chunks[1].addr]})
    assert kinds(twice) == ["double_free"] and "(x2)" in twice[0].detail


def test_walk_status_issues():
    cycle = walk("fastbin[0]", "fastbin", 0, [BASE, BASE + 0x20], status=STATUS_CYCLE, bad_from=BASE + 0x20,
                 bad_value=BASE)
    head_bad = walk("fastbin[1]", "fastbin", 1, [], status=STATUS_UNMAPPED, bad_value=0x4141, slot_addr=0x7000)
    head_bad_no_slot = walk("fastbin[2]", "fastbin", 2, [], status=STATUS_UNMAPPED, bad_value=0x4242)
    mid_bad = walk("tcache[3]", "tcache", 3, [BASE + 0x110], status=STATUS_UNMAPPED, bad_from=BASE + 0x110,
                   bad_value=0xDEAD, entry_offset=16)
    null = walk("smallbin[4]", "smallbin", 4, [BASE + 0x200], status=STATUS_NULL, bad_from=BASE + 0x200,
                bad_value=0)
    limited = walk("unsorted", "unsorted", 1, [BASE + 0x300], status=STATUS_LIMIT, bad_from=BASE + 0x300,
                   bad_value=BASE + 0x400)
    issues = check_consistency([], [cycle, head_bad, head_bad_no_slot, mid_bad, null, limited])
    found = {(issue.kind, issue.addr, issue.severity) for issue in issues}
    assert ("double_free", BASE, SEVERITY_ERROR) in found
    assert ("corrupted_fd", 0x7000, SEVERITY_ERROR) in found
    assert ("corrupted_fd", 0x4242, SEVERITY_ERROR) in found
    assert ("corrupted_fd", BASE + 0x100, SEVERITY_ERROR) in found  # tcache node -> its chunk
    assert ("corrupted_fd", BASE + 0x200, SEVERITY_ERROR) in found
    assert ("chain_limit", BASE + 0x300, SEVERITY_WARNING) in found
    mid = next(issue for issue in issues if issue.addr == BASE + 0x100)
    assert "next of" in mid.detail


def test_bk_and_count_issues():
    bad_bk = walk("unsorted", "unsorted", 1, [BASE], bk_errors=[(BASE, 0x7060, 0x4141)])
    count = walk("tcache[0]", "tcache", 0, [BASE + 0x10], expected_count=2, slot_addr=0x9000, entry_offset=16)
    count_no_slot = walk("tcache[1]", "tcache", 1, [], expected_count=1)
    count_ok = walk("tcache[2]", "tcache", 2, [BASE + 0x30], expected_count=1, entry_offset=16)
    cycle_count = walk("tcache[4]", "tcache", 4, [BASE + 0x50], expected_count=7, status=STATUS_CYCLE,
                       bad_from=BASE + 0x50, bad_value=BASE + 0x50, entry_offset=16)
    issues = check_consistency([], [bad_bk, count, count_no_slot, count_ok, cycle_count])
    found = {(issue.kind, issue.addr) for issue in issues}
    assert ("corrupted_bk", BASE) in found
    assert ("tcache_count_mismatch", 0x9000) in found
    assert ("tcache_count_mismatch", 0) in found
    assert not any(issue.kind == "tcache_count_mismatch" and "tcache[2]" in issue.detail for issue in issues)
    assert not any(issue.kind == "tcache_count_mismatch" and "tcache[4]" in issue.detail for issue in issues)


@pytest.mark.parametrize(
    "label, size, expected",
    [
        ("fastbin[1]", 0x20, "belongs in fastbin[0]"),
        ("fastbin[0]", 0x20, None),
        ("tcache[2]", 0x20, "belongs in tcache[0]"),
        ("tcache[0]", 0x20, None),
        ("smallbin[5]", 0x20, "belongs in smallbin[2]"),
        ("smallbin[63]", 0x3F0, None),
        ("smallbin[63]", 0x400, "too large for a small bin"),
        ("largebin[64]", 0x3F0, "too small for a large bin"),
        ("largebin[65]", 0x400, "belongs in largebin[64]"),
        ("largebin[64]", 0x430, None),
        ("unsorted", 0x10, "below MINSIZE"),
        ("unsorted", 0x2000, None),
        ("bin[3]", 0x10, "below MINSIZE"),
        ("whatever", 0x10, "below MINSIZE"),
        ("whatever", 0x20, None),
    ],
)
def test_bin_size_mismatch(label, size, expected):
    chunk = mk(BASE, size)
    issues = [issue for issue in check_consistency([chunk], {label: [BASE]}) if issue.kind == "bin_size_mismatch"]
    if expected is None:
        assert issues == []
    else:
        assert len(issues) == 1 and expected in issues[0].detail and issues[0].addr == BASE


def test_bin_sizes_from_walks_when_chunk_unknown():
    entry = walk("fastbin[2]", "fastbin", 2, [0x7000], sizes=[0x20])
    issues = check_consistency([], [entry])
    assert kinds(issues) == ["bin_size_mismatch"]
    unknown = walk("fastbin[2]", "fastbin", 2, [0x7000], sizes=[None])
    assert check_consistency([], [unknown]) == []
    no_index = walk("fastbin", "fastbin", None, [0x7000], sizes=[0x40])
    assert check_consistency([], [no_index]) == []


def test_largebin_order():
    sizes = [0x500, 0x420, 0x480]
    entry = walk("largebin[64]", "largebin", 64, [0x7000, 0x8000, 0x9000], sizes=sizes)
    issues = check_consistency([], [entry])
    order = [issue for issue in issues if issue.kind == "largebin_order"]
    assert len(order) == 1 and order[0].addr == 0x9000
    assert kinds(check_consistency([], [walk("largebin[68]", "largebin", 68, [0x7000, 0x8000],
                                                  sizes=[0x500, 0x500])])) == []


def test_orphan_and_misaligned_entries():
    chunks = heap((0x40, {}), (0x40, {}), (0x1000, {}))
    issues = check_consistency(chunks, {"fastbin[1]": [BASE + 0x10], "fastbin[2]": [BASE + 0x48]})
    found = {(issue.kind, issue.addr) for issue in issues}
    assert ("orphan_bin_entry", BASE + 0x10) in found
    assert ("orphan_bin_entry", BASE + 0x48) in found and ("misaligned_chunk", BASE + 0x48) in found
    outside = check_consistency(chunks, {"fastbin[3]": [0x7FFFF7E19000]})
    assert "orphan_bin_entry" not in kinds(outside)


def test_tcache_walk_input_and_ptrsize_inference():
    state = TcacheState(addr=0x5655A010, counts=[1], entries=[0x5655A1C0], counts_size=2, ptrsize=4)
    bins = (walk("tcache[0]", "tcache", 0, [0x5655A1C0], sizes=[0x18], entry_offset=8, ptrsize=4,
                 expected_count=1),)
    tcache_walk = TcacheWalk(state=state, bins=bins, safe_linking=True)
    issues = check_consistency([], tcache_walk)
    assert kinds(issues) == ["bin_size_mismatch"]  # 0x18 belongs in tcache[1] with 8-byte alignment
    single = check_consistency([], bins[0])
    assert kinds(single) == kinds(issues)
    assert check_consistency([], [tcache_walk]) == issues


def test_input_validation():
    for bad_chunks in (5, ["chunk"], [mk(BASE, 0x20), 3]):
        with pytest.raises(ParseError):
            check_consistency(bad_chunks)
    for bad_bins in (5, ["walk"], {3: [BASE]}, {"fastbin[0]": "0x10"}, {"fastbin[0]": 5}, {"fastbin[0]": [-1]},
                     {"fastbin[0]": ["x"]}):
        with pytest.raises(ParseError):
            check_consistency([], bad_bins)
    assert kinds(check_consistency(mk(BASE, 0x10))) == ["invalid_size"]
    with pytest.raises(ParseError):
        check_consistency([], {}, ptrsize=6)


def test_issue_helpers_and_ordering():
    issue = Issue("double_free", 0x10, "x")
    assert issue.to_dict() == {"kind": "double_free", "addr": 0x10, "detail": "x", "severity": "error"}
    issues = [Issue("b", 2, "d"), Issue("a", 1, "c"), Issue("a", 1, "c"), Issue("a", 1, "b")]
    assert sort_issues(issues) == [Issue("a", 1, "b"), Issue("a", 1, "c"), Issue("b", 2, "d")]
    assert set(CHECK_KINDS) >= {"double_free", "corrupted_fd", "corrupted_bk", "prev_inuse_mismatch"}


def test_output_is_independent_of_input_order():
    chunks = heap((0x20, {}), (0x90, {}), (0x20, {"prev_inuse": False, "prev_size": 0x80}), (0x28, {}),
                  (0x1000, {}))
    bins = {"tcache[0]": [chunks[0].addr], "fastbin[0]": [chunks[0].addr], "unsorted": [chunks[1].addr]}
    expected = check_consistency(chunks, bins)
    assert {"double_free", "prev_size_mismatch", "misaligned_size"} <= set(kinds(expected))
    rng = random.Random(42)
    for _ in range(20):
        shuffled = chunks[:]
        rng.shuffle(shuffled)
        assert check_consistency(shuffled, dict(reversed(list(bins.items())))) == expected
