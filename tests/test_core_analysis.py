from __future__ import annotations

from dataclasses import replace

import pytest

from heap_lens.core.analysis import (
    SOURCE_INFERRED,
    SOURCE_OPTION,
    SOURCE_VERSION,
    AnalysisOptions,
    analyze_heap,
    main_heap_start,
)
from heap_lens.core.arena import NONCONTIGUOUS_BIT, encode_malloc_state, initial_arena
from heap_lens.core.errors import AnalysisCancelled, ParseError
from heap_lens.core.memory import ByteReader, Memory, PagedMemory
from heap_lens.core.params import NBINS, HeapParams
from heap_lens.core.safe_linking import protect_ptr

from synthetic_heap import HEAP_BASE_64, HEAP_SIZE, MAIN_ARENA_64, HeapBuilder, HeapImage, standard_heap

VARIANTS = [
    HeapParams(),
    HeapParams(glibc_version=(2, 31)),
    HeapParams(glibc_version=(2, 27)),
    HeapParams(glibc_version=(2, 23)),
    HeapParams(ptrsize=4, glibc_version=(2, 35)),
    HeapParams(ptrsize=4, glibc_version=(2, 35), malloc_alignment=16),
    HeapParams(ptrsize=4, endian="big", glibc_version=(2, 31)),
    HeapParams(ptrsize=8, endian="big", glibc_version=(2, 34)),
    HeapParams(ptrsize=4, glibc_version=(2, 23)),
    HeapParams(glibc_version=(2, 42)),
    HeapParams(glibc_version=(2, 43)),
    HeapParams(ptrsize=4, glibc_version=(2, 44), malloc_alignment=16),
]


def options_for(params, **overrides):
    values = dict(ptrsize=params.ptrsize, endian=params.endian, glibc_version=params.glibc_version,
                  malloc_alignment=params.malloc_alignment)
    values.update(overrides)
    return AnalysisOptions(**values)


def run(scenario, *, heap_start="default", arena_addr="default", **overrides):
    return analyze_heap(
        scenario.memory(),
        scenario.base if heap_start == "default" else heap_start,
        arena_addr=scenario.arena.addr if arena_addr == "default" else arena_addr,
        options=options_for(scenario.params, **overrides),
    )


def kinds(report):
    return {issue.kind for issue in report.issues}


def issue_at(report, kind, addr):
    return [issue for issue in report.issues if issue.kind == kind and issue.addr == addr]


@pytest.mark.parametrize("params", VARIANTS, ids=lambda p: p.describe())
def test_consistent_heaps_report_no_issues(params):
    scenario = standard_heap(params)
    report = run(scenario)
    assert report.issues == ()
    assert report.walk.status == "top" and report.chunks[-1].addr == scenario["top"]
    assert len(report.chunks) == len(scenario.builder.sizes) + 1
    labels = {walk.label: walk for walk in report.bins}
    assert labels["unsorted"].entries == (scenario["unsorted"],)
    small_index = params.smallbin_index(16 * params.malloc_alignment)
    assert labels[f"smallbin[{small_index}]"].entries == (scenario["small"],)
    for index, chunks in scenario.large_bins.items():
        assert labels[f"largebin[{index}]"].entries == tuple(chunks)
    if params.has_tcache and not params.has_fastbins:
        assert report.tcache_addr == scenario.tcache_addr
        assert labels["tcache[0]"].chunk_addrs == (scenario["t1"], scenario["t2"], scenario["fast"])
        assert not any(walk.kind == "fastbin" for walk in report.bins)
        assert report.chunk_states[0] == "in use (tcache_perthread_struct)"
    elif params.has_tcache:
        assert report.tcache_addr == scenario.tcache_addr
        assert labels["tcache[0]"].chunk_addrs == (scenario["t1"], scenario["t2"])
        assert labels["fastbin[0]"].entries == (scenario["fast"],)
        assert report.chunk_states[0] == "in use (tcache_perthread_struct)"
    else:
        assert report.tcache is None
        assert labels["fastbin[0]"].entries == (scenario["fast"], scenario["t1"], scenario["t2"])
    assert report.safe_linking is params.safe_linking
    assert report.safe_linking_source == SOURCE_INFERRED
    states = dict(zip((chunk.addr for chunk in report.chunks), report.chunk_states))
    assert states[scenario["top"]] == "top"
    assert states[scenario["used1"]] == "in use"
    assert states[scenario["unsorted"]] == "free: unsorted"
    expected_list = ("fastbin[0]",) if params.has_fastbins or not params.has_tcache else ("tcache[0]",)
    assert report.free_lists()[scenario["fast"]] == expected_list
    assert report.error_count == report.warning_count == 0


def test_i386_mapping_start_is_aligned_like_glibc():
    params = HeapParams(ptrsize=4, glibc_version=(2, 35), malloc_alignment=16)
    scenario = standard_heap(params)
    assert scenario.base == scenario.mapping + 8
    report = run(scenario, heap_start=scenario.mapping)
    assert report.heap_start == scenario.base and report.issues == ()
    assert any("heap start moved" in note for note in report.notes)


def test_tcache_and_fastbin_double_free():
    scenario = standard_heap()
    builder = scenario.builder
    builder.arena = builder.arena.with_fastbin(0, scenario["t1"])
    report = run(scenario)
    assert issue_at(report, "double_free", scenario["t1"])
    assert "tcache[0], fastbin[0]" in issue_at(report, "double_free", scenario["t1"])[0].detail


def test_fastbin_dup_cycle():
    scenario = standard_heap()
    fast = scenario["fast"]
    scenario.heap.put(fast + 16, protect_ptr(fast + 16, fast))
    report = run(scenario)
    assert issue_at(report, "double_free", fast)
    walk = next(walk for walk in report.bins if walk.label == "fastbin[0]")
    assert walk.status == "cycle"


def test_tcache_dup_and_count_mismatch():
    scenario = standard_heap()
    t1, t2 = scenario["t1"] + 16, scenario["t2"] + 16
    scenario.heap.put(t2, protect_ptr(t2, t1))
    scenario.heap.put(scenario.tcache_addr, 3, 2)
    report = run(scenario)
    assert issue_at(report, "double_free", scenario["t1"])
    fixed = standard_heap()
    fixed.heap.put(fixed.tcache_addr, 3, 2)
    report = run(fixed)
    assert [issue.kind for issue in report.issues] == ["tcache_count_mismatch"]
    assert report.issues[0].addr == fixed.tcache_addr + 128


def test_tcache_key_checks():
    scenario = standard_heap()  # glibc 2.35: every entry carries the shared random tcache_key
    t2 = scenario["t2"] + 16
    scenario.heap.put(t2 + 8, 0)  # key cleared, as a double-free bypass would do
    report = run(scenario)
    assert [(issue.kind, issue.addr, issue.severity) for issue in report.issues] == [
        ("tcache_key_mismatch", scenario["t2"], "warning")]
    old = standard_heap(HeapParams(glibc_version=(2, 31)))  # 2.29-2.33: key is the tcache struct address
    assert run(old).issues == ()
    old.heap.put(old["t1"] + 24, 0x4141414141414141)
    report = run(old)
    assert [(issue.kind, issue.addr) for issue in report.issues] == [("tcache_key_mismatch", old["t1"])]
    assert f"{old.tcache_addr:#x}" in report.issues[0].detail
    older = standard_heap(HeapParams(glibc_version=(2, 27)))  # no key field yet
    older.heap.put(older["t1"] + 24, 0x4141414141414141)
    assert run(older).issues == ()


def test_complete_arena_reports_free_chunks_outside_bins():
    scenario = standard_heap()
    arena = scenario.arena
    for index in [1, scenario.params.smallbin_index(0x100)] + list(scenario.large_bins):
        arena = arena.with_bin(index, arena.bin_header(index), arena.bin_header(index))
    scenario.builder.arena = arena
    report = run(scenario)
    assert not any(walk.kind in ("unsorted", "smallbin", "largebin") for walk in report.bins)
    flagged = {issue.addr for issue in report.issues if issue.kind == "prev_inuse_mismatch"}
    assert {scenario["after_unsorted"], scenario["after_small"], scenario["guard1"], scenario["guard2"]} == flagged


def test_unmerged_free_neighbours():
    scenario = standard_heap()
    builder = scenario.builder
    builder.heap.put(scenario["after_unsorted"] + 8, 0x20)  # chunk after_unsorted: PREV_INUSE stays clear
    builder.heap.put(scenario["fast"], 0x20)  # its successor now says it is free too
    builder.heap.put(scenario["fast"] + 8, 0x20)
    builder.arena = builder.arena.with_fastbin(0, 0)
    builder.link_bin(1, [scenario["unsorted"], scenario["after_unsorted"]])
    report = run(scenario)
    assert ("adjacent_free_chunks", scenario["after_unsorted"]) in {(i.kind, i.addr) for i in report.issues}


def test_corrupted_fd_and_bk():
    scenario = standard_heap()
    fast, unsorted = scenario["fast"], scenario["unsorted"]
    scenario.heap.put(fast + 16, protect_ptr(fast + 16, 0x4141414141414140))
    scenario.heap.put(unsorted + 24, 0x4242424242424242)
    report = run(scenario)
    assert issue_at(report, "corrupted_fd", fast)
    assert issue_at(report, "corrupted_bk", unsorted)


def test_prev_size_and_prev_inuse_corruption():
    scenario = standard_heap()
    after = scenario["after_unsorted"]
    scenario.heap.put(after, 0x80)
    report = run(scenario)
    assert [issue.kind for issue in report.issues] == ["prev_size_mismatch"]
    scenario = standard_heap()
    scenario.heap.put(after + 8, 0x21)  # set PREV_INUSE although the unsorted chunk is free
    report = run(scenario)
    assert [(issue.kind, issue.addr) for issue in report.issues] == [("prev_inuse_mismatch", after)]


def test_invalid_and_misaligned_sizes_stop_the_walk_without_resync():
    scenario = standard_heap()
    used1 = scenario["used1"]
    scenario.heap.put(used1 + 8, 0x39)
    report = run(scenario, resync=False)
    assert report.walk.status == "misaligned_size" and report.chunks[-1].addr == used1
    assert issue_at(report, "misaligned_size", used1)
    assert any("heap walk stopped" in note for note in report.notes)
    assert issue_at(report, "orphan_bin_entry", scenario["fast"]) == []  # beyond the walked span
    scenario.heap.put(used1 + 8, 0x1)
    report = run(scenario, resync=False)
    assert report.walk.status == "invalid_size" and issue_at(report, "invalid_size", used1)


def test_walk_resumes_after_a_corrupted_header():
    scenario = standard_heap()
    used1 = scenario["used1"]
    scenario.heap.put(used1 + 8, 0x39)  # overflowed size field: misaligned
    report = run(scenario)
    assert report.walk.status == "top" and report.chunks[-1].addr == scenario["top"]
    assert issue_at(report, "misaligned_size", used1)
    region = issue_at(report, "corrupted_region", used1)
    assert region and f"resumed at {scenario['unsorted']:#x}" in region[0].detail
    assert "free list or the arena points to" in region[0].detail
    assert [gap[:2] for gap in report.walk.gaps] == [(used1, scenario["unsorted"])]
    # every chunk after the corruption is still checked and labelled
    states = dict(zip((chunk.addr for chunk in report.chunks), report.chunk_states))
    assert states[scenario["unsorted"]] == "free: unsorted" and states[scenario["fast"]] == "free: fastbin[0]"
    assert "top_not_reached" not in kinds(report) and "orphan_bin_entry" not in kinds(report)
    scenario.heap.put(used1 + 8, 0x1)  # size 0
    report = run(scenario)
    assert report.walk.status == "top" and issue_at(report, "invalid_size", used1)
    assert issue_at(report, "corrupted_region", used1)


def test_resync_scans_for_the_next_valid_header():
    scenario = standard_heap()
    t2 = scenario["t2"]
    scenario.heap.put(t2 + 8, 0x4141414141414141)  # the chunk after t2 (used1) is in no free list
    report = run(scenario)
    region = issue_at(report, "corrupted_region", t2)
    assert region and f"resumed at {scenario['used1']:#x}" in region[0].detail and "scanning" in region[0].detail
    assert report.walk.status == "top"
    assert scenario["used1"] in {chunk.addr for chunk in report.chunks}


def test_resync_falls_back_to_known_chunks():
    scenario = standard_heap()
    used1 = scenario["used1"]
    # wipe everything between used1 and the unsorted chunk so that scanning finds nothing
    for addr in range(used1, scenario["unsorted"], 8):
        scenario.heap.put(addr, 0)
    report = run(scenario)
    region = issue_at(report, "corrupted_region", used1)
    assert region and f"resumed at {scenario['unsorted']:#x}" in region[0].detail
    assert report.walk.status == "top"


def test_bin_size_mismatch_and_orphan_fake_chunk():
    scenario = standard_heap()
    builder = scenario.builder
    builder.arena = builder.arena.with_fastbin(0, 0).with_fastbin(1, scenario["fast"])
    report = run(scenario)
    assert issue_at(report, "bin_size_mismatch", scenario["fast"])
    scenario = standard_heap()
    fake = scenario["used1"] + 0x10  # a fake chunk inside used1's user data
    scenario.heap.put(fake + 8, 0x21)
    scenario.heap.put(fake + 16, protect_ptr(fake + 16, 0))
    scenario.builder.arena = scenario.builder.arena.with_fastbin(0, fake)
    report = run(scenario)
    assert issue_at(report, "orphan_bin_entry", fake)


def test_heap_region_closed_by_fenceposts():
    scenario = standard_heap()
    end = scenario["top"]
    scenario.heap.chunk(end, 0x100)  # the old top, still in use here
    scenario.heap.chunk(end + 0x100, 0x10)  # fencepost pair written by sysmalloc
    scenario.heap.chunk(end + 0x110, 0x0)
    scenario.builder.arena = replace(scenario.builder.arena, top=0x7FFFF0000A30)  # top lives in another region
    report = run(scenario)
    assert report.walk.status == "fencepost" and report.issues == ()
    assert report.chunk_states[-2:] == ("fencepost", "fencepost")
    assert any("lies in another region" in note for note in report.notes)
    no_arena = run(scenario, arena_addr=None)
    assert any("fenceposts" in note for note in no_arena.notes)
    assert not any("treated as the top chunk" in note for note in no_arena.notes)


def test_house_of_force_top_size():
    scenario = standard_heap()
    scenario.heap.put(scenario["top"] + 8, 0xFFFFFFFFFFFFFFF1)
    report = run(scenario)
    assert issue_at(report, "corrupted_top_size", scenario["top"])
    assert report.walk.status == "top"


def test_top_beyond_snapshot_is_a_warning():
    scenario = standard_heap()
    builder = scenario.builder
    builder.arena = replace(builder.arena, system_mem=0)
    scenario.heap.put(scenario["top"] + 8, 0x40001)
    report = run(scenario)
    warnings = issue_at(report, "corrupted_top_size", scenario["top"])
    assert warnings and warnings[0].severity == "warning"


def test_chunk_overlapping_top():
    scenario = standard_heap()
    scenario.heap.put(scenario["used2"] + 8, 0x10001)
    report = run(scenario, resync=False)
    assert report.walk.status == "overflow" and issue_at(report, "chunk_overflow", scenario["used2"])
    resumed = run(scenario)
    assert resumed.walk.status == "top" and issue_at(resumed, "chunk_overflow", scenario["used2"])
    assert issue_at(resumed, "corrupted_region", scenario["used2"])


def test_top_outside_the_heap():
    scenario = standard_heap()
    scenario.builder.arena = replace(scenario.builder.arena, top=scenario.mapping + HEAP_SIZE + 0x1000)
    report = run(scenario)
    assert report.walk.status == "end" and issue_at(report, "top_outside_heap", report.arena.top)
    assert issue_at(report, "top_outside_heap", report.arena.top)[0].severity == "error"


def test_top_not_reached():
    scenario = standard_heap()
    report = run(scenario, max_chunks=3)
    assert issue_at(report, "top_not_reached", report.arena.top)
    assert issue_at(report, "top_not_reached", report.arena.top)[0].severity == "warning"


def test_top_pointing_into_a_chunk():
    scenario = standard_heap()
    scenario.builder.arena = replace(scenario.builder.arena, top=scenario["used2"] + 0x10)
    report = run(scenario)
    overflow = issue_at(report, "chunk_overflow", scenario["used2"])
    assert overflow and "overlaps the top chunk" in overflow[0].detail


def test_truncated_snapshot():
    scenario = standard_heap()
    cut = scenario["used1"] + 8 - scenario.mapping
    memory = Memory([(scenario.mapping, scenario.heap.to_bytes()[:cut]),
                     (scenario.arena.addr, scenario.builder.arena_bytes())])
    report = analyze_heap(memory, scenario.base, arena_addr=scenario.arena.addr)
    assert report.walk.status == "truncated" and "heap_truncated" in kinds(report)
    assert {issue.severity for issue in report.issues if issue.kind == "heap_truncated"} == {"warning"}


def test_limits_produce_warnings():
    scenario = standard_heap()
    report = run(scenario, max_chunks=3, max_chain=1)
    assert report.walk.status == "limit" and "chunk_limit" in kinds(report)
    assert "chain_limit" in kinds(report)
    assert all(issue.severity == "warning" for issue in report.issues if issue.kind.endswith("_limit"))


def test_unreadable_arena_tcache_and_heap():
    scenario = standard_heap()
    report = run(scenario, arena_addr=0x10000)
    assert "arena_unreadable" in kinds(report) and report.arena is None
    assert any("treated as the top chunk" in note for note in report.notes)
    assert report.chunk_states[-1] == "top"
    report = analyze_heap(scenario.memory(), scenario.base, tcache_addr=0x20000)
    assert "tcache_unreadable" in kinds(report)
    report = analyze_heap(scenario.memory(), 0x30000)
    assert report.walk.status == "unmapped" and "heap_unmapped" in kinds(report)


def test_uninitialised_arena():
    scenario = standard_heap()
    zero_arena = bytes(len(scenario.builder.arena_bytes()))
    memory = Memory([(scenario.mapping, scenario.heap.to_bytes()), (scenario.arena.addr, zero_arena)])
    report = analyze_heap(memory, scenario.base, arena_addr=scenario.arena.addr)
    assert any("not initialised" in note for note in report.notes)
    assert report.walk.status == "end"
    assert not any(walk.kind in ("fastbin", "unsorted", "smallbin", "largebin") for walk in report.bins)


def test_safe_linking_sources():
    scenario = standard_heap()
    assert run(scenario, safe_linking=True).safe_linking_source == SOURCE_OPTION
    forced_off = run(scenario, safe_linking=False)
    assert forced_off.safe_linking is False and "corrupted_fd" in kinds(forced_off)
    empty = standard_heap()
    empty.heap.put(empty.tcache_addr, 0, 2)
    empty.heap.put(empty.tcache_addr + 128, 0)
    empty.builder.arena = empty.builder.arena.with_fastbin(0, 0)
    report = run(empty)
    assert report.safe_linking_source == SOURCE_VERSION and report.safe_linking is True
    old = run(empty, glibc_version=(2, 31))
    assert old.safe_linking is False and old.safe_linking_source == SOURCE_VERSION


def test_arena_only_and_tcache_only_analysis():
    scenario = standard_heap()
    report = analyze_heap(scenario.memory(), arena_addr=scenario.arena.addr)
    assert report.walk is None and report.chunks == () and report.issues == ()
    assert {walk.label for walk in report.bins} >= {"fastbin[0]", "unsorted"}
    report = analyze_heap(scenario.memory(), tcache_addr=scenario.tcache_addr)
    assert [walk.label for walk in report.bins] == ["tcache[0]"] and report.issues == ()
    # no chunk was walked, so there is nothing that could be misread as in use
    assert report.walk is None and not any("no arena given" in note for note in report.notes)


def test_no_arena_note_needs_a_heap_walk():
    scenario = standard_heap()
    with_heap = analyze_heap(scenario.memory(), scenario.base, tcache_addr=scenario.tcache_addr)
    assert with_heap.walk is not None and any("no arena given" in note for note in with_heap.notes)
    with_arena = analyze_heap(scenario.memory(), scenario.base, arena_addr=scenario.arena.addr)
    assert not any("no arena given" in note for note in with_arena.notes)


def test_chunk_states_cover_every_case():
    scenario = standard_heap()
    scenario.heap.put(scenario["used2"] + 8, (4 * 16) | 0x3)  # mark used2 as mmapped (corrupt, but a state)
    report = run(scenario)
    states = dict(zip((chunk.addr for chunk in report.chunks), report.chunk_states))
    assert states[scenario["used2"]] == "mmapped"
    lonely = standard_heap()
    lonely.builder.arena = lonely.builder.arena.with_bin(1, lonely.arena.unsorted_header,
                                                         lonely.arena.unsorted_header)
    report = run(lonely)
    states = dict(zip((chunk.addr for chunk in report.chunks), report.chunk_states))
    assert states[lonely["unsorted"]] == "free (in no walked bin)"
    report = analyze_heap(Memory.from_bytes(lonely.heap.to_bytes()[:0x298], lonely.mapping), lonely.base)
    assert report.walk.status == "truncated" and report.chunk_states == ("unknown (next header unreadable)",)


def test_argument_validation():
    scenario = standard_heap()
    memory = scenario.memory()
    with pytest.raises(ParseError, match="nothing to analyse"):
        analyze_heap(memory)
    with pytest.raises(ParseError):
        analyze_heap(memory, scenario.base, options="64-bit")  # type: ignore[arg-type]
    with pytest.raises(ParseError):
        analyze_heap(memory, -1)
    with pytest.raises(ParseError):
        analyze_heap(memory, 1 << 32, options=AnalysisOptions(ptrsize=4))
    with pytest.raises(ParseError):
        analyze_heap(memory, scenario.base, base=0x1000)
    with pytest.raises(ParseError):
        analyze_heap("heap", 0)
    for kwargs in ({"ptrsize": 2}, {"safe_linking": "on"}, {"max_chunks": 0}, {"max_chain": 0},
                   {"tcache_bins": 0}, {"glibc_version": "4.0"}, {"malloc_alignment": 5}, {"endian": "?"}):
        with pytest.raises(ParseError):
            AnalysisOptions(**kwargs)  # type: ignore[arg-type]
    options = AnalysisOptions(glibc_version="2.31", malloc_alignment=0)  # type: ignore[arg-type]
    assert options.glibc_version == (2, 31) and options.params.malloc_alignment == 16


def test_bytes_input_with_base():
    scenario = standard_heap(HeapParams(glibc_version=(2, 31)))
    report = analyze_heap(scenario.heap.to_bytes(), scenario.base, base=scenario.mapping,
                          options=options_for(scenario.params))
    assert report.walk.status == "end" and report.tcache is not None
    assert [walk.label for walk in report.bins] == ["tcache[0]"]


# --- budgets, caps and cancellation on crafted heaps ---------------------------------------------


def shared_chain_memory(nodes=3000):
    """A crafted dump: every fastbin and every regular bin of the arena points into one long chain."""
    params = HeapParams()
    image = HeapImage(HEAP_BASE_64, nodes * 0x20)
    chain = [HEAP_BASE_64 + index * 0x20 for index in range(nodes)]
    for position, node in enumerate(chain):
        image.put(node + 8, 0x21)
        image.put(node + 16, chain[position + 1] if position + 1 < nodes else 0)  # fd (raw links)
        image.put(node + 24, chain[position - 1] if position else 0)  # bk
    arena = initial_arena(MAIN_ARENA_64, params.ptrsize, glibc_version=params.glibc_version)
    for index in range(len(arena.fastbins)):
        arena = arena.with_fastbin(index, chain[0])
    for index in range(1, NBINS):
        arena = arena.with_bin(index, chain[0], chain[-1])
    return Memory([(HEAP_BASE_64, image.to_bytes()), (arena.addr, encode_malloc_state(arena))]), arena


def test_one_free_list_budget_for_all_lists():
    memory, arena = shared_chain_memory()
    options = AnalysisOptions(max_chain=1000, safe_linking=False, auto_layout=False)
    report = analyze_heap(memory, arena_addr=arena.addr, options=options)
    assert sum(len(walk.entries) for walk in report.bins) <= 1000
    assert len(report.bins) == 1 and report.bins[0].status == "limit"
    limits = [issue for issue in report.issues if issue.kind == "chain_limit"]
    assert limits and all(issue.severity == "warning" for issue in limits)
    assert any(issue.addr == arena.addr and "were not walked" in issue.detail for issue in limits)
    skipped = len(arena.fastbins) + (NBINS - 1) - 1  # every list but the one that used the budget up
    assert any(f"the free-list budget heap_lens.maxChainLength (1000 entries for all lists together) was used up; "
               f"{skipped} non-empty list(s) were not walked" in note for note in report.notes)
    assert len(report.issues) < 20


def test_issues_of_one_kind_are_capped(monkeypatch):
    from heap_lens.core import analysis

    monkeypatch.setattr(analysis, "MAX_ISSUES_PER_KIND", 1)
    memory, arena = shared_chain_memory(200)
    report = analyze_heap(memory, arena_addr=arena.addr,
                          options=AnalysisOptions(max_chain=100, safe_linking=False, auto_layout=False))
    limits = [issue for issue in report.issues if issue.kind == "chain_limit"]
    assert len(limits) == 1 and limits[0].addr < arena.addr  # the lowest address is kept
    assert any(note.startswith("1 more chain_limit issue(s) were dropped") for note in report.notes)
    assert list(report.issues) == sorted(report.issues, key=lambda i: (i.addr, i.kind, i.detail, i.severity))


def test_resynchronisation_can_be_cancelled():
    """A heap of repeated corrupted gaps: the scan for the next valid header polls the progress callback."""
    image = HeapImage(HEAP_BASE_64, 0x40000)
    position = HEAP_BASE_64
    while position + 0x1060 <= image.end:
        for _ in range(3):  # a run of valid headers the scan can trust
            image.put(position + 8, 0x21)
            position += 0x20
        position += 0x1000  # zeros (size 0): the walk has to resynchronise over them
    stages = []

    def progress(stage):
        stages.append(stage)
        return "resynchronising" not in stage

    with pytest.raises(AnalysisCancelled):
        analyze_heap(Memory.from_bytes(image.to_bytes(), HEAP_BASE_64), HEAP_BASE_64, progress=progress)
    assert stages[-1].startswith("walking the chunks: ") and "positions scanned while resynchronising" in stages[-1]


def test_tcache_search_stops_after_eight_candidates(monkeypatch):
    from heap_lens.core import analysis

    params = HeapParams(glibc_version=(2, 43))
    builder = HeapBuilder(params, HEAP_BASE_64, 0x10000, MAIN_ARENA_64)
    first = builder.alloc(0x20)
    tcache = builder.tcache_struct()
    others = []
    for _ in range(19):  # tcaches of other threads: every bin empty, every slot free
        chunk = builder.alloc(params.tcache_chunk_size())
        for index in range(params.tcache_nbins):
            builder.heap.put(chunk + 16 + 2 * index, params.tcache_fill_count, 2)
        others.append(chunk)
    cached = builder.alloc(0x20)
    builder.top()
    builder.link_tcache(0, [cached])
    reads = []
    original = analysis.read_tcache

    def counting(*args, **kwargs):
        reads.append(args[2])
        return original(*args, **kwargs)

    monkeypatch.setattr(analysis, "read_tcache", counting)
    report = analyze_heap(builder.memory(), first, arena_addr=builder.arena.addr, options=options_for(params))
    assert report.tcache_addr == tcache + 16
    note = next(note for note in report.notes if "other tcache_perthread_struct candidates" in note)
    listed = note.split(": ", 1)[1].split(";", 1)[0].split(", ")
    assert listed == [f"{chunk + 16:#x}" for chunk in others[:7]]
    assert len(reads) == 8  # the search stopped at the eighth plausible struct


def test_layout_group_is_kept_when_the_layout_check_has_no_evidence():
    """A busy arena decoded as glibc 2.43 whose first chunk has the size of a glibc 2.30-2.41 tcache."""
    scenario = standard_heap(HeapParams(glibc_version=(2, 43)))
    arena = scenario.arena
    for index in range(1, NBINS):  # no empty bin links to itself: the layout check has no evidence
        arena = arena.with_bin(index, 0, 0)
    scenario.builder.arena = arena
    scenario.heap.put(scenario.base + 8, 0x291)
    report = run(scenario)
    assert report.layout is not None and report.layout.score < 4
    assert report.params.glibc_version >= (2, 43)
    assert any("rules those versions out" in note for note in report.notes)
    assert not any("arena next ring" in issue.detail for issue in report.issues)


def test_main_heap_start_uses_the_segment_that_holds_top():
    """A [heap] mapped right after the program's data: the fallback starts at the heap's own segment."""
    params = HeapParams()
    image = bytearray(0x8000)  # 0x1000-0x9000: .bss up to 0x3000, then the heap
    top = 0x4000
    image[top - 0x1000 + 8:top - 0x1000 + 16] = (0x5001).to_bytes(8, "little")  # the top chunk, up to 0x9000

    def fetch(addr, size):
        return bytes(image[addr - 0x1000:addr - 0x1000 + size])

    memory = PagedMemory([(0x1000, 0x3000), (0x3000, 0x9000)], fetch)
    arena = replace(initial_arena(MAIN_ARENA_64, 8), flags=NONCONTIGUOUS_BIT, top=top)  # no system_mem method
    start, how = main_heap_start(ByteReader(memory), params, arena)
    assert start == params.first_chunk_at(0x3000) and "memory region" in how
    assert memory.region_bounds(top) == (0x1000, 0x9000)  # the joined span would have started at .bss


def _untrusted(scenario, version):
    return analyze_heap(scenario.memory(), scenario.base, arena_addr=scenario.arena.addr,
                        options=AnalysisOptions(glibc_version=version))


def test_tcache_keys_settle_a_version_that_was_not_given_around_2_29():
    """glibc 2.26-2.28 and 2.29 share the tcache chunk size; only 2.29+ writes the key field."""
    keyless = standard_heap(HeapParams(glibc_version=(2, 27)))
    report = _untrusted(keyless, (2, 35))  # the tcache chunk size alone would give 2.29
    assert report.params.glibc_version == (2, 28) and report.issues == ()
    assert report.version_source == "the key field of the tcache entries"
    assert any("glibc 2.28 is used instead of 2.29" in note for note in report.notes)
    keyed = standard_heap(HeapParams(glibc_version=(2, 29)))
    report = _untrusted(keyed, (2, 35))
    assert report.params.glibc_version == (2, 29) and report.issues == ()
    report = _untrusted(keyed, (2, 27))  # every entry carries the struct address: 2.29
    assert report.params.glibc_version == (2, 29) and report.issues == ()
    assert any("glibc 2.29 is used instead of 2.27" in note for note in report.notes)


def test_tcache_keys_never_move_a_given_version_or_a_mixed_one():
    keyless = standard_heap(HeapParams(glibc_version=(2, 27)))
    told = analyze_heap(keyless.memory(), keyless.base, arena_addr=keyless.arena.addr,
                        options=AnalysisOptions(glibc_version=(2, 29), trust_version=True))
    assert told.params.glibc_version == (2, 29)
    assert {issue.kind for issue in told.issues} == {"tcache_key_mismatch"}
    keyed = standard_heap(HeapParams(glibc_version=(2, 29)))
    keyed.heap.put(keyed["t2"] + 3 * 8, 0)  # one key overwritten: corruption, not another version
    report = _untrusted(keyed, (2, 35))
    assert report.params.glibc_version == (2, 29)
    assert ("tcache_key_mismatch", keyed["t2"]) in {(issue.kind, issue.addr) for issue in report.issues}
    newer = standard_heap(HeapParams(glibc_version=(2, 31)))  # uint16_t counts: no keyless version shares them
    assert _untrusted(newer, (2, 35)).params.glibc_version == (2, 35)


def test_resync_scans_share_one_budget(monkeypatch):
    # Every window fails to resynchronise until its last bytes (three valid chunks, then a bad header),
    # so each resync is a full window scan that yields three chunks: the scans need their own budget.
    import heap_lens.core.analysis as analysis
    import struct

    window, windows = 0x1000, 40
    monkeypatch.setattr(analysis, "SCAN_LIMIT", window)
    monkeypatch.setattr(analysis, "SCAN_BUDGET", 4 * window)
    image = bytearray(window * windows)
    for k in range(windows):
        end = (k + 1) * window
        for offset in (0x80, 0x60, 0x40):
            struct.pack_into("<QQ", image, end - offset, 0, 0x21)
        struct.pack_into("<QQ", image, end - 0x20, 0, 3)
    base = 0x555555560000
    report = analysis.analyze_heap(Memory.from_bytes(bytes(image), base), base)
    assert report.walk is not None and 1 <= len(report.walk.gaps) <= 6
    assert any("scan budget" in note for note in report.notes)


def test_chunk_budget_used_up_at_a_corrupted_header_is_reported():
    scenario = standard_heap()
    used1 = scenario["used1"]
    scenario.heap.put(used1 + 8, 0x39)  # misaligned size: the walk would resynchronise
    position = [chunk.addr for chunk in run(standard_heap()).chunks].index(used1)
    report = run(scenario, max_chunks=position + 1)  # the corrupted chunk is the last one the budget allows
    assert report.walk.status == "misaligned_size" and len(report.chunks) == position + 1
    limit = issue_at(report, "chunk_limit", used1)
    assert limit and limit[0].severity == "warning" and "heap_lens.maxChunks" in limit[0].detail
    assert "did not resynchronise" in limit[0].detail
    assert any("did not resynchronise" in note for note in report.notes)
    assert not issue_at(report, "corrupted_region", used1)
    # with budget left the walk resynchronises as before and reports no budget stop
    assert "chunk_limit" not in kinds(run(scenario))
