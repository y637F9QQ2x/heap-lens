"""analyze_heap / analyze_arenas: arena selection, heap discovery, version inference and arena-state checks."""

from __future__ import annotations

import json
import os
import time
from dataclasses import replace

import pytest

from heap_lens.core.analysis import (
    MAX_ISSUES_PER_SET,
    SPANS_SHOWN,
    AnalysisOptions,
    analyze_arenas,
    analyze_heap,
    main_heap_start,
)
from heap_lens.core.arena import FASTCHUNKS_BIT, encode_malloc_state, initial_arena, layout_for
from heap_lens.core.errors import AnalysisCancelled, ParseError
from heap_lens.core.mallocpar import encode_malloc_par
from heap_lens.core.memory import ByteReader, Memory, PagedMemory
from heap_lens.core.params import HeapParams
from heap_lens.core.report import (
    DEFAULT_MAX_ISSUES,
    HEAPS_SHOWN,
    MAX_LINES_PER_ADDRESS,
    annotations_for_set,
    arena_set_to_dict,
    format_arena_set,
)

from synthetic_heap import (
    HEAP_BASE_64,
    HEAP_SIZE,
    MAIN_ARENA_64,
    HeapBuilder,
    heap_info_chain,
    standard_heap,
    thread_heaps,
)

MP = 0x7FFFF7E19000
GMF = 0x7FFFF7E1F000


def opts(params, **values):
    return AnalysisOptions(ptrsize=params.ptrsize, endian=params.endian, glibc_version=params.glibc_version,
                           malloc_alignment=params.malloc_alignment, **values)


def kinds(report):
    return {issue.kind for issue in report.issues}


def at(report, kind):
    return [issue for issue in report.issues if issue.kind == kind]


# --- thread arenas -------------------------------------------------------------------


@pytest.mark.parametrize("params", [HeapParams(), HeapParams(glibc_version=(2, 31)), HeapParams(glibc_version=(2, 43)),
                                    HeapParams(ptrsize=4, malloc_alignment=16)])
@pytest.mark.parametrize("heaps", [1, 3])
def test_thread_heap_from_its_heap_info(params, heaps):
    threads = thread_heaps(params, heaps=heaps)
    report = analyze_heap(threads.memory(), threads.heap_infos[0], options=opts(params))
    assert report.arena_addr == threads.arena.addr and report.arena_kind == "thread"
    assert report.arena_source == f"heap_info.ar_ptr at {threads.heap_infos[0]:#x}"
    assert [region.heap_info.addr for region in report.heaps] == threads.heap_infos
    assert report.issues == () and report.walk.status == "top" and report.chunks[-1].addr == threads["top"]
    assert any("named by its heap_info" in note for note in report.notes)
    assert any(f"walked {heaps} heap(s)" in note for note in report.notes)
    states = dict(zip((chunk.addr for chunk in report.chunks), report.chunk_states))
    assert states[threads["unsorted"]] == "free: unsorted" and states[threads["used"]] == "in use"
    if heaps > 1:
        assert states[threads["heap0_old_top"]] == "free: unsorted"
        assert len(report.walk.segments) == heaps


def test_thread_heap_from_a_flagged_chunk_and_from_the_main_arena_symbol():
    threads = thread_heaps()
    params = threads.params
    first = threads.builders[0].first_chunk
    report = analyze_heap(threads.memory(), first, options=opts(params), main_arena=threads.main.arena.addr)
    assert report.arena_addr == threads.arena.addr and report.arena_kind == "thread" and report.issues == ()
    assert any("NON_MAIN_ARENA set" in note for note in report.notes)
    # main_arena known and the chunk in the main heap: the main arena is used
    main = analyze_heap(threads.memory(), threads.main.base, options=opts(params), main_arena=threads.main.arena.addr)
    assert main.arena_kind == "main" and main.arena_source == "main_arena" and main.issues == ()


def test_given_arena_that_disagrees_with_heap_info():
    threads = thread_heaps()
    report = analyze_heap(threads.memory(), threads.heap_infos[0], arena_addr=threads.main.arena.addr,
                          options=opts(threads.params))
    assert any("names the arena" in note and "that was given" in note for note in report.notes)


def test_heap_start_outside_the_arena_heaps():
    threads = thread_heaps(heaps=2)
    report = analyze_heap(threads.memory(), threads.main.base, arena_addr=threads.arena.addr,
                          main_arena=threads.main.arena.addr, options=opts(threads.params))
    assert report.heaps[0].source == "the given heap start" and len(report.heaps) == 3
    assert any("not inside any heap of the arena" in note for note in report.notes)


def test_heap_info_version_is_corrected_from_the_arena_position():
    threads = thread_heaps(HeapParams(glibc_version=(2, 31)))
    wrong = AnalysisOptions(glibc_version=(2, 35))
    report = analyze_heap(threads.memory(), threads.heap_infos[0], options=wrong)
    assert report.params.glibc_version == (2, 34) and report.issues == ()
    assert any("sits 0x20 bytes into its heap" in note for note in report.notes)
    assert report.version_source in ("the position of the arena after its heap_info", "the size of the tcache chunk")


def test_thread_arena_heap_info_problems_are_reported():
    threads = thread_heaps(heaps=2)
    regions = threads.regions()
    newest = threads.heap_infos[-1]
    patched = []
    for start, data in regions:
        if start == newest:
            data = (0x4141414141414140).to_bytes(8, "little") + data[8:]
        patched.append((start, data))
    report = analyze_heap(Memory(patched), arena_addr=threads.arena.addr, main_arena=threads.main.arena.addr,
                          discover=True, options=opts(threads.params))
    assert "heap_info_mismatch" in kinds(report)


def test_analyze_arenas_ring():
    threads = thread_heaps(heaps=2)
    result = analyze_arenas(threads.memory(), threads.main.arena.addr, options=opts(threads.params))
    assert result.ring == (threads.main.arena.addr, threads.arena.addr) and result.ring_status == "ok"
    assert [report.arena_kind for report in result.reports] == ["main", "thread"]
    assert [report.arena_source for report in result.reports] == ["main_arena", "main_arena.next ring, arena 2"]
    assert result.error_count == result.warning_count == 0 and result.params == threads.params
    assert result.reports[0].heaps[0].start == threads.main.base
    with pytest.raises(ParseError):
        analyze_arenas(threads.memory(), threads.main.arena.addr, options="x")  # type: ignore[arg-type]
    lonely = analyze_arenas(Memory.from_bytes(b"\x00" * 16, 0x1000), 0x1000)
    assert lonely.ring == (0x1000,) and lonely.ring_status == "unreadable"


def arenas_sharing_one_heap(copies=2):
    """main_arena -> the thread arena -> copies of it whose top points into its heap -> main_arena."""
    threads = thread_heaps()
    params = threads.params
    copies_at = [0x7FFFE0000000 + index * 0x1000 for index in range(copies)]
    ring = [threads.arena.addr] + copies_at + [threads.main.arena.addr]
    offset_of_next = layout_for(params).next
    regions = []
    for start, data in threads.regions():
        if start <= threads.arena.addr < start + len(data):  # the thread arena's next: the first copy
            offset = threads.arena.addr - start + offset_of_next
            data = data[:offset] + copies_at[0].to_bytes(params.ptrsize, params.endian) + data[offset + params.ptrsize:]
        regions.append((start, data))
    for position, addr in enumerate(copies_at):
        copy = replace(initial_arena(addr, params.ptrsize, glibc_version=params.glibc_version, main=False,
                                     system_mem=threads.arena.system_mem),
                       top=threads.arena.top, next=ring[position + 2])
        regions.append((addr, encode_malloc_state(copy, endian=params.endian)))
    return threads, Memory(regions)


def test_analyze_arenas_shares_the_budgets():
    threads, memory = arenas_sharing_one_heap()
    params = threads.params
    full = analyze_arenas(memory, threads.main.arena.addr, options=opts(params))
    assert len(full.ring) == 4 and len(full.reports) == 4 and full.ring_status == "ok"
    counts = [len(report.chunks) for report in full.reports]
    assert counts[1] > 1 and counts[2] > 0 and counts[3] > 0  # every copy walks the same heap again
    budget = counts[0] + counts[1] - 1
    limited = analyze_arenas(memory, threads.main.arena.addr, options=opts(params, max_chunks=budget))
    assert sum(len(report.chunks) for report in limited.reports) <= budget and len(limited.reports) == 2
    assert any("(heap_lens.maxChunks / heap_lens.maxChainLength, shared by all arenas) was used up after arena 2 of 4"
               in note for note in limited.reports[-1].notes)
    few = analyze_arenas(memory, threads.main.arena.addr, options=opts(params, max_chain=1))
    assert sum(len(walk.entries) for report in few.reports for walk in report.bins) <= 1
    assert len(few.reports) < 4
    assert any("the remaining arenas were not analysed" in note for note in few.reports[-1].notes)


def test_analyze_arenas_bounds_a_crafted_heap_info_chain():
    """255 thread arenas whose tops share one chain of 4096 empty heaps: work and output stay bounded.

    Each such arena reports a heap_truncated and a heap_info_mismatch per heap,
    which no per-arena cap stopped: the whole set used to reach about 2.1
    million issues and hundreds of MiB of report, metadata and comments.
    """
    started = time.process_time()
    scene = heap_info_chain()
    result = analyze_arenas(scene.memory(), scene.main_arena)
    reports = result.reports
    assert len(result.ring) == 256 and result.ring_status == "ok"
    assert 1 < len(reports) < len(result.ring)
    per_arena = 2 * len(scene.heap_infos) + 1  # heap_truncated and heap_info_mismatch per heap, top_outside_heap
    assert all(len(report.issues) <= per_arena for report in reports)
    assert sum(len(report.issues) for report in reports[:-1]) < MAX_ISSUES_PER_SET
    assert sum(len(report.issues) for report in reports) <= MAX_ISSUES_PER_SET + per_arena
    last = reports[-1].notes[-1]
    assert f"the issue budget ({MAX_ISSUES_PER_SET} issues, shared by all arenas) was used up after arena" in last
    assert last.endswith("the remaining arenas were not analysed")
    outside = [issue for report in reports for issue in report.issues if issue.kind == "top_outside_heap"]
    assert len(outside) == len(reports) - 1
    for issue in outside:  # the first spans, then a count
        assert issue.detail.count(", ") == SPANS_SHOWN - 1
        assert issue.detail.endswith(f" and {len(scene.heap_infos) - SPANS_SHOWN} more)")
    markdown = format_arena_set(result, links=True)
    assert len(markdown) < 2 << 20
    rows = markdown.splitlines()
    assert sum(1 for line in rows if line.startswith(("| error |", "| warning |"))) == DEFAULT_MAX_ISSUES
    heap_rows = [line for line in rows if line.startswith("| Heap |")]
    assert len(heap_rows) == len(reports) and all(line.count("; ") <= HEAPS_SHOWN for line in heap_rows)
    assert sum(1 for line in heap_rows if line.endswith(f"; and {len(scene.heap_infos) - HEAPS_SHOWN} more heap "
                                                         f"region(s) |")) == len(reports) - 1
    data = arena_set_to_dict(result)
    assert len(json.dumps(data)) < 8 << 20
    assert sum(len(arena["issues"]) for arena in data["arenas"]) == 20_000 and data["arenas"][-1]["issues_truncated"]
    assert sum(len(arena.get("heaps", [])) for arena in data["arenas"]) <= 20_000
    annotations = annotations_for_set(result)
    assert annotations and all(len(lines) <= MAX_LINES_PER_ADDRESS + 1 for _, lines in annotations)
    if os.environ.get("HEAP_LENS_PERF"):  # opt-in: shared CI runners under coverage are several times slower
        assert time.process_time() - started < 30  # CPU seconds: catches an algorithmic regression


def test_empty_heap_regions_use_up_the_chunk_budget():
    scene = heap_info_chain(arenas=3)  # one chain of 4096 heaps that end before their first chunk
    memory = scene.memory()
    report = analyze_heap(memory, arena_addr=scene.arenas[1], main_arena=scene.main_arena, discover=True,
                          options=AnalysisOptions(max_chunks=10))
    assert report.arena_kind == "thread" and report.chunks == () and len(report.heaps) == 10
    assert [region.heap_info.addr for region in report.heaps] == scene.heap_infos[:10][::-1]  # the newest ten
    assert any(issue.kind == "heap_info_cycle" and "stopped after 10 heaps" in issue.detail for issue in report.issues)
    main = analyze_heap(memory, arena_addr=scene.main_arena, main_arena=scene.main_arena, discover=True)
    budget = len(main.chunks) + 10
    result = analyze_arenas(memory, scene.main_arena, options=AnalysisOptions(max_chunks=budget))
    assert len(result.reports) == 2 and len(result.reports[1].heaps) == 10
    assert ("(heap_lens.maxChunks / heap_lens.maxChainLength, shared by all arenas) was used up after arena 2 of 4"
            in result.reports[-1].notes[-1])
    unbounded = analyze_arenas(memory, scene.main_arena, options=AnalysisOptions(max_chunks=budget + 4096))
    assert [len(report.heaps) for report in unbounded.reports] == [1, 4096, 10]  # every empty region costs one


def test_arena_set_annotations_merge_and_cap_the_lines_at_one_address():
    scene = heap_info_chain(arenas=40, heaps=2)
    result = analyze_arenas(scene.memory(), scene.main_arena)
    assert len(result.reports) == 41
    newest = scene.heap_infos[0]
    mismatches = {issue.detail for report in result.reports for issue in report.issues
                  if issue.kind == "heap_info_mismatch" and issue.addr == newest}
    assert len(mismatches) == 39  # every thread arena but the one the heap_info names
    items = dict(annotations_for_set(result))
    lines = items[newest]
    assert len(lines) == MAX_LINES_PER_ADDRESS + 1 and len(set(lines)) == len(lines)
    assert lines[-1] == f"... {39 - MAX_LINES_PER_ADDRESS} more line(s) not shown here; see the report"
    first_chunk = newest + scene.params.heap_info_size  # 40 identical heap_truncated lines merge into one
    assert len(items[first_chunk]) == 1 and items[first_chunk][0].startswith("WARNING heap_truncated:")


def test_analyze_arenas_corrects_the_layout_once():
    threads = thread_heaps(HeapParams(glibc_version=(2, 43)))
    result = analyze_arenas(threads.memory(), threads.main.arena.addr, options=AnalysisOptions())
    assert result.params.glibc_version == (2, 43) and result.error_count == 0
    assert "layout check of main_arena" in result.reports[0].version_source


# --- the main heap ---------------------------------------------------------------------


def test_main_heap_start_methods():
    scenario = standard_heap()
    params = scenario.params
    mp_values = {"sbrk_base": scenario.mapping, "tcache_bins": 64, "tcache_count": 7}
    memory = Memory([(scenario.mapping, scenario.heap.to_bytes()), (scenario.arena.addr, scenario.builder.arena_bytes()),
                     (MP, encode_malloc_par(mp_values, params))])
    reader = ByteReader(memory)
    from heap_lens.core.mallocpar import read_malloc_par

    mp = read_malloc_par(reader, params, MP)
    assert main_heap_start(reader, params, scenario.arena, mp) == (scenario.base, f"mp_.sbrk_base ({scenario.mapping:#x})")
    start, how = main_heap_start(reader, params, scenario.arena)
    assert start == scenario.base and "minus system_mem" in how
    sparse = replace(scenario.arena, flags=2)  # non-contiguous: fall back to the region holding top
    start, how = main_heap_start(reader, params, sparse)
    assert start == scenario.base and "memory region" in how
    assert main_heap_start(reader, params, replace(scenario.arena, top=0x10)) is None
    report = analyze_heap(memory, arena_addr=scenario.arena.addr, mp_addr=MP, discover=True)
    assert report.heaps[0].start == scenario.base and report.mp.tcache_count == 7 and report.issues == ()
    assert report.tcache_count_source == f"mp_.tcache_count at {MP:#x}"
    lost = analyze_heap(Memory([(scenario.arena.addr, encode_malloc_state(replace(scenario.arena, top=0x10)))]),
                        arena_addr=scenario.arena.addr, discover=True)
    assert lost.walk is None and any("could not be located" in note for note in lost.notes)
    with pytest.raises(ParseError, match="nothing to analyse"):
        analyze_heap(memory, main_arena=scenario.arena.addr)
    found = analyze_heap(memory, main_arena=scenario.arena.addr, discover=True)
    assert found.arena_addr == scenario.arena.addr and found.heaps


def test_mp_and_global_max_fast_problems():
    scenario = standard_heap()
    params = scenario.params
    bogus = encode_malloc_par({"tcache_count": 0x10000}, params)
    memory = Memory([(scenario.mapping, scenario.heap.to_bytes()), (scenario.arena.addr, scenario.builder.arena_bytes()),
                     (MP, bogus), (GMF, (0x80).to_bytes(8, "little"))])
    report = analyze_heap(memory, scenario.base, arena_addr=scenario.arena.addr, mp_addr=MP,
                          global_max_fast_addr=GMF)
    assert report.mp is None and any("does not look like malloc_par" in note for note in report.notes)
    assert report.global_max_fast == 0x80 and report.issues == ()
    missing = analyze_heap(memory, scenario.base, arena_addr=scenario.arena.addr, mp_addr=0x10,
                           global_max_fast_addr=0x20)
    assert any("mp_ at 0x10 could not be read" in note for note in missing.notes)
    assert any("global_max_fast at 0x20 could not be read" in note for note in missing.notes)


def test_mp_mmapped_counts_are_stated_in_the_notes():
    scenario = standard_heap()
    params = scenario.params
    base = {"sbrk_base": scenario.mapping, "tcache_bins": 64, "tcache_count": 7}

    def notes_for(values):
        memory = Memory([(scenario.mapping, scenario.heap.to_bytes()),
                         (scenario.arena.addr, scenario.builder.arena_bytes()),
                         (MP, encode_malloc_par(dict(base, **values), params))])
        report = analyze_heap(memory, scenario.base, arena_addr=scenario.arena.addr, mp_addr=MP)
        assert report.mp is not None and report.issues == ()
        return [note for note in report.notes if "mmapped chunk(s)" in note]

    assert notes_for({}) == []  # mp_ counts none: nothing went unchecked
    stated = notes_for({"n_mmaps": 3, "max_n_mmaps": 3, "mmapped_mem": 0x63000, "max_mmapped_mem": 0x63000})
    assert stated == ["mp_ reports 3 mmapped chunk(s) (0x63000 bytes); Heap Lens does not enumerate or check "
                      "mmapped chunks (use Show Chunk on one to decode it)"]
    only_bytes = notes_for({"mmapped_mem": 0x1000, "max_mmapped_mem": 0x1000})
    assert only_bytes and only_bytes[0].startswith("mp_ reports 0 mmapped chunk(s) (0x1000 bytes)")


# --- tcache layouts ----------------------------------------------------------------------


@pytest.mark.parametrize("actual, expected", [((2, 29), (2, 29)), ((2, 31), (2, 35)), ((2, 42), (2, 42))])
def test_tcache_chunk_size_corrects_an_untrusted_version(actual, expected):
    scenario = standard_heap(HeapParams(glibc_version=actual))
    report = analyze_heap(scenario.memory(), scenario.base, arena_addr=scenario.arena.addr,
                          options=AnalysisOptions(glibc_version=(2, 35)))
    assert report.params.glibc_version == expected and report.issues == ()
    if expected != (2, 35):
        assert any("the size of a tcache_perthread_struct" in note for note in report.notes)
        assert report.version_source == "the size of the tcache chunk"


def test_tcache_size_contradicting_a_trusted_version():
    scenario = standard_heap(HeapParams(glibc_version=(2, 29)))
    report = analyze_heap(scenario.memory(), scenario.base, arena_addr=scenario.arena.addr,
                          options=AnalysisOptions(glibc_version=(2, 35), trust_version=True))
    assert report.params.glibc_version == (2, 35) and report.tcache is None
    assert any("contradicts the configured glibc 2.35" in note for note in report.notes)


def test_tcache_size_ruled_out_by_the_arena_layout():
    scenario = standard_heap(HeapParams(glibc_version=(2, 23)))
    first = scenario.base
    scenario.heap.put(first + 8, 0x291)  # a first chunk that looks like a 2.30+ tcache in a 2.23 heap
    report = analyze_heap(scenario.memory(), first, arena_addr=scenario.arena.addr,
                          options=AnalysisOptions(glibc_version=(2, 23)))
    assert report.tcache is None and any("rules those versions out" in note for note in report.notes)


def test_explicit_tcache_bins_option():
    scenario = standard_heap(HeapParams(glibc_version=(2, 42)))
    report = analyze_heap(scenario.memory(), scenario.base, arena_addr=scenario.arena.addr,
                          options=opts(scenario.params, tcache_bins=64))
    assert report.tcache is None  # 0x300 is not the size of a 64-bin struct


def lazy_tcache_heap(*, extra_struct=False):
    """A glibc 2.43 heap whose tcache struct was allocated at the first free(), after two chunks."""
    params = HeapParams(glibc_version=(2, 43))
    builder = HeapBuilder(params, HEAP_BASE_64, HEAP_SIZE, MAIN_ARENA_64)
    names = {"first": builder.alloc(0x20), "second": builder.alloc(0x20), "tcache": builder.tcache_struct(),
             "t1": builder.alloc(0x20), "t2": builder.alloc(0x20)}
    if extra_struct:  # another thread's tcache in the same arena: every bin empty, 16 slots left
        names["other"] = builder.alloc(params.tcache_chunk_size())
        for index in range(params.tcache_nbins):
            builder.heap.put(names["other"] + 16 + 2 * index, params.tcache_fill_count, 2)
    names["used"] = builder.alloc(0x40)
    names["top"] = builder.top()
    builder.link_tcache(0, [names["t1"], names["t2"]])
    return params, builder, names


def test_tcache_found_away_from_the_first_chunk_on_glibc_2_43():
    params, builder, names = lazy_tcache_heap()
    report = analyze_heap(builder.memory(), builder.first_chunk, arena_addr=builder.arena.addr, options=opts(params))
    assert report.tcache_addr == names["tcache"] + 16 and report.issues == ()
    assert any("it is not the heap's first chunk" in note for note in report.notes)
    states = dict(zip((chunk.addr for chunk in report.chunks), report.chunk_states))
    assert states[names["tcache"]] == "in use (tcache_perthread_struct)"
    assert states[names["t1"]] == "free: tcache[0]" and states[names["first"]] == "in use"
    assert report.safe_linking and report.safe_linking_source == "inferred from free lists"


def test_tcache_search_lists_other_candidates():
    params, builder, names = lazy_tcache_heap(extra_struct=True)
    report = analyze_heap(builder.memory(), builder.first_chunk, arena_addr=builder.arena.addr, options=opts(params))
    assert report.tcache_addr == names["tcache"] + 16
    assert any("other tcache_perthread_struct candidates" in note and f"{names['other'] + 16:#x}" in note
               for note in report.notes)
    # a candidate whose num_slots do not add up is not a tcache
    builder.heap.put(names["tcache"] + 16 + 2, 3, 2)  # tcache[1] empty but only 3 slots left
    report = analyze_heap(builder.memory(), builder.first_chunk, arena_addr=builder.arena.addr, options=opts(params))
    assert report.tcache_addr == names["other"] + 16


def test_tcache_search_rejects_implausible_structs():
    from heap_lens.core.analysis import _tcache_plausible
    from heap_lens.core.bins import TcacheState

    params = HeapParams()
    segments = [(0x1000, 0x2000)]
    reader = ByteReader(Memory.from_bytes(bytes(0x1000), 0x1000))
    good = TcacheState(addr=0x1010, counts=[1, 0], entries=[0x1100, 0], counts_size=2, slots=False, tcache_count=7)
    assert _tcache_plausible(reader, params, good, segments)
    assert not _tcache_plausible(reader, params, replace(good, entries=[0x1108, 0]), segments)  # misaligned
    assert not _tcache_plausible(reader, params, replace(good, entries=[0x9000, 0]), segments)  # outside the heap
    assert not _tcache_plausible(reader, params, replace(good, counts=[0, 0]), segments)  # entry without count
    assert not _tcache_plausible(reader, params, replace(good, counts=[1, 1]), segments)  # count without entry
    assert not _tcache_plausible(reader, params, replace(good, counts=[0, 0], entries=[0, 0]), segments)
    slots = replace(good, slots=True, counts=[7, 7], entries=[0, 0])
    assert _tcache_plausible(reader, params, slots, segments)
    assert not _tcache_plausible(reader, params, replace(slots, counts=[7, 6]), segments)
    assert not _tcache_plausible(reader, params, replace(slots, counts=[7, 7], entries=[0x1100, 0]), segments)


def test_tcache_count_from_num_slots():
    params = HeapParams(glibc_version=(2, 42))
    scenario = standard_heap(params)
    tcache = scenario.tcache_addr
    for index in range(params.tcache_nbins):  # tunable tcache_count=11: every empty bin has 11 slots left
        scenario.heap.put(tcache + 2 * index, 11, 2)
    scenario.heap.put(tcache, 9, 2)  # tcache[0] holds two entries
    report = analyze_heap(scenario.memory(), scenario.base, arena_addr=scenario.arena.addr, options=opts(params))
    assert report.tcache_count == 11 and report.issues == ()
    assert any("read off num_slots[]" in note for note in report.notes)
    forced = analyze_heap(scenario.memory(), scenario.base, arena_addr=scenario.arena.addr,
                          options=opts(params, tcache_count=11))
    assert forced.tcache_count_source == "setting" and forced.issues == ()


# --- arena state, top and memory -----------------------------------------------------------


def test_arena_state_issues():
    scenario = standard_heap()
    arena = scenario.arena
    small_index = scenario.params.smallbin_index(0x100)
    binmap = list(arena.binmap)
    binmap[small_index >> 5] &= ~(1 << (small_index & 31))
    scenario.builder.arena = replace(arena, binmap=binmap, have_fastchunks=0, system_mem=0x30000,
                                     last_remainder=0x10, next=0x10)
    report = analyze_heap(scenario.memory(), scenario.base, arena_addr=arena.addr)
    details = " | ".join(issue.detail for issue in at(report, "arena_inconsistent"))
    for text in (f"binmap bit {small_index} is clear", "have_fastchunks is 0", "is above max_system_mem",
                 "last_remainder 0x10 lies outside", "arena next ring"):
        assert text in details, text
    assert all(issue.severity == "warning" for issue in at(report, "arena_inconsistent"))


def test_fastchunks_bit_before_2_27():
    scenario = standard_heap(HeapParams(glibc_version=(2, 23)))
    scenario.builder.arena = replace(scenario.arena, flags=scenario.arena.flags | FASTCHUNKS_BIT)
    report = analyze_heap(scenario.memory(), scenario.base, arena_addr=scenario.arena.addr,
                          options=opts(scenario.params))
    assert any("FASTCHUNKS_BIT says none" in issue.detail for issue in at(report, "arena_inconsistent"))


def test_global_max_fast_checks():
    scenario = standard_heap()
    big = scenario.builder.heap
    memory = Memory([(big.base, big.to_bytes()), (scenario.arena.addr, scenario.builder.arena_bytes()),
                     (GMF, (0x7FFFF7E19C80).to_bytes(8, "little"))])
    report = analyze_heap(memory, scenario.base, arena_addr=scenario.arena.addr, global_max_fast_addr=GMF)
    overwritten = [issue for issue in at(report, "arena_inconsistent") if "global_max_fast" in issue.detail]
    assert overwritten and overwritten[0].severity == "error" and "unsorted-bin attack" in overwritten[0].detail
    small = Memory([(big.base, big.to_bytes()), (scenario.arena.addr, scenario.builder.arena_bytes()),
                    (GMF, (0x10).to_bytes(8, "little"))])
    report = analyze_heap(small, scenario.base, arena_addr=scenario.arena.addr, global_max_fast_addr=GMF)
    assert any("above global_max_fast 0x10" in issue.detail for issue in at(report, "bin_size_mismatch"))


def test_top_chunk_checks():
    scenario = standard_heap()
    top = scenario["top"]
    scenario.heap.put(top + 8, (HEAP_SIZE - (top - scenario.mapping) - 0x100) | 1)  # ends 0x100 before the page
    report = analyze_heap(scenario.memory(), scenario.base, arena_addr=scenario.arena.addr)
    misaligned = at(report, "top_end_misaligned")
    assert misaligned and misaligned[0].addr == top and "House of Orange" in misaligned[0].detail
    scenario.heap.put(top + 8, 0x11)
    report = analyze_heap(scenario.memory(), scenario.base, arena_addr=scenario.arena.addr)
    assert any("below MINSIZE" in issue.detail for issue in at(report, "corrupted_top_size"))
    paged = analyze_heap(scenario.memory(), scenario.base, arena_addr=scenario.arena.addr,
                         options=AnalysisOptions(page_size=0x10000))
    assert at(paged, "top_end_misaligned")


def test_memory_notes_for_paged_memory():
    scenario = standard_heap()
    regions = [(scenario.mapping, scenario.heap.to_bytes()), (scenario.arena.addr, scenario.builder.arena_bytes())]

    def fetch(addr, size):
        if addr == scenario.mapping:
            return regions[0][1][:0x800]  # the first heap page comes back half read
        for start, data in regions:
            if start <= addr < start + len(data):
                return data[addr - start:addr - start + size]
        return b""

    spans = [(start, start + len(data)) for start, data in regions]
    report = analyze_heap(PagedMemory(spans, fetch), scenario.base, arena_addr=scenario.arena.addr)
    assert any("came back short" in note for note in report.notes)
    budget = analyze_heap(PagedMemory(spans, fetch, max_bytes=0x1000), scenario.base, arena_addr=scenario.arena.addr)
    assert any("read budget of 0x1000 bytes" in note for note in budget.notes)


def test_no_arena_notes_and_fastbin_states():
    scenario = standard_heap()
    report = analyze_heap(scenario.memory(), scenario.base)
    assert any("no arena given" in note for note in report.notes)
    states = dict(zip((chunk.addr for chunk in report.chunks), report.chunk_states))
    assert states[scenario["fast"]] == "in use, or in a fastbin (fastbins were not walked)"
    assert states[scenario["tcache"]] == "in use (tcache_perthread_struct)"
    assert states[scenario["unsorted"]] == "free (in no walked bin)"
    nofast = standard_heap(HeapParams(glibc_version=(2, 43)))
    report = analyze_heap(nofast.memory(), nofast.base, options=opts(nofast.params))
    assert not any("fastbins were not walked" in state for state in report.chunk_states)


def test_setting_notes_are_reported():
    scenario = standard_heap()
    report = analyze_heap(scenario.memory(), scenario.base, arena_addr=scenario.arena.addr,
                          options=AnalysisOptions(setting_notes=("heap_lens.glibcVersion 'x' is not a version",)))
    assert report.notes[0] == "heap_lens.glibcVersion 'x' is not a version"


def test_cancellation_from_the_progress_callback():
    scenario = standard_heap()
    stages = []

    def progress(stage):
        stages.append(stage)
        return stage != "walking the chunks"

    with pytest.raises(AnalysisCancelled):
        analyze_heap(scenario.memory(), scenario.base, arena_addr=scenario.arena.addr, progress=progress)
    assert stages[:4] == ["locating the arena", "locating the heap", "walking the free lists", "walking the chunks"]
    with pytest.raises(AnalysisCancelled):
        analyze_arenas(scenario.memory(), scenario.arena.addr, progress=lambda stage: False)


def test_new_option_validation():
    for values in ({"tcache_count": -1}, {"tcache_count": 70000}, {"tcache_bins": 2000}, {"page_size": 4097},
                   {"heap_max_size": 0x3000}, {"heap_max_size": 3 << 20}, {"auto_layout": 1}, {"resync": None},
                   {"trust_version": "yes"}, {"version_source": 5}, {"alignment_source": None},
                   {"setting_notes": ["x"]}, {"setting_notes": (1,)}):
        with pytest.raises(ParseError):
            AnalysisOptions(**values)  # type: ignore[arg-type]
    options = AnalysisOptions(tcache_bins=76, tcache_count=0, heap_max_size=1 << 20, page_size=0x4000)
    assert options.tcache_bins == 76 and options.tcache_count == 0 and options.heap_max_size == 1 << 20
    scenario = standard_heap()
    with pytest.raises(ParseError):
        analyze_heap(scenario.memory(), scenario.base, discover="yes")  # type: ignore[arg-type]


def test_layout_check_can_be_disabled():
    scenario = standard_heap(HeapParams(glibc_version=(2, 43)))
    report = analyze_heap(scenario.memory(), scenario.base, arena_addr=scenario.arena.addr,
                          options=AnalysisOptions(auto_layout=False, trust_version=True))
    assert report.params.glibc_version == (2, 35) and report.layout is None
    checked = analyze_heap(scenario.memory(), scenario.base, arena_addr=scenario.arena.addr)
    assert checked.params.glibc_version == (2, 43) and checked.layout.changed
    assert checked.issues == ()


def test_walk_resumes_after_an_unreadable_page():
    params = HeapParams()
    builder = HeapBuilder(params, HEAP_BASE_64, HEAP_SIZE, MAIN_ARENA_64)
    first = builder.alloc(0x1000)
    hidden = builder.alloc(0x1000)  # its header sits on the page that cannot be read
    free = builder.alloc(0x1000)
    builder.alloc(0x20, prev_free=True)
    builder.top()
    builder.link_bin(1, [free])
    regions = [(builder.heap.base, builder.heap.to_bytes()), (builder.arena.addr, builder.arena_bytes())]

    def fetch(addr, size):
        if addr == hidden:
            return b""
        for start, data in regions:
            if start <= addr < start + len(data):
                return data[addr - start:addr - start + size]
        return b""

    memory = PagedMemory([(start, start + len(data)) for start, data in regions], fetch)
    report = analyze_heap(memory, first, arena_addr=builder.arena.addr)
    assert report.walk.status == "top" and free in {chunk.addr for chunk in report.chunks}
    truncated = at(report, "heap_truncated")
    assert truncated and truncated[0].severity == "warning" and f"resumed at {free:#x}" in truncated[0].detail
    assert "corrupted_region" not in kinds(report)
    assert any("came back short" in note for note in report.notes)


def test_arena_whose_top_is_still_initial_top():
    scenario = standard_heap()
    scenario.builder.arena = replace(scenario.arena, top=scenario.arena.unsorted_header)
    report = analyze_heap(scenario.memory(), scenario.base, arena_addr=scenario.arena.addr)
    assert "top_outside_heap" not in kinds(report)
    assert any("still initial_top" in note for note in report.notes)


def _hits(memory, value, ptrsize=8, endian="little"):
    pattern = value.to_bytes(ptrsize, endian)
    found = []
    for start, end in memory.regions:
        data = memory.read(start, end - start)
        position = data.find(pattern)
        while position >= 0:
            found.append(start + position)
            position = data.find(pattern, position + 1)
    return found


@pytest.mark.parametrize("version", [(2, 27), (2, 35), (2, 43), (2, 23)])
def test_locate_arena_by_top(version):
    from heap_lens.core.analysis import locate_arena_by_top

    params = HeapParams(glibc_version=version)
    scenario = standard_heap(params)
    memory = scenario.memory()
    hits = _hits(memory, scenario["top"])
    found = locate_arena_by_top(ByteReader(memory), params, scenario["top"], hits)
    assert found is not None and found[0] == scenario.arena.addr and found[2] == 124  # 3 bins hold chunks
    assert found[1].glibc_version == version
    assert locate_arena_by_top(ByteReader(memory), params, scenario["top"], []) is None
    assert locate_arena_by_top(ByteReader(memory), params, scenario["top"] + 16, hits) is None
    assert locate_arena_by_top(ByteReader(memory), params, scenario["top"], [4]) is None  # below address 0


def test_locate_arena_on_32_bit_targets():
    from heap_lens.core.analysis import locate_arena_by_top

    params = HeapParams(ptrsize=4, glibc_version=(2, 35), malloc_alignment=16)
    scenario = standard_heap(params)
    memory = scenario.memory()
    found = locate_arena_by_top(ByteReader(memory, 4), params, scenario["top"], _hits(memory, scenario["top"], 4))
    assert found[0] == scenario.arena.addr and found[1].malloc_alignment == 16


@pytest.mark.parametrize("params", [HeapParams(), HeapParams(ptrsize=4, malloc_alignment=16)])
def test_chunk_budget_used_up_at_a_fencepost_says_which_regions_were_skipped(params):
    threads = thread_heaps(params, heaps=3)
    full = analyze_heap(threads.memory(), threads.heap_infos[0], options=opts(params))
    assert full.issues == () and full.walk.status == "top"
    per_region = [sum(1 for chunk in full.chunks if start <= chunk.addr < end) for start, end in full.walk.segments]
    assert len(per_region) == 3
    for walked, budget in ((1, per_region[0]), (2, per_region[0] + per_region[1])):
        # the budget runs out exactly at a region's fenceposts: no walk stops with "limit"
        report = analyze_heap(threads.memory(), threads.heap_infos[0], options=opts(params, max_chunks=budget))
        assert len(report.chunks) == budget and report.walk.status == "fencepost"
        limit = at(report, "chunk_limit")
        assert len(limit) == 1 and limit[0].severity == "warning"
        assert f"at least {3 - walked} heap region(s) were not walked" in limit[0].detail
        assert any("heap_lens.maxChunks" in note and f"at least {3 - walked} heap region(s)" in note
                   for note in report.notes)
    # a WALK_LIMIT stop keeps its own chunk_limit issue: no second one, but the note still counts the regions
    report = analyze_heap(threads.memory(), threads.heap_infos[0], options=opts(params, max_chunks=per_region[0] - 1))
    assert len(at(report, "chunk_limit")) == 1 and "stopped after" in at(report, "chunk_limit")[0].detail
    assert any("at least 2 heap region(s) were not walked" in note for note in report.notes)
