"""Report rendering: links, size classes, legends, stored reports, arena sets and comment text."""

from __future__ import annotations

import json

import pytest

from heap_lens.core.analysis import AnalysisOptions, analyze_arenas, analyze_heap
from heap_lens.core.bins import BinWalk
from heap_lens.core.chunk import encode_chunk_header, parse_chunk
from heap_lens.core.errors import ParseError
from heap_lens.core.mallocpar import encode_malloc_par
from heap_lens.core.memory import Memory
from heap_lens.core.params import HeapParams
from heap_lens.core.report import (
    CHAIN_LEGEND,
    STATUS_LEGEND,
    annotations_for,
    annotations_for_set,
    arena_set_to_dict,
    comment_text,
    format_arena_set,
    format_chain,
    format_report,
    format_stored_report,
    report_to_dict,
    size_class,
)
from heap_lens.core.safe_linking import protect_ptr

from synthetic_heap import heap_info_chain, standard_heap, thread_heaps


def section_rows(text, title):
    """Table rows of every ``### <title> (...)`` section of a Markdown report (not headers or "more" rows)."""
    rows, inside = 0, False
    for line in text.splitlines():
        if line.startswith("#"):
            inside = line.startswith(f"### {title} (")
        elif inside and line.startswith("| ") and not line.startswith(("| Address |", "| Severity |", "| ... |")):
            rows += 1
    return rows


def clean():
    scenario = standard_heap()
    return scenario, analyze_heap(scenario.memory(), scenario.base, arena_addr=scenario.arena.addr)


def test_chains_use_chunk_addresses_and_legends():
    scenario, report = clean()
    text = format_report(report)
    tcache_row = next(line for line in text.splitlines() if line.startswith("| tcache[0] |"))
    assert f"{scenario['t1']:#x} -> {scenario['t2']:#x}" in tcache_row  # chunk headers, not user pointers
    assert f"{scenario['t1'] + 16:#x}" not in tcache_row
    assert CHAIN_LEGEND in text and STATUS_LEGEND in text
    assert "| List | Size class | Entries | Status | Chain (chunk addresses) |" in text
    data = report_to_dict(report)
    tcache = next(entry for entry in data["bins"] if entry["label"] == "tcache[0]")
    assert tcache["entries"] == [scenario["t1"], scenario["t2"]] and tcache["size_class"] == "0x20"
    assert tcache["count_field"] == 2 and tcache["count_kind"] == "counts" and tcache["expected_count"] == 2


def test_size_classes():
    params = HeapParams()
    def walk(kind, label, index):
        return BinWalk(kind=kind, label=label, index=index, head=0, entries=(), sizes=(), status="ok")
    assert size_class(params, walk("tcache", "tcache[3]", 3)) == "0x50"
    assert size_class(params, walk("fastbin", "fastbin[2]", 2)) == "0x40"
    assert size_class(params, walk("unsorted", "unsorted", 1)) == "any"
    assert size_class(params, walk("smallbin", "smallbin[17]", 17)) == "0x110"
    assert size_class(params, walk("largebin", "largebin[64]", 64)) == "0x400-0x430"
    assert size_class(params, walk("largebin", "largebin[126]", 126)).endswith("+")
    assert size_class(params, walk("bin", "bin", None)) == "" and size_class(params, walk("other", "x", 1)) == ""
    large = HeapParams(glibc_version=(2, 42))
    assert size_class(large, walk("tcache", "tcache[64]", 64)) == "0x420-0x7f0"


def test_links_and_plain_text():
    scenario, report = clean()
    linked = format_report(report, links=True)
    assert f"[{scenario.base:#x}](binaryninja://?expr={scenario.base:#x})" in linked
    assert "binaryninja://" not in format_report(report)
    walk = next(walk for walk in report.bins if walk.label == "tcache[0]")
    assert format_chain(walk, links=True).startswith(f"[{scenario['t1']:#x}](binaryninja://?expr=")


def test_property_rows_describe_sources():
    scenario = standard_heap()
    options = AnalysisOptions(version_source="libc banner at 0x7000", alignment_source="default: twice the pointer size")
    params = scenario.params
    mp_values = {"sbrk_base": scenario.mapping, "tcache_bins": 64, "tcache_count": 7}
    memory = Memory([(scenario.mapping, scenario.heap.to_bytes()), (scenario.arena.addr, scenario.builder.arena_bytes()),
                     (0x7FFFF7E19000, encode_malloc_par(mp_values, params)),
                     (0x7FFFF7E1F000, (0x80).to_bytes(8, "little"))])
    report = analyze_heap(memory, scenario.base, arena_addr=scenario.arena.addr, options=options,
                          mp_addr=0x7FFFF7E19000, global_max_fast_addr=0x7FFFF7E1F000)
    text = format_report(report)
    assert "glibc 2.35 (libc banner at 0x7000), MALLOC_ALIGNMENT 0x10 (default: twice the pointer size)" in text
    assert "| tcache | 0x5555555590" in text and "64 bins, uint16_t counts; tcache_count 7 from mp_.tcache_count" in text
    assert "| global_max_fast | 0x80 |" in text and "## mp_ at 0x7ffff7e19000" in text and "| sbrk_base |" in text
    assert "| binmap |" in text and "(ring of 1 arena(s): ok)" in text and "| attached_threads | 1 |" in text
    data = report_to_dict(report)
    assert data["mp"]["sbrk_base"] == scenario.mapping and data["global_max_fast"] == 0x80
    assert data["tcache_count"] == 7 and data["glibc_source"] == "libc banner at 0x7000"
    # the version the analysis was started with, kept apart from any correction it made
    assert data["requested_glibc"] == "2.35" and data["requested_glibc_source"] == "libc banner at 0x7000"
    assert data["heaps"] == [[scenario.base, 0, "the given heap start"]] and data["arena_kind"] == "main"
    json.dumps(data)


def test_issue_column_and_nextsize_status():
    scenario = standard_heap()
    fast = scenario["fast"]
    scenario.heap.put(fast + 16, protect_ptr(fast + 16, fast))
    large = next(iter(scenario.large_bins.values()))[0]
    scenario.heap.put(large + 5 * 8, 0x4141414141414140)
    report = analyze_heap(scenario.memory(), scenario.base, arena_addr=scenario.arena.addr)
    text = format_report(report)
    row = next(line for line in text.splitlines() if line.startswith(f"| {fast:#x} |"))
    assert row.rstrip().endswith("| double_free |")
    assert "bad nextsize link(s)" in text
    clean_scenario, clean_report = clean()
    assert "size group(s)" in format_report(clean_report)


def test_num_slots_counts_text():
    scenario = standard_heap(HeapParams(glibc_version=(2, 42)))
    report = analyze_heap(scenario.memory(), scenario.base, arena_addr=scenario.arena.addr,
                          options=AnalysisOptions(glibc_version=(2, 42)))
    text = format_report(report)
    assert "| tcache[0] | 0x20 | 2 (num_slots[0] = 5, so 2 expected) |" in text
    assert "76 bins, uint16_t num_slots" in text
    overflow = BinWalk(kind="tcache", label="tcache[1]", index=1, head=0, entries=(), sizes=(), status="ok",
                       count_field=9, count_kind="num_slots")
    from heap_lens.core.report import _count_text
    assert _count_text(overflow) == "0 (num_slots[1] = 9, so ? expected)"


def test_stored_report_round_trip():
    scenario = standard_heap()
    fast = scenario["fast"]
    scenario.heap.put(fast + 16, protect_ptr(fast + 16, fast))
    report = analyze_heap(scenario.memory(), scenario.base, arena_addr=scenario.arena.addr)
    data = json.loads(json.dumps(report_to_dict(report)))
    text = format_stored_report(data)
    assert text.startswith("# Heap Lens report (stored)") and "| glibc | 2.35 |" in text
    assert "| error | double_free |" in text and CHAIN_LEGEND in text
    assert f"| {scenario.base:#x} | 0x290 | PREV_INUSE | in use (tcache_perthread_struct) |" in text
    assert "binaryninja://" in format_stored_report(data, links=True)
    capped = format_stored_report(data, max_chunks=2)
    assert "more chunk(s) not shown" in capped
    long_chain = dict(data, bins=[{"label": "fastbin[0]", "entries": list(range(0x1000, 0x1000 + 20 * 0x20, 0x20)),
                                   "count": 20, "status": "ok", "size_class": "0x20"}])
    assert "... (+4)" in format_stored_report(long_chain)


def test_stored_report_tolerates_malformed_data():
    junk = {"glibc": 5, "notes": "x", "issues": [5, {"addr": "x", "kind": 1}], "bins": [{"entries": "x"}],
            "chunks": [[1, 2], ["a", 1, 1, ""], [0x10, 0x20, 1, None]], "heap_start": -4, "chunk_count": True,
            "error_count": "3"}
    text = format_stored_report(junk)
    assert "No inconsistencies found." not in text and "| ? |" in text and "| 0x10 | 0x20 | PREV_INUSE |" in text
    assert "0 error(s)" in text
    empty = format_stored_report({})
    assert "No inconsistencies found." in empty and "All walked free lists are empty." in empty
    with pytest.raises(ParseError):
        format_stored_report([1, 2])
    with pytest.raises(ParseError):
        format_stored_report({}, max_chunks=-1)


def test_issue_rows_are_capped_errors_first():
    from dataclasses import replace

    from heap_lens.core.checks import Issue

    _, report = clean()
    report = replace(report, issues=(Issue("chain_limit", 0x1000, "first warning", "warning"),
                                     Issue("double_free", 0x2000, "the error"),
                                     Issue("tcache_key_mismatch", 0x3000, "second warning", "warning")))
    for text in (format_report(report, max_issues=1),
                 format_stored_report(json.loads(json.dumps(report_to_dict(report))), max_issues=1)):
        rows = [line for line in text.splitlines() if line.startswith(("| error |", "| warning |"))]
        assert rows == [next(line for line in text.splitlines() if line.startswith("| error | double_free |"))]
        assert "| ... | | | 2 more issue(s) not shown; export the report as JSON to see all |" in text
        assert "Issues (3)" in text
    everything = format_report(report)
    assert everything.count("| warning |") == 2 and "more issue(s) not shown" not in everything
    for render in (format_report, format_stored_report):
        with pytest.raises(ParseError):
            render(report if render is format_report else report_to_dict(report), max_issues=-1)
    threads = thread_heaps()
    with pytest.raises(ParseError):
        format_arena_set(analyze_arenas(threads.memory(), threads.main.arena.addr), max_issues=-1)


def test_stored_text_cannot_add_links_or_html():
    import re

    note = "[x](https://e.example) <b>y</b> `z`"
    stored = {"notes": [note], "issues": [{"severity": "error", "kind": "[k](https://e.example)", "addr": 0x10,
                                           "detail": "<img src=x>"}],
              "bins": [{"label": "<i>l</i>", "size_class": "[s]", "status": "ok", "entries": [0x20], "count": 1}],
              "chunks": [[0x30, 0x20, 1, "free: [t](https://e.example)"]], "chunk_count": 1}
    linked = format_stored_report(stored, links=True)
    assert re.search(r"(?<!\\)\]\(", linked.replace("](binaryninja://?expr=", "")) is None  # only address links
    assert re.search(r"(?<!\\)[<>]", linked) is None and "\\`z\\`" in linked  # no raw HTML, no code span
    assert "[0x10](binaryninja://?expr=0x10)" in linked and "[0x20](binaryninja://?expr=0x20)" in linked
    plain = format_stored_report(stored)
    assert note in plain and "<img src=x>" in plain  # the plain-text variant is unchanged


def test_arena_set_rendering_and_annotations():
    threads = thread_heaps(heaps=2)
    arenas = analyze_arenas(threads.memory(), threads.main.arena.addr)
    text = format_arena_set(arenas, links=True)
    assert text.startswith("# Heap Lens report: all arenas")
    assert "| Arena | Kind | Heaps | Chunks | Free lists | Errors | Warnings |" in text
    assert f"## Arena {threads.arena.addr:#x} (thread)" in text and "### Free lists" in text
    data = arena_set_to_dict(arenas)
    assert data["kind"] == "arenas" and data["ring"] == [threads.main.arena.addr, threads.arena.addr]
    stored = format_stored_report(json.loads(json.dumps(data)))
    assert stored.startswith("# Heap Lens report: all arenas (stored)") and stored.count("## Arena") == 2
    items = dict(annotations_for_set(arenas))
    assert any(line.startswith("heap_info (arena") for lines in items.values() for line in lines)
    assert any(line == "malloc_state (thread arena)" for lines in items.values() for line in lines)
    assert len(annotations_for_set(arenas, max_items=3)) == 3
    with pytest.raises(ParseError):
        annotations_for_set(arenas, max_items=-1)
    assert format_arena_set(arenas, max_chunks=0).count("| ... |") >= 1
    with pytest.raises(ParseError):
        format_arena_set(arenas, max_chunks=-1)


def test_arena_set_limits_are_shared_by_all_arenas():
    scene = heap_info_chain(arenas=3, heaps=4, chunks=True)  # main arena + 3 thread arenas with 4 heaps each
    arenas = analyze_arenas(scene.memory(), scene.main_arena)
    chunks = [len(report.chunks) for report in arenas.reports]
    issues = [len(report.issues) for report in arenas.reports]
    assert len(chunks) == 4 and min(chunks) > 5 and issues[:2] == [0, 0] and min(issues[2:]) >= 4
    everything = format_arena_set(arenas)  # within the default limits every row is shown, as before
    assert section_rows(everything, "Chunks") == sum(chunks) and section_rows(everything, "Issues") == sum(issues)
    assert "more chunk(s) not shown" not in everything and "more issue(s) not shown" not in everything
    for render in (format_arena_set, format_stored_report):
        source = arenas if render is format_arena_set else json.loads(json.dumps(arena_set_to_dict(arenas)))
        text = render(source, max_chunks=chunks[0] + 2, max_issues=issues[2] + 1)
        assert section_rows(text, "Chunks") == chunks[0] + 2 and section_rows(text, "Issues") == issues[2] + 1
        assert text.count("more chunk(s) not shown") == 3 and text.count("more issue(s) not shown") == 1
    data = arena_set_to_dict(arenas, max_items=chunks[0] + 2)
    assert [len(item["chunks"]) for item in data["arenas"]] == [chunks[0], 2, 0, 0]
    assert [item["chunks_truncated"] for item in data["arenas"]] == [False, True, True, True]
    assert [item["chunk_count"] for item in data["arenas"]] == chunks
    small = arena_set_to_dict(arenas, max_items=5)
    for key in ("heaps", "chunks", "bins", "issues"):
        assert sum(len(item.get(key, [])) for item in small["arenas"]) <= 5, key
    assert [len(item["issues"]) for item in small["arenas"]] == [0, 0, min(5, issues[2]), max(0, 5 - issues[2])]
    assert arena_set_to_dict(arenas, max_items=20_000) == arena_set_to_dict(arenas)
    with pytest.raises(ParseError):
        arena_set_to_dict(arenas, max_items=-1)


def test_arena_set_annotations_put_issues_first():
    threads = thread_heaps()
    regions = threads.regions()
    used = threads["used"]
    patched = []
    for start, data in regions:
        if start <= used < start + len(data):
            buf = bytearray(data)
            offset = used - start + 8
            buf[offset:offset + 8] = (int.from_bytes(buf[offset:offset + 8], "little") & ~0x4).to_bytes(8, "little")
            data = bytes(buf)
        patched.append((start, data))
    arenas = analyze_arenas(Memory(patched), threads.main.arena.addr)
    assert arenas.error_count >= 1
    first = annotations_for_set(arenas, max_items=1)
    assert first[0][0] == used and any("non_main_arena_mismatch" in line for line in first[0][1])


def test_comment_text_and_annotations():
    chunk = parse_chunk(encode_chunk_header(0, 0x20, 1), 0, 8, base=0x1000)
    assert comment_text(chunk, "free: tcache[0]") == "chunk size=0x20 flags=PREV_INUSE state=free (tcache[0])"
    assert comment_text(chunk, "in use") == "chunk size=0x20 flags=PREV_INUSE state=in use"
    bare = parse_chunk(encode_chunk_header(0, 0x20, 0), 0, 8, base=0x1000)
    assert comment_text(bare, "") == "chunk size=0x20 flags=none"
    threads = thread_heaps()
    report = analyze_heap(threads.memory(), threads.heap_infos[0])
    items = dict(annotations_for(report))
    assert items[threads.heap_infos[0]] == [f"heap_info (arena {threads.arena.addr:#x}, size 0x21000)"]
    assert items[threads.arena.addr] == ["malloc_state (thread arena)"]


def test_states_are_displayed_like_the_comments():
    from heap_lens.core.report import display_state

    assert display_state("free: tcache[0], fastbin[0]") == "free (tcache[0], fastbin[0])"
    assert display_state("in use") == "in use" and display_state("") == ""
    scenario, report = clean()
    text = format_report(report)
    row = next(line for line in text.splitlines() if line.startswith(f"| {scenario['fast']:#x} |"))
    assert "| free (fastbin[0]) |" in row
    stored = format_stored_report(report_to_dict(report))
    assert f"| {scenario['fast']:#x} | 0x20 | PREV_INUSE | free (fastbin[0]) |" in stored


def test_arena_set_with_a_broken_ring():
    threads = thread_heaps()
    regions = []
    for start, data in threads.regions():
        if start == threads.main.arena.addr:  # main_arena.next -> unreadable memory
            from heap_lens.core.arena import layout_for

            offset = layout_for(threads.params).next
            data = data[:offset] + (0x10).to_bytes(8, "little") + data[offset + 8:]
        regions.append((start, data))
    arenas = analyze_arenas(Memory(regions), threads.main.arena.addr)
    assert arenas.ring_status == "unreadable"
    assert "the next ring is broken: the arena at 0x10 is not readable" in format_arena_set(arenas)
    assert "the next ring closes at main_arena" in format_arena_set(
        analyze_arenas(threads.memory(), threads.main.arena.addr))


def test_stored_report_caps_notes_free_lists_and_text():
    # Crafted metadata: 200k notes and 20k long free-list rows must not render a report of tens of MB.
    crafted = {"format": 2, "chunk_count": 0, "notes": ["n" * 100] * 200_000,
               "bins": [{"label": "x" * 2000, "entries": [1, 2, 3]}] * 20_000}
    for links in (False, True):
        text = format_stored_report(crafted, links=links)
        assert len(text) < 4_000_000  # unbounded before the caps
        assert "199800 more note(s) not shown" in text and "18000 more free list(s) not shown" in text
        assert "x" * 1025 not in text and "x" * 1024 + "..." in text
    sections = {"kind": "arenas", "arenas": [
        {"arena": 0x1000 * i, "notes": ["note"] * 150, "bins": [{"label": "b", "entries": []}] * 1500}
        for i in range(1, 3)]}
    text = format_stored_report(sections)
    assert text.count("- note") == 200 and "100 more note(s) not shown" in text
    assert "1000 more free list(s) not shown" in text


def test_export_marks_capped_heaps_free_lists_and_entries():
    scene = heap_info_chain(arenas=3, heaps=4, chunks=True)
    arenas = analyze_arenas(scene.memory(), scene.main_arena)
    heaps = [len(report.heaps) for report in arenas.reports]
    bins = [len(report.bins) for report in arenas.reports]
    # the thread arenas of this scene hold no free chunks, so the free lists to cut are the main arena's
    assert min(heaps[1:]) == 4 and bins[0] >= 1
    full = arena_set_to_dict(arenas)
    for item, heap_total, bin_total in zip(full["arenas"], heaps, bins):
        assert item["bins_count"] == bin_total and item["bins_truncated"] is False
        if heap_total:
            assert item["heap_count"] == heap_total and item["heaps_truncated"] is False
        assert all(entry["entries_truncated"] is False for entry in item["bins"])
    budget = heaps[0] + 2
    small = arena_set_to_dict(arenas, max_items=budget)
    later = small["arenas"][-1]
    assert later["heaps"] == [] and later["heap_count"] == heaps[-1] and later["heaps_truncated"] is True
    # the stored report says what was cut instead of "All walked free lists are empty."
    text = format_stored_report(json.loads(json.dumps(small)))
    sections = text.split("\n## Arena")
    assert len(sections) == len(bins) + 1
    last = sections[-1]
    assert f"| Heap regions | {heaps[-1]} (at least {heaps[-1]} not stored in this report) |" in last
    left = budget  # the free-list budget is shared by the arenas in arena order
    for item, section, bin_total in zip(small["arenas"], sections[1:], bins):
        shown = min(bin_total, left)
        left -= shown
        assert len(item["bins"]) == shown and item["bins_count"] == bin_total
        assert item["bins_truncated"] is (bin_total > shown)
        if bin_total > shown:
            assert "All walked free lists are empty." not in section
            assert f"at least {bin_total - shown} more free list(s) not stored in this report" in section
            assert f"## Free lists ({bin_total})" in section
        elif bin_total == 0:
            assert "All walked free lists are empty." in section
    if sum(bins) > budget:
        assert any(item["bins_truncated"] for item in small["arenas"])
    assert "not stored in this report" not in format_stored_report(json.loads(json.dumps(full)))


def test_export_marks_a_free_list_cut_short():
    scenario = standard_heap()
    report = analyze_heap(scenario.memory(), scenario.base, arena_addr=scenario.arena.addr)
    walk = next(walk for walk in report.bins if len(walk.chunk_addrs) >= 2)
    data = report_to_dict(report, max_items=1)
    entry = next(item for item in data["bins"] if item["label"] == walk.label) if any(
        item["label"] == walk.label for item in data["bins"]) else None
    whole = report_to_dict(report, max_items=100)
    stored = next(item for item in whole["bins"] if item["label"] == walk.label)
    assert stored["entries_truncated"] is False and stored["entries"] == list(walk.chunk_addrs)
    if entry is not None:
        assert entry["entries_truncated"] is True and len(entry["entries"]) == 1
        assert entry["count"] == len(walk.entries)
        text = format_stored_report(json.loads(json.dumps(data)))
        assert f"(+{len(walk.chunk_addrs) - 1})" in text
