from __future__ import annotations

import json

import pytest

from heap_lens.core.analysis import AnalysisOptions, analyze_heap
from heap_lens.core.bins import BinWalk
from heap_lens.core.chunk import encode_chunk_header, parse_chunk
from heap_lens.core.errors import ParseError
from heap_lens.core.report import (
    REPORT_FORMAT,
    annotations_for,
    format_chain,
    format_chunk,
    format_report,
    report_to_dict,
    summary_line,
)
from heap_lens.core.safe_linking import protect_ptr

from synthetic_heap import standard_heap


def clean_report():
    scenario = standard_heap()
    return scenario, analyze_heap(scenario.memory(), scenario.base, arena_addr=scenario.arena.addr)


def corrupt_report():
    scenario = standard_heap()
    fast = scenario["fast"]
    scenario.heap.put(fast + 16, protect_ptr(fast + 16, fast))
    scenario.heap.put(scenario["unsorted"] + 24, 0x4242424242424242)
    return scenario, analyze_heap(scenario.memory(), scenario.base, arena_addr=scenario.arena.addr)


def _plain(value):
    if isinstance(value, dict):
        assert all(isinstance(key, str) for key in value)
        for item in value.values():
            _plain(item)
    elif isinstance(value, list):
        for item in value:
            _plain(item)
    else:
        assert value is not None and isinstance(value, (str, int, bool)), repr(value)
        if isinstance(value, int) and not isinstance(value, bool):
            assert 0 <= value < (1 << 64)


def test_format_chunk():
    chunk = parse_chunk(encode_chunk_header(0x90, 0x20, ("PREV_INUSE", "NON_MAIN_ARENA")), 0, 8, base=0x1000)
    text = format_chunk(chunk)
    assert text.startswith("# Chunk at 0x1000")
    assert "| size | 0x20 (raw 0x25) |" in text and "PREV_INUSE\\|NON_MAIN_ARENA" in text
    assert "| prev_size | 0x90 |" in text and "| user pointer | 0x1010 |" in text and "0x1020" in text


def test_format_chain():
    walk = BinWalk(kind="fastbin", label="fastbin[0]", index=0, head=0x10, entries=tuple(range(0x10, 0x200, 0x10)),
                   sizes=(), status="cycle", bad_value=0x10)
    text = format_chain(walk, limit=3)
    assert text == "0x10 -> 0x20 -> 0x30 -> ... (+28) -> [cycle: chunk 0x10]"
    empty = BinWalk(kind="tcache", label="tcache[1]", index=1, head=0, entries=(), sizes=(), status="ok")
    assert format_chain(empty) == "(empty)"
    with pytest.raises(ParseError):
        format_chain(empty, limit=0)


def test_clean_report_markdown():
    scenario, report = clean_report()
    text = format_report(report)
    assert text.startswith("# Heap Lens report")
    assert "| Safe-linking | on (inferred from free lists) |" in text
    assert f"| Heap | {scenario.base:#x} (the given heap start) |" in text
    assert f"| Arena | {scenario.arena.addr:#x} (main arena; given) |" in text
    assert "No inconsistencies found." in text
    assert "| tcache[0] | 0x20 | 2 (counts[0] = 2) | ok |" in text
    assert "## Arena at" in text and "| have_fastchunks | 1 |" in text and "(contiguous)" in text
    assert f"| {scenario['top']:#x} |" in text and "| top |" in text
    assert "## Notes" in text and "tcache_perthread_struct taken from the first chunk" in text
    assert format_report(report) == text  # deterministic


def test_corrupt_report_markdown_and_truncation():
    _, report = corrupt_report()
    text = format_report(report, max_chunks=2, max_chain=1)
    assert "## Issues (" in text and "| error | double_free |" in text and "corrupted_bk" in text
    assert "1 bad bk" in text
    assert "more chunk(s) not shown" in text
    assert "[cycle:" in text
    with pytest.raises(ParseError):
        format_report(report, max_chunks=-1)


def test_report_without_arena_or_chunks():
    scenario = standard_heap()
    report = analyze_heap(scenario.memory(), tcache_addr=scenario.tcache_addr)
    text = format_report(report)
    assert "## Arena" not in text and "## Chunks" not in text and "| tcache |" in text
    empty = analyze_heap(scenario.memory(), scenario.base, arena_addr=scenario.arena.addr,
                         options=AnalysisOptions(glibc_version=(2, 23)))
    assert "| Target |" in format_report(empty)
    uninit = analyze_heap(b"\x00" * 0x900, arena_addr=0)
    text = format_report(uninit)
    assert "All walked free lists are empty." in text and "not initialised" in text
    assert "| have_fastchunks |" in text


def test_report_to_dict_is_metadata_safe():
    for _, report in (clean_report(), corrupt_report()):
        data = report_to_dict(report)
        _plain(data)
        assert data["format"] == REPORT_FORMAT and data["ptrsize"] == 8 and data["glibc"] == "2.35"
        assert data["chunk_count"] == len(report.chunks) == len(data["chunks"])
        assert data["chunks_truncated"] is False
        json.dumps(data)
    scenario, report = clean_report()
    data = report_to_dict(report)
    assert data["heap_start"] == scenario.base and data["arena"] == scenario.arena.addr
    assert data["tcache"] == scenario.tcache_addr and data["walk_status"] == "top"
    assert data["chunks"][0] == [scenario.base, 0x290, 1, "in use (tcache_perthread_struct)"]
    labels = [entry["label"] for entry in data["bins"]]
    assert labels[:3] == ["tcache[0]", "fastbin[0]", "unsorted"]
    truncated = report_to_dict(report, max_items=2)
    assert len(truncated["chunks"]) == 2 and truncated["chunks_truncated"] is True and len(truncated["bins"]) == 2
    _, bad = corrupt_report()
    assert report_to_dict(bad, max_items=0)["issues_truncated"] is True
    assert "heap_start" not in report_to_dict(analyze_heap(scenario.memory(), arena_addr=scenario.arena.addr))
    with pytest.raises(ParseError):
        report_to_dict(report, max_items=-1)


def test_annotations_prioritise_issues():
    scenario, report = corrupt_report()
    items = annotations_for(report)
    addresses = [addr for addr, _ in items]
    assert addresses == sorted(addresses)
    by_addr = dict(items)
    fast = by_addr[scenario["fast"]]
    assert fast[0].startswith("chunk size=0x20") and any(line.startswith("ERROR double_free") for line in fast)
    assert any(line.startswith("ERROR corrupted_bk") for line in by_addr[scenario["unsorted"]])
    assert by_addr[scenario.tcache_addr] == ["tcache_perthread_struct (64 bins)"]
    assert by_addr[scenario.arena.addr] == ["malloc_state (main arena)"]
    limited = annotations_for(report, max_items=1)
    assert len(limited) == 1 and any("ERROR" in line for line in limited[0][1])
    assert annotations_for(report, max_items=0) == []
    with pytest.raises(ParseError):
        annotations_for(report, max_items=-1)


def test_summary_line():
    scenario, report = clean_report()
    assert summary_line(report) == f"15 chunk(s) from {scenario.base:#x}, 5 non-empty free list(s), 0 error(s), 0 warning(s)"
    arena_only = analyze_heap(scenario.memory(), arena_addr=scenario.arena.addr)
    assert summary_line(arena_only).startswith("4 non-empty free list(s)")
