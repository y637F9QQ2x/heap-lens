"""Random corruption of thread heaps, whole-process scenes and paged memory: the analysis must never raise."""

from __future__ import annotations

import json
import random
from dataclasses import replace

import pytest

from heap_lens.core.analysis import MAX_ISSUES_PER_SET, AnalysisOptions, analyze_arenas, analyze_heap
from heap_lens.core.chunkview import inspect_chunk
from heap_lens.core.errors import AnalysisCancelled, ParseError
from heap_lens.core.memory import ByteReader, Memory, PagedMemory
from heap_lens.core.params import HeapParams
from heap_lens.core.report import (
    HEAPS_SHOWN,
    MAX_LINES_PER_ADDRESS,
    annotations_for_set,
    arena_set_to_dict,
    format_arena_set,
    format_report,
    format_stored_report,
    report_to_dict,
)

from synthetic_heap import heap_info_chain, thread_heaps
from test_core_report_format import section_rows
from test_scene_heaps import SCENES, load, options_of

PARAMS = [HeapParams(), HeapParams(glibc_version=(2, 43)), HeapParams(ptrsize=4, malloc_alignment=16),
          HeapParams(glibc_version=(2, 27), endian="big")]


def mutate(regions, rng, flips):
    blobs = [(start, bytearray(data)) for start, data in regions]
    for _ in range(flips):
        start, data = rng.choice(blobs)
        if not data:
            continue
        offset = rng.randrange(len(data))
        choice = rng.random()
        if choice < 0.4:
            data[offset] ^= 1 << rng.randrange(8)
        elif choice < 0.7:
            data[offset] = rng.randrange(256)
        else:  # plant a pointer to somewhere in some region
            target_start, target = rng.choice(blobs)
            value = target_start + rng.randrange(max(1, len(target)))
            width = 8 if rng.random() < 0.5 else 4
            data[offset:offset + width] = value.to_bytes(8, "little")[:width][:len(data) - offset]
    return [(start, bytes(data)) for start, data in blobs]


@pytest.mark.parametrize("seed", range(40))
def test_mutated_thread_heaps_never_raise(seed):
    rng = random.Random(seed)
    params = PARAMS[seed % len(PARAMS)]
    threads = thread_heaps(params, heaps=1 + seed % 3)
    regions = mutate(threads.regions(), rng, 1 + seed % 40)
    memory = Memory(regions)
    options = AnalysisOptions(ptrsize=params.ptrsize, endian=params.endian, glibc_version=params.glibc_version,
                              malloc_alignment=params.malloc_alignment, max_chain=512, max_chunks=4096,
                              trust_version=seed % 2 == 0)
    report = analyze_heap(memory, threads.heap_infos[0], options=options)
    format_report(report, links=True)
    report_to_dict(report)
    arenas = analyze_arenas(memory, threads.main.arena.addr, options=options, max_arenas=8)
    format_arena_set(arenas)
    reader = ByteReader(memory, params.ptrsize, params.endian)
    for chunk in report.chunks[:20]:
        try:
            inspect_chunk(reader, report.params, chunk.addr)
        except ParseError:
            pass


@pytest.mark.parametrize("seed", range(len(SCENES)))
def test_mutated_scenes_never_raise(seed):
    fixture, regions = load(SCENES[seed])
    rng = random.Random(1000 + seed)
    for round_ in range(3):
        mutated = mutate(regions, rng, 5 + 20 * round_)
        spans = [(start, start + len(data)) for start, data in mutated]
        holes = {rng.choice(spans)[0] + 0x1000 * rng.randrange(4)}

        def fetch(addr, size, mutated=mutated, holes=holes):
            if addr in holes:
                raise OSError("unreadable")
            for start, data in mutated:
                if start <= addr < start + len(data):
                    return data[addr - start:addr - start + size]
            return b""

        memory = PagedMemory(spans, fetch, max_bytes=rng.choice([1 << 14, 1 << 20, 1 << 28]))
        symbols = fixture["symbols"]
        options = options_of(fixture, trust_version=bool(round_ % 2), max_chain=2048)
        report = analyze_heap(memory, fixture["heap"][0], options=options, main_arena=symbols["main_arena"],
                              mp_addr=symbols["mp_"], global_max_fast_addr=symbols.get("global_max_fast"))
        format_report(report)
        arenas = analyze_arenas(memory, symbols["main_arena"], options=options, mp_addr=symbols["mp_"],
                                max_arenas=4)
        format_arena_set(arenas, links=True)


CHAIN_PARAMS = [HeapParams(), HeapParams(glibc_version=(2, 31)), HeapParams(ptrsize=4, malloc_alignment=16),
                HeapParams(glibc_version=(2, 27), endian="big")]
CHAIN_MUTATIONS = 2000
HEAP_INFO_FIELDS = ("size", "prev", "ar_ptr", "mprotect_size")
ARENA_FIELDS = ("next", "top")


def chain_value(rng, scene, name, current):
    """A new value for one heap_info or arena field: a plausible address or size, a near miss, or noise."""
    params = scene.params
    heaps, arenas, page = scene.heap_infos, scene.arenas, scene.page
    roll = rng.random()
    if roll < 0.15:
        return rng.getrandbits(8 * params.ptrsize)
    if roll < 0.3:
        return (current + rng.choice((-page, -16, -8, -1, 1, 8, 16, page))) & params.ptr_mask
    if name in ("size", "mprotect_size"):
        heap_max = params.default_heap_max_size
        choices = [0, 1, params.heap_info_size, params.heap_info_size + 1, page, page + 16, 2 * page, heap_max,
                   heap_max + 1]
    elif name == "prev":
        choices = heaps + [0, heaps[0] + 8, scene.main_arena, arenas[0]]
    elif name == "ar_ptr":
        choices = arenas + [0, scene.main_arena, heaps[0], arenas[0] + 8]
    elif name == "next":
        choices = arenas + [scene.main_arena, scene.main_arena, 0, heaps[0], arenas[0] + 8]
    else:  # top
        choices = ([heap + params.heap_info_size for heap in heaps] + [heap + 0x100 for heap in heaps]
                   + [0, scene.main_arena, heaps[0] + page - 16, scene.main.base])
    return rng.choice(choices) & params.ptr_mask


def test_mutated_heap_info_chains_stay_within_the_set_wide_bounds():
    """Mutated heap_info size/prev/ar_ptr/mprotect_size and arena next/top of a multi-arena, multi-heap scene.

    Nothing may raise except AnalysisCancelled when the progress callback
    asks for it, and the set-wide bounds hold: issues collected before the
    last arena, chunks and heap regions within maxChunks, report rows within
    the shared Markdown limits, metadata lists within the shared max_items,
    and comment lines per address.
    """
    rng = random.Random(20261213)
    scenes = [heap_info_chain(params, arenas=3, heaps=4, chunks=True) for params in CHAIN_PARAMS]
    cancelled = analysed = 0
    for iteration in range(CHAIN_MUTATIONS):
        base = scenes[iteration % len(scenes)]
        heap_fields = [dict(fields) for fields in base.heap_fields]
        arena_fields = [dict(fields) for fields in base.arena_fields]
        for _ in range(rng.randrange(1, 6)):
            if rng.random() < 0.6:
                fields, name = rng.choice(heap_fields), rng.choice(HEAP_INFO_FIELDS)
            else:
                fields, name = rng.choice(arena_fields), rng.choice(ARENA_FIELDS)
            fields[name] = chain_value(rng, base, name, fields[name])
        scene = replace(base, heap_fields=heap_fields, arena_fields=arena_fields)
        params = scene.params
        options = AnalysisOptions(ptrsize=params.ptrsize, endian=params.endian, glibc_version=params.glibc_version,
                                  malloc_alignment=params.malloc_alignment, max_chunks=rng.choice((1, 7, 40, 100_000)),
                                  max_chain=rng.choice((1, 50, 100_000)), auto_layout=iteration % 8 == 0,
                                  trust_version=rng.random() < 0.5)
        progress = None
        if iteration % 16 == 5:
            calls = [rng.randrange(1, 40)]

            def progress(stage, calls=calls):
                calls[0] -= 1
                return calls[0] > 0

        try:
            result = analyze_arenas(scene.memory(), scene.main_arena, options=options, progress=progress)
        except AnalysisCancelled:
            assert progress is not None
            cancelled += 1
            continue
        analysed += 1
        reports = result.reports
        assert 1 <= len(reports) <= len(result.ring)
        assert sum(len(report.issues) for report in reports[:-1]) < MAX_ISSUES_PER_SET
        assert sum(len(report.chunks) for report in reports) <= options.max_chunks
        assert sum(len(report.heaps) for report in reports) <= options.max_chunks
        max_chunks, max_issues = rng.choice((0, 5, 500)), rng.choice((0, 3, 2000))
        text = format_arena_set(result, links=iteration % 2 == 0, max_chunks=max_chunks, max_issues=max_issues)
        assert section_rows(text, "Chunks") <= max_chunks and section_rows(text, "Issues") <= max_issues
        assert all(line.count("; ") <= HEAPS_SHOWN for line in text.splitlines() if line.startswith("| Heap |"))
        assert len(text) < 1 << 20
        max_items = rng.choice((0, 4, 20_000))
        data = arena_set_to_dict(result, max_items=max_items)
        for key in ("heaps", "chunks", "bins", "issues"):
            assert sum(len(item.get(key, [])) for item in data["arenas"]) <= max_items, key
        stored = format_stored_report(json.loads(json.dumps(data)), max_chunks=max_chunks, max_issues=max_issues)
        assert section_rows(stored, "Chunks") <= max_chunks and section_rows(stored, "Issues") <= max_issues
        limit = rng.choice((1, 10, 10_000))
        items = annotations_for_set(result, max_items=limit)
        assert len(items) <= limit and all(len(lines) <= MAX_LINES_PER_ADDRESS + 1 for _, lines in items)
    assert cancelled > 0 and analysed + cancelled == CHAIN_MUTATIONS
