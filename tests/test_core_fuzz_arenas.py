"""Random corruption of thread heaps, real heaps and paged memory: the analysis must never raise."""

from __future__ import annotations

import random

import pytest

from heap_lens.core.analysis import AnalysisOptions, analyze_arenas, analyze_heap
from heap_lens.core.chunkview import inspect_chunk
from heap_lens.core.errors import ParseError
from heap_lens.core.memory import ByteReader, Memory, PagedMemory
from heap_lens.core.params import HeapParams
from heap_lens.core.report import format_arena_set, format_report, report_to_dict

from synthetic_heap import thread_heaps
from test_real_heaps import PATHS, load, options_of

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


@pytest.mark.parametrize("seed", range(len(PATHS)))
def test_mutated_real_heaps_never_raise(seed):
    path = PATHS[seed]
    fixture, regions = load(path)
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
