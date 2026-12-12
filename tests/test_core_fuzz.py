"""Seeded fuzzing of every parser and walker (random.Random(42), >= 2000 iterations each).

Every call must either succeed with a well-formed result or raise ParseError;
nothing else (IndexError, struct.error, RecursionError, MemoryError, ...) may
escape.
"""

from __future__ import annotations

import json
import random

from heap_lens.core.analysis import AnalysisOptions, analyze_heap
from heap_lens.core.arena import encode_malloc_state, parse_malloc_state
from heap_lens.core.bins import (
    STATUS_CYCLE,
    STATUS_LIMIT,
    STATUS_NULL,
    STATUS_OK,
    STATUS_UNMAPPED,
    encode_tcache,
    parse_tcache,
    trace_bin,
    trace_fastbin,
    trace_tcache,
)
from heap_lens.core.checks import CHECK_KINDS, check_consistency
from heap_lens.core.chunk import WALK_STATUSES, encode_chunk_header, parse_chunk, walk_chunks
from heap_lens.core.chunkview import inspect_chunk
from heap_lens.core.errors import ParseError
from heap_lens.core.heaps import arena_heaps, read_heap_info
from heap_lens.core.memory import ByteReader, Memory
from heap_lens.core.params import FLAG_NAMES, HeapParams, parse_glibc_version
from heap_lens.core.report import annotations_for, format_chunk_view, format_report, report_to_dict
from heap_lens.core.safe_linking import demangle_ptr, detect_safe_linking, protect_ptr, reveal_ptr

from synthetic_heap import standard_heap

ITERATIONS = 2000
STATUSES = {STATUS_OK, STATUS_CYCLE, STATUS_UNMAPPED, STATUS_NULL, STATUS_LIMIT}
VERSIONS = [(2, 19), (2, 23), (2, 26), (2, 27), (2, 29), (2, 31), (2, 35)]


def rng():
    return random.Random(42)


def pick_ptrsize(r):
    return r.choice((4, 8, 8, 4, 8, 3)) if r.random() < 0.05 else r.choice((4, 8))


def blob(r, max_len):
    length = r.choice((0, 1, 7, 8, 15, 16, 31, r.randrange(0, max_len + 1), r.randrange(0, max_len + 1)))
    return r.randbytes(length)


def pointer_soup(r, base, size, ptrsize, endian):
    """Memory whose words are mostly pointers back into itself (plus noise) to drive long walks."""
    words = []
    for _ in range(size // ptrsize):
        roll = r.random()
        if roll < 0.55:
            words.append(base + r.randrange(0, size, 8))
        elif roll < 0.7:
            words.append(0)
        elif roll < 0.8:
            target = base + r.randrange(0, size, 16)
            words.append(protect_ptr(target, target, ptrsize=ptrsize) if target < (1 << (8 * ptrsize)) else 0)
        else:
            words.append(r.getrandbits(8 * ptrsize))
    mask = (1 << (8 * ptrsize)) - 1
    return b"".join((word & mask).to_bytes(ptrsize, endian) for word in words)


def test_fuzz_parse_chunk():
    r = rng()
    parsed = 0
    for _ in range(ITERATIONS):
        data = blob(r, 64)
        ptrsize = pick_ptrsize(r)
        offset = r.randrange(-3, len(data) + 4)
        base = r.choice((0, 0x1000, 0x555555559000, (1 << 64) - 0x100))
        endian = r.choice(("little", "big"))
        try:
            chunk = parse_chunk(data, offset, ptrsize, base=base, endian=endian)
        except ParseError:
            continue
        parsed += 1
        assert chunk.size & 7 == 0 and chunk.size == chunk.raw_size & ~7
        assert chunk.flags <= FLAG_NAMES and chunk.addr == base + offset
        assert chunk.user_data_size == max(0, chunk.size - 2 * ptrsize)
        assert chunk.user_data_offset == offset + 2 * ptrsize
        raw = encode_chunk_header(chunk.prev_size, chunk.size, chunk.flags, ptrsize, endian=endian)
        assert raw == data[offset:offset + 2 * ptrsize]
    assert parsed > 300


def test_fuzz_encode_parse_chunk_round_trip():
    r = rng()
    for _ in range(ITERATIONS):
        ptrsize = r.choice((4, 8))
        endian = r.choice(("little", "big"))
        prev_size = r.getrandbits(8 * ptrsize)
        size = r.getrandbits(8 * ptrsize) & ~7
        flags = r.randrange(0, 8)
        raw = encode_chunk_header(prev_size, size, flags, ptrsize, endian=endian)
        chunk = parse_chunk(raw, 0, ptrsize, endian=endian)
        assert (chunk.prev_size, chunk.size, chunk.flag_bits) == (prev_size, size, flags)


def test_fuzz_walk_chunks():
    r = rng()
    for _ in range(ITERATIONS):
        ptrsize = pick_ptrsize(r)
        endian = r.choice(("little", "big"))
        if r.random() < 0.5:
            data = blob(r, 512)
        else:  # plausible headers with random sizes
            parts = []
            for _ in range(r.randrange(0, 12)):
                size = r.choice((0, 8, 0x10, 0x18, 0x20, 0x30, 0x40, 0x88, r.randrange(0, 0x200))) | r.randrange(0, 8)
                parts.append(encode_chunk_header(0, size & ~7, size & 7, ptrsize if ptrsize in (4, 8) else 8,
                                                 endian=endian) + b"\x00" * max(0, (size & ~7) - 2 * 8))
            data = b"".join(parts)
        top = r.choice((None, r.randrange(0, 0x400)))
        end = r.choice((None, r.randrange(0, 0x400)))
        try:
            walk = walk_chunks(data, r.randrange(-1, 64), ptrsize, endian=endian, top=top, end=end,
                               max_chunks=r.choice((1, 5, 1000)), malloc_alignment=r.choice((None, 8, 16, 7)))
        except ParseError:
            continue
        assert walk.status in WALK_STATUSES and isinstance(walk.detail, str)
        for first, second in zip(walk.chunks, walk.chunks[1:]):
            assert second.addr == first.addr + first.size
        if walk.chunks:
            assert all(chunk.size > 0 for chunk in walk.chunks[:-1])


def _without_padding(raw, fields):
    """``raw`` with every byte outside ``(offset, width)`` fields zeroed (struct padding is not modelled)."""
    out = bytearray(len(raw))
    for offset, width in fields:
        out[offset:offset + width] = raw[offset:offset + width]
    return bytes(out)


def _arena_fields(layout):
    p = layout.ptrsize
    fields = [(layout.mutex, 4), (layout.flags, 4), (layout.fastbins, layout.nfastbins * p), (layout.top, p),
              (layout.last_remainder, p), (layout.bins, 254 * p), (layout.binmap, 16), (layout.next, p),
              (layout.next_free, p), (layout.system_mem, p), (layout.max_system_mem, p)]
    if layout.have_fastchunks is not None:
        fields.append((layout.have_fastchunks, 4))
    if layout.attached_threads is not None:
        fields.append((layout.attached_threads, p))
    return fields


def test_fuzz_parse_malloc_state_round_trip():
    r = rng()
    parsed = 0
    for _ in range(ITERATIONS):
        ptrsize = pick_ptrsize(r)
        version = r.choice(VERSIONS)
        alignment = r.choice((None, None, 8, 16, 32, 12))
        endian = r.choice(("little", "big"))
        size = r.choice((0, 0x100, 0x450, 0x454, 0x458, 0x45C, 0x888, 0x890, 0x898, 0x8A0, r.randrange(0, 0x900)))
        data = r.randbytes(size)
        offset = r.choice((0, 0, 4, r.randrange(-2, 16)))
        try:
            arena = parse_malloc_state(data, offset, ptrsize, endian=endian, glibc_version=version,
                                       malloc_alignment=alignment)
        except ParseError:
            continue
        parsed += 1
        layout = arena.layout
        assert len(arena.fastbins) == layout.nfastbins and len(arena.bins) == 254 and len(arena.binmap) == 4
        encoded = encode_malloc_state(arena, endian=endian)
        assert encoded == _without_padding(data[offset:offset + layout.size], _arena_fields(layout))
        again = parse_malloc_state(encoded, 0, ptrsize, base=arena.addr, endian=endian, glibc_version=version,
                                   malloc_alignment=alignment)
        assert again == arena
        for index in (1, 2, 64, 127):
            assert isinstance(arena.bin_is_empty(index), bool)
    assert parsed > 300


def test_fuzz_parse_tcache_round_trip():
    r = rng()
    parsed = 0
    for _ in range(ITERATIONS):
        ptrsize = pick_ptrsize(r)
        version = r.choice(VERSIONS[2:])
        nbins = r.choice((64, 64, 1, 7, r.randrange(0, 80)))
        endian = r.choice(("little", "big"))
        data = r.randbytes(r.choice((0, 0x140, 0x180, 0x240, 0x280, r.randrange(0, 0x300))))
        offset = r.randrange(-1, 32)
        try:
            state = parse_tcache(data, offset, ptrsize, endian=endian, glibc_version=version, tcache_bins=nbins)
        except ParseError:
            continue
        parsed += 1
        assert len(state.counts) == len(state.entries) == nbins
        encoded = encode_tcache(state, endian=endian)
        fields = [(0, state.counts_size * nbins), (state.entries_offset, nbins * state.ptrsize)]
        assert encoded == _without_padding(data[offset:offset + state.size], fields)
        assert parse_tcache(encoded, state.addr, ptrsize, base=state.addr, endian=endian, glibc_version=version,
                            tcache_bins=nbins) == state
    assert parsed > 300


def test_fuzz_singly_linked_walkers():
    r = rng()
    for _ in range(ITERATIONS):
        ptrsize = r.choice((4, 8))
        endian = r.choice(("little", "big"))
        base = r.choice((0x10000, 0x5655A000)) if ptrsize == 4 else r.choice((0x10000, 0x555555559000))
        size = r.choice((64, 256, 1024))
        data = pointer_soup(r, base, size, ptrsize, endian)
        head = base + r.randrange(-16, size + 16, 8) if r.random() < 0.9 else r.getrandbits(8 * ptrsize)
        head = max(0, head) & ((1 << (8 * ptrsize)) - 1)
        mode = r.choice((None, True, False))
        cap = r.choice((1, 3, 100_000))
        for walk in (
            trace_fastbin(data, head, ptrsize, base=base, endian=endian, safe_linking=mode, max_entries=cap),
            trace_tcache(data, base, ptrsize, base=base, endian=endian, safe_linking=mode, max_entries=cap,
                         tcache_bins=1).bins[0] if size >= 64 else None,
        ):
            if walk is None:
                continue
            assert walk.status in STATUSES
            assert len(set(walk.entries)) == len(walk.entries) <= cap
            assert len(walk.sizes) == len(walk.entries)
            if walk.status == STATUS_OK:
                assert walk.bad_from is None


def test_fuzz_doubly_linked_walker():
    r = rng()
    for _ in range(ITERATIONS):
        ptrsize = r.choice((4, 8))
        endian = r.choice(("little", "big"))
        base = 0x10000
        size = r.choice((64, 256, 1024))
        data = pointer_soup(r, base, size, ptrsize, endian)
        head = base + r.randrange(-32, size + 32, 8)
        walk = trace_bin(data, max(0, head), ptrsize, base=base, endian=endian, max_entries=r.choice((1, 4, 10_000)))
        assert walk.status in STATUSES
        assert len(set(walk.entries)) == len(walk.entries)
        assert all(len(error) == 3 for error in walk.bk_errors)


def test_fuzz_safe_linking_helpers():
    r = rng()
    for _ in range(ITERATIONS):
        ptrsize = r.choice((4, 8))
        mask = (1 << (8 * ptrsize)) - 1
        value = r.getrandbits(8 * ptrsize)
        heap_base = r.getrandbits(8 * ptrsize) & ~0xFFF
        pos = r.choice((None, r.getrandbits(8 * ptrsize)))
        heap_end = r.choice((None, heap_base + r.randrange(1, 1 << 27)))
        try:
            result = detect_safe_linking(value, heap_base, heap_end=heap_end, pos=pos, ptrsize=ptrsize)
        except ParseError:
            assert heap_end is not None and heap_end > mask + 1
            continue
        assert isinstance(result, bool)
        stored = protect_ptr(heap_base, value, ptrsize=ptrsize)
        assert reveal_ptr(heap_base, stored, ptrsize=ptrsize) == value
        assert demangle_ptr(stored, heap_base) == value


def test_fuzz_check_consistency():
    r = rng()
    labels = ["fastbin[0]", "fastbin[3]", "tcache[0]", "tcache[9]", "unsorted", "smallbin[4]", "largebin[64]",
              "bin[2]", "odd"]
    for _ in range(ITERATIONS):
        ptrsize = r.choice((4, 8))
        chunks = []
        addr = 0x10000
        for _ in range(r.randrange(0, 12)):
            size = r.choice((0, 0x10, 0x20, 0x28, 0x90, 0x400, 0x1000, r.randrange(0, 0x2000)))
            raw = encode_chunk_header(r.choice((0, size, r.randrange(0, 0x100) & ~7)), size & ~7, r.randrange(0, 8),
                                      ptrsize)
            chunks.append(parse_chunk(raw, 0, ptrsize, base=addr))
            addr += (size & ~7) if r.random() < 0.8 else r.randrange(0, 0x40)
        pool = [chunk.addr for chunk in chunks] + [r.randrange(0x10000, 0x20000) for _ in range(3)]
        bins = {r.choice(labels): [r.choice(pool) for _ in range(r.randrange(0, 4))] for _ in range(r.randrange(0, 5))}
        top = r.choice((None, chunks[-1].addr if chunks else None, 0x10))
        alignment = r.choice((None, 16))
        first = check_consistency(chunks, bins, malloc_alignment=alignment, top=top)
        assert check_consistency(chunks, bins, malloc_alignment=alignment, top=top) == first
        if len({chunk.addr for chunk in chunks}) == len(chunks):
            reordered = check_consistency(list(reversed(chunks)), dict(reversed(list(bins.items()))),
                                          malloc_alignment=alignment, top=top)
            assert reordered == first
        for issue in first:
            assert issue.kind in CHECK_KINDS and issue.severity in ("error", "warning") and issue.detail


MUTATION_TARGETS = (
    HeapParams(glibc_version=(2, 35)),
    HeapParams(ptrsize=4, endian="big", glibc_version=(2, 31)),
    HeapParams(ptrsize=4, glibc_version=(2, 27), malloc_alignment=16),
    HeapParams(glibc_version=(2, 23)),
)


def test_fuzz_analyze_mutated_heaps():
    """Flip bytes and plant pointers in consistent heaps of several targets, then analyse them."""
    r = rng()
    pristines = [standard_heap(params, size=0x2000) for params in MUTATION_TARGETS]
    images = [(scenario.heap.to_bytes(), scenario.builder.arena_bytes()) for scenario in pristines]
    for iteration in range(ITERATIONS):
        choice_index = r.randrange(len(pristines))
        pristine, (heap_bytes, arena_bytes) = pristines[choice_index], images[choice_index]
        params = pristine.params
        p = params.ptrsize
        heap_buf = bytearray(heap_bytes)
        arena_buf = bytearray(arena_bytes)
        for _ in range(r.randrange(1, 9)):
            target = heap_buf if r.random() < 0.7 else arena_buf
            if target is heap_buf:
                position = r.randrange(0, 0x700) if r.random() < 0.9 else r.randrange(len(heap_buf) - 0x40,
                                                                                       len(heap_buf))
            else:
                position = r.randrange(0, len(arena_buf))
            if r.random() < 0.5:
                target[position] = r.getrandbits(8)
            else:  # drop in a pointer-sized value: a heap address, a protected one or garbage
                position -= position % p
                roll = r.random()
                if roll < 0.4:
                    word = pristine.mapping + r.randrange(0, len(heap_bytes), 16)
                elif roll < 0.7:
                    spot = pristine.mapping + r.randrange(0, len(heap_bytes), 16)
                    word = protect_ptr(pristine.mapping + position, spot, ptrsize=p)
                else:
                    word = r.getrandbits(8 * p)
                target[position:position + p] = word.to_bytes(p, params.endian)
        memory = Memory([(pristine.mapping, bytes(heap_buf)), (pristine.arena.addr, bytes(arena_buf))])
        options = AnalysisOptions(ptrsize=p, endian=params.endian, glibc_version=params.glibc_version,
                                  malloc_alignment=params.malloc_alignment,
                                  max_chunks=r.choice((50, 100_000)), max_chain=r.choice((3, 1000)),
                                  safe_linking=r.choice((None, None, True, False)))
        report = analyze_heap(memory, pristine.base, arena_addr=pristine.arena.addr, options=options)
        assert report.walk is not None and len(report.chunk_states) == len(report.chunks)
        assert list(report.issues) == sorted(report.issues, key=lambda i: (i.addr, i.kind, i.detail, i.severity))
        if iteration % 4 == 0:
            text = format_report(report)
            assert text.startswith("# Heap Lens report")
            json.dumps(report_to_dict(report))
            annotations_for(report)


def test_fuzz_analyze_random_memory():
    r = rng()
    for _ in range(ITERATIONS):
        ptrsize = r.choice((4, 8))
        base = r.choice((0, 0x10000))  # base 0: addresses equal offsets, as in spec-style snapshots
        data = pointer_soup(r, base, r.choice((0x100, 0x400, 0x1000)), ptrsize, "little")
        if base == 0 and r.random() < 0.5:  # small pointers so that lists reach the first bytes
            data = b"".join(r.randrange(0, 0x40, 8).to_bytes(ptrsize, "little") for _ in range(len(data) // ptrsize))
        options = AnalysisOptions(ptrsize=ptrsize, glibc_version=r.choice(VERSIONS), max_chain=64)
        arena = r.choice((None, base, base + 0x40))
        tcache = r.choice((None, base, base + 0x10))
        report = analyze_heap(data, base + r.randrange(0, 0x40, 8), base=base, arena_addr=arena, tcache_addr=tcache,
                              options=options)
        assert all(issue.addr >= 0 for issue in report.issues)
        assert all(addr >= 0 for walk in report.bins for addr in walk.chunk_addrs)
        _plain_metadata(report_to_dict(report))
        assert all(addr >= 0 for addr, _ in annotations_for(report))


def _plain_metadata(value):
    """What Binary Ninja metadata accepts: str/bool/non-negative 64-bit int, lists and str-keyed dicts."""
    if isinstance(value, dict):
        for key, item in value.items():
            assert isinstance(key, str)
            _plain_metadata(item)
    elif isinstance(value, list):
        for item in value:
            _plain_metadata(item)
    else:
        assert isinstance(value, (str, bool, int)), repr(value)
        if isinstance(value, int) and not isinstance(value, bool):
            assert 0 <= value < (1 << 64), value


def test_fuzz_memory_regions():
    r = rng()
    for _ in range(ITERATIONS):
        reference = {}
        regions = []
        conflict = False
        for _ in range(r.randrange(0, 6)):
            start = r.randrange(0, 96)
            data = r.randbytes(r.randrange(0, 24))
            if r.random() < 0.6:  # consistent with what is already there
                data = bytes(reference.get(start + i, data[i]) for i in range(len(data)))
            for i, byte in enumerate(data):
                if reference.get(start + i, byte) != byte:
                    conflict = True
                reference.setdefault(start + i, byte)
            regions.append((start, data))
        try:
            memory = Memory(regions)
        except ParseError:
            assert conflict
            continue
        assert not conflict
        for addr in range(0, 130):
            mapped = memory.contains(addr)
            assert mapped == (addr in reference)
            if mapped:
                assert memory.read(addr, 1)[0] == reference[addr]


HEAP_INFO_KINDS = {"heap_info_unreadable", "heap_info_mismatch", "heap_info_cycle"}


def test_fuzz_heap_info_and_arena_heaps():
    """Random and planted heap_info images: read_heap_info raises only ParseError, arena_heaps never raises."""
    r = rng()
    parsed = 0
    for _ in range(ITERATIONS):
        ptrsize = r.choice((4, 8))
        endian = r.choice(("little", "big"))
        params = HeapParams(ptrsize=ptrsize, endian=endian, glibc_version=r.choice(((2, 31), (2, 35), (2, 43))))
        mask = (1 << (8 * ptrsize)) - 1
        heap_max = r.choice((0x10000, 0x100000, 0x4000000))
        heaps = [heap_max * (1 + index) for index in range(r.randrange(1, 4))]
        arena = heaps[0] + params.heap_info_size
        regions = []
        for heap in heaps:
            words = []
            for _ in range(r.choice((0, 1, 2, 4, 5, 6, 16))):  # short images are truncated heap_info
                roll = r.random()
                if roll < 0.25:
                    words.append(r.choice(heaps) + r.randrange(0, 0x100, ptrsize))  # an aligned pointer into it
                elif roll < 0.4:
                    words.append(r.choice(heaps + [0]))  # a prev link
                elif roll < 0.5:
                    words.append(arena)
                elif roll < 0.7:
                    words.append(r.choice((0, 0x1000, 0x21000, heap_max, heap_max + 1, heap_max * 2)))
                else:
                    words.append(r.getrandbits(8 * ptrsize))
            data = b"".join((word & mask).to_bytes(ptrsize, endian) for word in words) + r.randbytes(r.randrange(0, 64))
            regions.append((heap, data))
        reader = ByteReader(Memory(regions), ptrsize, endian)
        for heap in heaps:
            try:
                info = read_heap_info(reader, params, heap)
            except ParseError:
                continue
            parsed += 1
            assert info.addr == heap and info.struct_size == params.heap_info_size
            assert (info.pagesize is None) == (not params.heap_info_has_pagesize)
        top = r.choice(heaps) + r.randrange(0, heap_max, 8) if r.random() < 0.9 else r.getrandbits(8 * ptrsize)
        max_heaps = r.choice((1, 2, 4096))
        found, problems = arena_heaps(reader, params, r.choice((arena, heaps[0])), top & mask, heap_max,
                                      max_heaps=max_heaps)
        assert len(found) <= max_heaps
        assert all(kind in HEAP_INFO_KINDS and isinstance(detail, str) for kind, _, detail in problems)
        assert all(region.heap_info is not None and region.start >= region.heap_info.addr for region in found)
    assert parsed > 300


def test_fuzz_inspect_chunk():
    """Mutated chunk headers at aligned, misaligned and end-of-region addresses: only ParseError may escape."""
    r = rng()
    inspected = 0
    for _ in range(ITERATIONS):
        ptrsize = r.choice((4, 8))
        endian = r.choice(("little", "big"))
        params = HeapParams(ptrsize=ptrsize, endian=endian, glibc_version=r.choice(VERSIONS + [(2, 42), (2, 43)]))
        mask = (1 << (8 * ptrsize)) - 1
        base = r.choice((0x10000, 0x5655A000))
        size = r.choice((0x40, 0x100, 0x400))
        buf = bytearray(pointer_soup(r, base, size, ptrsize, endian))
        for _ in range(r.randrange(0, 6)):  # plant headers: plausible sizes, mmapped and huge-page bits, garbage
            offset = r.randrange(0, size, ptrsize)
            value = r.choice((0x20, 0x21, 0x31, 0x290, 0x411, 0x1002, 0x2003, 0x7, r.getrandbits(8 * ptrsize)))
            buf[offset:offset + ptrsize] = (value & mask).to_bytes(ptrsize, endian)
        if r.random() < 0.2:
            buf = buf[:r.randrange(0, len(buf) + 1)]  # truncated near the end of the region
        reader = ByteReader(Memory.from_bytes(bytes(buf), base), ptrsize, endian)
        aligned = base + r.randrange(0, size, 2 * ptrsize)
        addr = r.choice((aligned, aligned, base + r.randrange(0, size), base + size - r.randrange(1, 4 * ptrsize),
                         base - 8, 4, r.getrandbits(8 * ptrsize)))
        user_pointer = r.random() < 0.5
        try:
            view = inspect_chunk(reader, params, max(0, addr) & mask, user_pointer=user_pointer,
                                 safe_linking=r.choice((None, True, False)), tcache_key=r.choice((None, 0, base)),
                                 tcache_bins=r.choice((None, 64, 76)), page_size=r.choice((4096, 0x10000)))
        except ParseError:
            continue
        inspected += 1
        assert view.chunk.addr == view.requested - (2 * ptrsize if user_pointer else 0)
        assert view.free is None or view.next_chunk is not None
        assert format_chunk_view(view, params).startswith(f"# Chunk at {view.chunk.addr:#x}")
    assert inspected > 300


def test_fuzz_glibc_version_strings():
    r = rng()
    alphabet = "0123456789.glibcGLIBCv- _x²"
    for _ in range(ITERATIONS):
        text = "".join(r.choice(alphabet) for _ in range(r.randrange(0, 10)))
        try:
            major, minor = parse_glibc_version(text)
        except ParseError:
            continue
        assert major == 2 and 0 <= minor <= 999
