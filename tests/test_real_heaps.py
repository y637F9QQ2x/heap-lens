"""Heap Lens against heaps that real glibc builds produced (see fixtures/real/README.md).

Every expectation here comes from outside Heap Lens: the glibc debug
symbols (main_arena, mp_), the pointers the program got from malloc(), the
process memory map, well-known offsets (the unsorted bin header at
main_arena+0x58 before glibc 2.27 and main_arena+0x60 from 2.27 on x86-64)
and glibc's own malloc_info() output.
"""

from __future__ import annotations

import base64
import glob
import json
import os
import re
import zlib
from functools import lru_cache

import pytest

from heap_lens.core.analysis import AnalysisOptions, analyze_arenas, analyze_heap
from heap_lens.core.arena import LAYOUT_GROUPS
from heap_lens.core.bins import KIND_FASTBIN, KIND_TCACHE
from heap_lens.core.chunk import read_chunk
from heap_lens.core.chunkview import inspect_chunk
from heap_lens.core.mallocpar import read_malloc_par
from heap_lens.core.memory import ByteReader, Memory, PagedMemory
from heap_lens.core.params import HeapParams, parse_glibc_version
from heap_lens.core.report import format_report, report_to_dict
from heap_lens.core.version import version_from_banner

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "real")
PATHS = sorted(glob.glob(os.path.join(FIXTURES, "*.json")))
IDS = [os.path.basename(path)[:-5] for path in PATHS]

# offset of unsorted_chunks(&main_arena) (bin_at(1)), from glibc's struct layout and public write-ups
UNSORTED_OFFSET = {  # (pointer size, MALLOC_ALIGNMENT, layout group)
    (8, 16, "fastbins"): 0x58, (8, 16, "have_fastchunks"): 0x60, (8, 16, "none"): 0x08,
    (4, 8, "fastbins"): 0x30, (4, 8, "have_fastchunks"): 0x34, (4, 8, "none"): 0x08,  # 10 fastbins
    (4, 16, "have_fastchunks"): 0x38, (4, 16, "none"): 0x08,  # i386: 11 fastbins
}


@lru_cache(maxsize=None)
def load(path):
    with open(path, encoding="utf-8") as handle:
        fixture = json.load(handle)
    regions = [(start, zlib.decompress(base64.b64decode(blob))) for start, blob in fixture["regions"]]
    return fixture, tuple(regions)


def memory_of(path):
    return Memory(load(path)[1])


def version_of(fixture):
    return parse_glibc_version(fixture["glibc"])


def endian_of(fixture):
    return fixture.get("endian", "little")


def alignment_of(fixture):
    """MALLOC_ALIGNMENT of the target: glibc's i386 override (2.26+), else max(2 * SIZE_SZ, alignof(long double))."""
    if fixture["ptrsize"] == 8:
        return 16
    if fixture["arch"] == "x86":
        return 16 if version_of(fixture) >= (2, 26) else 8
    return 8  # armv7: long double is a double


def reader_of(path):
    fixture, _ = load(path)
    return ByteReader(memory_of(path), fixture["ptrsize"], endian_of(fixture))


def options_of(fixture, **overrides):
    version = version_of(fixture)
    values = dict(ptrsize=fixture["ptrsize"], endian=endian_of(fixture), glibc_version=version,
                  malloc_alignment=alignment_of(fixture), trust_version=True)
    values.update(overrides)
    return AnalysisOptions(**values)


def chunk_of(fixture, pointer):
    return pointer - 2 * fixture["ptrsize"]


def malloc_info(fixture):
    """Per arena (fast count, fast size, rest count, rest size, system_mem) from the XML."""
    pattern = re.compile(
        r'<heap nr="\d+">.*?(?:<total type="fast" count="(\d+)" size="(\d+)"/>\s*)?'
        r'<total type="rest" count="(\d+)" size="(\d+)"/>\s*<system type="current" size="(\d+)"/>', re.S)
    return [tuple(int(value or 0) for value in match) for match in pattern.findall(fixture["malloc_info"])]


def analyse_main(path, **overrides):
    fixture, _ = load(path)
    symbols = fixture["symbols"]
    return analyze_heap(memory_of(path), fixture["heap"][0], options=options_of(fixture, **overrides),
                        main_arena=symbols["main_arena"], mp_addr=symbols["mp_"],
                        global_max_fast_addr=symbols.get("global_max_fast"))


def analyse_all(path, **overrides):
    fixture, _ = load(path)
    symbols = fixture["symbols"]
    return analyze_arenas(memory_of(path), symbols["main_arena"], options=options_of(fixture, **overrides),
                          mp_addr=symbols["mp_"], global_max_fast_addr=symbols.get("global_max_fast"))


def test_fixtures_are_present():
    assert len(PATHS) >= 20
    versions = {load(path)[0]["glibc"] for path in PATHS}
    assert {"2.23", "2.27", "2.31", "2.35", "2.39", "2.42", "2.43", "2.44"} <= versions
    assert {load(path)[0]["ptrsize"] for path in PATHS} == {4, 8}
    assert {load(path)[0]["arch"] for path in PATHS} == {"x86_64", "x86", "aarch64", "armv7", "s390x"}
    assert {endian_of(load(path)[0]) for path in PATHS} == {"little", "big"}


@pytest.mark.parametrize("path", PATHS, ids=IDS)
def test_real_heap_is_consistent(path):
    fixture, _ = load(path)
    report = analyse_main(path)
    assert report.issues == (), [issue for issue in report.issues]
    assert report.walk.status == "top" and report.arena_kind == "main"
    assert report.params.glibc_version == version_of(fixture)
    assert report.heap_start == HeapParams(report.params.ptrsize, malloc_alignment=report.params.malloc_alignment
                                           ).first_chunk_at(fixture["heap"][0])
    assert report.chunks[-1].addr == report.arena.top and report.chunk_states[-1] == "top"
    text = format_report(report)
    assert "No inconsistencies found." in text
    report_to_dict(report)


@pytest.mark.parametrize("path", PATHS, ids=IDS)
def test_unsorted_header_matches_the_real_fd(path):
    fixture, _ = load(path)
    report = analyse_main(path)
    params = report.params
    group = "none" if not params.has_fastbins else ("have_fastchunks" if params.has_have_fastchunks else "fastbins")
    key = (params.ptrsize, params.malloc_alignment, group)
    assert report.arena.unsorted_header == fixture["symbols"]["main_arena"] + UNSORTED_OFFSET[key]
    reader = reader_of(path)
    regular = [walk for walk in report.bins if walk.kind in ("unsorted", "smallbin", "largebin")]
    assert regular
    for walk in regular:  # the fd glibc wrote into the last chunk of each bin is that bin's header
        assert reader.ptr(walk.entries[-1] + 2 * params.ptrsize) == report.arena.bin_header(walk.index)
    unsorted = [walk for walk in regular if walk.label == "unsorted"]
    if unsorted:
        assert reader.ptr(unsorted[0].entries[-1] + 2 * params.ptrsize) == report.arena.unsorted_header


@pytest.mark.parametrize("path", PATHS, ids=IDS)
def test_labelled_chunks_have_the_right_state(path):
    fixture, _ = load(path)
    arenas = analyse_all(path)
    members, states = {}, {}
    for report in arenas.reports:
        members.update(report.free_lists())
        states.update(zip((chunk.addr for chunk in report.chunks), report.chunk_states))
    freed = [(name, chunk_of(fixture, ptr)) for name, ptr in fixture["labels"] if name.endswith("_freed")]
    missing = [(name, addr) for name, addr in freed if addr not in members]
    # pthread_create() calls calloc() after the frees, and glibc may hand one freed chunk (or its split) back
    allowed = 0 if fixture["scenario"] == "plain" else (2 if fixture["scenario"] == "big" else 1)
    assert len(missing) <= allowed, missing
    for name, ptr in fixture["labels"]:
        if name.endswith("_used") and name != "mmapped_used":
            assert states[chunk_of(fixture, ptr)].startswith("in use"), name


@pytest.mark.parametrize("path", PATHS, ids=IDS)
def test_free_lists_match_malloc_info(path):
    fixture, _ = load(path)
    arenas = analyse_all(path)
    expected = malloc_info(fixture)
    assert len(expected) == len(arenas.reports)
    top_counted = version_of(fixture) >= (2, 29)  # older malloc_info() left the top chunk out of "rest"
    for report, (fast_count, fast_size, rest_count, rest_size, system) in zip(arenas.reports, expected):
        by_addr = {chunk.addr: chunk for chunk in report.chunks}
        fast = [walk for walk in report.bins if walk.kind == KIND_FASTBIN]
        regular = [walk for walk in report.bins if walk.kind in ("unsorted", "smallbin", "largebin")]
        assert sum(len(walk.entries) for walk in fast) == fast_count
        assert sum(sum(walk.sizes) for walk in fast) == fast_size
        top = by_addr[report.arena.top]
        assert sum(len(walk.entries) for walk in regular) + top_counted == rest_count
        raw = sum(by_addr[addr].raw_size for walk in regular for addr in walk.entries)  # chunksize_nomask
        assert raw + (top.size if top_counted else 0) == rest_size
        assert report.arena.system_mem == system


@pytest.mark.parametrize("path", PATHS, ids=IDS)
def test_arena_ring_and_thread_heaps(path):
    fixture, _ = load(path)
    arenas = analyse_all(path)
    assert arenas.ring_status == "ok" and arenas.error_count == arenas.warning_count == 0
    threads = fixture["scenario"] != "plain"
    assert len(arenas.ring) == (2 if threads else 1)
    if not threads:
        return
    thread = arenas.reports[1]
    assert thread.arena_kind == "thread" and len(thread.heaps) == len(fixture["thread_heaps"])
    assert {region.heap_info.addr for region in thread.heaps} == {start for start, _ in fixture["thread_heaps"]}
    assert all(region.heap_info.ar_ptr == thread.arena_addr for region in thread.heaps)
    used = chunk_of(fixture, next(ptr for name, ptr in fixture["labels"] if name == "thread_used"))
    assert used in {chunk.addr for chunk in thread.chunks}
    # every thread chunk in use carries NON_MAIN_ARENA (no non_main_arena_mismatch was reported above)
    assert any(chunk.non_main_arena for chunk in thread.chunks)


@pytest.mark.parametrize("path", [path for path in PATHS if "plain" not in path], ids=lambda p: os.path.basename(p))
def test_thread_heap_start_without_any_arena(path):
    fixture, _ = load(path)
    heap = fixture["thread_heaps"][0][0]
    report = analyze_heap(memory_of(path), heap, options=options_of(fixture))
    assert report.arena_kind is None or report.arena_source.startswith("heap_info.ar_ptr")
    assert report.arena_addr == analyse_all(path).ring[1]
    assert report.issues == () and report.walk.status == "top"
    first_chunk = analyze_heap(memory_of(path), report.heaps[0].start, options=options_of(fixture))
    assert first_chunk.arena_addr == report.arena_addr and first_chunk.issues == ()


@pytest.mark.parametrize("path", PATHS, ids=IDS)
def test_main_heap_is_located_from_the_arena(path):
    fixture, _ = load(path)
    symbols = fixture["symbols"]
    memory = memory_of(path)
    expected = analyse_main(path).heap_start
    with_mp = analyze_heap(memory, arena_addr=symbols["main_arena"], main_arena=symbols["main_arena"],
                           mp_addr=symbols["mp_"], discover=True, options=options_of(fixture))
    assert with_mp.heaps[0].start == expected and "sbrk_base" in with_mp.heaps[0].source
    assert with_mp.issues == ()
    from_top = analyze_heap(memory, arena_addr=symbols["main_arena"], discover=True, options=options_of(fixture))
    assert from_top.heaps[0].start == expected and "system_mem" in from_top.heaps[0].source


@pytest.mark.parametrize("path", PATHS, ids=IDS)
def test_mp_fields(path):
    fixture, _ = load(path)
    report = analyse_main(path)
    assert report.mp is not None and report.mp.sbrk_base == fixture["heap"][0]
    version = version_of(fixture)
    if version >= (2, 26):
        expected = 16 if version >= (2, 43) else 7
        assert report.mp.tcache_count == expected == report.tcache_count
        assert report.tcache is not None and report.tcache.nbins == (76 if version >= (2, 42) else 64)


@pytest.mark.parametrize("path", PATHS, ids=IDS)
def test_version_is_recovered_without_being_told(path):
    fixture, _ = load(path)
    report = analyse_main(path, glibc_version=(2, 35), trust_version=False)
    actual = version_of(fixture)
    group = next(index for index, (lo, hi, _) in enumerate(LAYOUT_GROUPS) if lo <= actual <= hi)
    lo, hi, _ = LAYOUT_GROUPS[group]
    assert lo <= report.params.glibc_version <= hi
    assert report.error_count == 0 and report.warning_count == 0


@pytest.mark.parametrize("path", [path for path in PATHS if load(path)[0]["banner"]], ids=lambda p: os.path.basename(p))
def test_banner_names_the_version(path):
    fixture, regions = load(path)
    banner = fixture["banner"]
    start, data = next((start, data) for start, data in regions if start <= banner < start + len(data))
    assert version_from_banner(data[banner - start - 32 if banner - start >= 32 else 0:]) == version_of(fixture)


# only 32-bit layouts with fastbins depend on MALLOC_ALIGNMENT (it sets NFASTBINS)
FASTBIN_32 = [path for path in PATHS if load(path)[0]["ptrsize"] == 4 and version_of(load(path)[0]) < (2, 43)]


@pytest.mark.parametrize("path", FASTBIN_32, ids=lambda p: os.path.basename(p))
def test_layout_check_corrects_a_wrong_alignment_on_32_bit(path):
    fixture, _ = load(path)
    wrong = 16 if alignment_of(fixture) == 8 else 8
    report = analyse_main(path, malloc_alignment=wrong)
    assert report.params.malloc_alignment != wrong and report.issues == ()
    assert any("does not fit the arena" in note for note in report.notes)


def test_large_tcache_bins_of_glibc_2_43():
    path = next(path for path in PATHS if "2.43-x86_64-plain" in path)
    fixture, _ = load(path)
    report = analyse_main(path)
    large = [walk for walk in report.bins if walk.kind == KIND_TCACHE and walk.index >= 64 and walk.entries]
    assert large, "glibc.malloc.tcache_max=0x10000 sends large chunks to the large tcache bins"
    for walk in large:
        assert list(walk.sizes) == sorted(walk.sizes)  # tcache_put_large keeps them sorted
        assert walk.count_kind == "num_slots" and walk.expected_count == len(walk.entries)
    assert report.issues == ()


MMAPPED_PATHS = [path for path in PATHS
                 if reader_of(path).contains(dict(load(path)[0]["labels"])["mmapped_used"] - 16, 16)]


def test_mmapped_fixtures_cover_both_layouts():
    versions = {version_of(load(path)[0]) for path in MMAPPED_PATHS}
    assert {(2, 23), (2, 35), (2, 42)} <= versions and {(2, 43), (2, 44)} <= versions
    assert {load(path)[0]["arch"] for path in MMAPPED_PATHS} >= {"x86_64", "x86"}


@pytest.mark.parametrize("path", MMAPPED_PATHS, ids=[os.path.basename(path)[:-5] for path in MMAPPED_PATHS])
def test_mmapped_chunk_view(path):
    """glibc's own mmapped chunks pass the munmap_chunk() check with the layout of their version."""
    fixture, _ = load(path)
    report = analyse_main(path)
    pointer = next(ptr for name, ptr in fixture["labels"] if name == "mmapped_used")
    view = inspect_chunk(reader_of(path), report.params, pointer, user_pointer=True)
    chunk = view.chunk
    assert chunk.is_mmapped and view.munmap_ok is True and not view.warnings and view.bins == ()
    assert view.mmap_base % 4096 == 0 and view.mmap_size % 4096 == 0 and view.mmap_huge_page is False
    assert view.mmap_base <= chunk.addr < chunk.mem <= view.mmap_base + view.mmap_size
    if version_of(fixture) >= (2, 43):  # mmap_set_chunk: the size leaves out a trailing header
        assert (chunk.prev_size + chunk.size) % 4096 != 0
        assert view.mmap_size == chunk.prev_size + chunk.size + 2 * fixture["ptrsize"]
        assert view.usable_size == chunk.size - fixture["ptrsize"]
    else:
        assert view.mmap_size == chunk.prev_size + chunk.size
        assert view.usable_size == chunk.size - 2 * fixture["ptrsize"]
    # the user data reaches the end of the mapping (minus the trailing size field from 2.43)
    tail = fixture["ptrsize"] if version_of(fixture) >= (2, 43) else 0
    assert chunk.mem + view.usable_size + tail == view.mmap_base + view.mmap_size


def test_paged_memory_gives_the_same_result():
    path = next(path for path in PATHS if "2.39" in path)
    fixture, regions = load(path)
    spans = [(start, start + len(data)) for start, data in regions]

    def fetch(addr, size):
        for start, data in regions:
            if start <= addr < start + len(data):
                return data[addr - start:addr - start + size]
        return b""

    paged = PagedMemory(spans, fetch)
    symbols = fixture["symbols"]
    eager = analyse_all(path)
    lazy = analyze_arenas(paged, symbols["main_arena"], options=options_of(fixture), mp_addr=symbols["mp_"])
    assert [len(report.chunks) for report in lazy.reports] == [len(report.chunks) for report in eager.reports]
    assert lazy.error_count == 0 and paged.bytes_read < sum(len(data) for _, data in regions)


# --- corruption planted into real layouts ---------------------------------------------------


def corrupted(path, edits):
    fixture, regions = load(path)
    order = endian_of(fixture)
    blobs = [(start, bytearray(data)) for start, data in regions]
    for addr, value, width in edits:
        for start, data in blobs:
            if start <= addr < start + len(data):
                data[addr - start:addr - start + width] = value.to_bytes(width, order)
                break
        else:  # pragma: no cover - a broken test
            raise AssertionError(hex(addr))
    return Memory([(start, bytes(data)) for start, data in blobs])


@pytest.mark.parametrize("name", ["glibc-2.35-x86_64-threads", "glibc-2.43-i386-threads", "glibc-2.27-x86_64-threads"])
def test_planted_corruption_on_real_heaps(name):
    path = os.path.join(FIXTURES, name + ".json")
    fixture, _ = load(path)
    clean = analyse_main(path)
    p = fixture["ptrsize"]
    symbols = fixture["symbols"]
    used = chunk_of(fixture, next(ptr for label, ptr in fixture["labels"] if label == "last_used"))
    top = clean.arena.top
    top_size = next(chunk for chunk in clean.chunks if chunk.addr == top).raw_size
    large = next(walk for walk in clean.bins if walk.kind == "largebin" and len(walk.entries) >= 1)
    leader = large.entries[0]
    edits = [
        (used + p, next(chunk for chunk in clean.chunks if chunk.addr == used).raw_size | 0x4, p),  # NON_MAIN_ARENA
        (top + p, top_size + 0x100, p),  # top size no longer ends on a page boundary
        (leader + 5 * p, 0x41414140, p),  # bk_nextsize of a large-bin leader
    ]
    memory = corrupted(path, edits)
    report = analyze_heap(memory, fixture["heap"][0], options=options_of(fixture), main_arena=symbols["main_arena"],
                          mp_addr=symbols["mp_"])
    found = {(issue.kind, issue.addr) for issue in report.issues}
    assert ("non_main_arena_mismatch", used) in found
    assert ("top_end_misaligned", top) in found
    assert ("corrupted_bk_nextsize", leader) in found


def test_overflowed_size_on_a_real_heap_is_resynchronised():
    path = os.path.join(FIXTURES, "glibc-2.31-x86_64-threads.json")
    fixture, _ = load(path)
    clean = analyse_main(path)
    victim = clean.chunks[5]
    memory = corrupted(path, [(victim.addr + 8, 0x4141414141414141, 8)])
    report = analyze_heap(memory, fixture["heap"][0], options=options_of(fixture),
                          main_arena=fixture["symbols"]["main_arena"])
    assert report.walk.status == "top"
    assert ("corrupted_region", victim.addr) in {(issue.kind, issue.addr) for issue in report.issues}
    assert len(report.chunks) >= len(clean.chunks) - 2  # everything after the bad header is still walked
    assert "top_not_reached" not in {issue.kind for issue in report.issues}


def test_heap_info_size_and_thread_arena_offsets():
    """Thread arenas sit right after heap_info: 0x20 bytes before glibc 2.35 and 0x30 from 2.35 on x86-64."""
    for path in PATHS:
        fixture, _ = load(path)
        if fixture["scenario"] == "plain" or fixture["ptrsize"] != 8:
            continue
        ring = analyse_all(path).ring
        offset = ring[1] - (ring[1] & ~((64 << 20) - 1))
        assert offset == (0x30 if version_of(fixture) >= (2, 35) else 0x20), fixture["id"]


def test_reading_mp_with_the_wrong_version_is_detected_as_implausible():
    path = os.path.join(FIXTURES, "glibc-2.23-x86_64-threads.json")
    fixture, _ = load(path)
    params = HeapParams(glibc_version=(2, 23))
    mp = read_malloc_par(ByteReader(memory_of(path), 8), params, fixture["symbols"]["mp_"])
    assert mp.sbrk_base == fixture["heap"][0] and mp.tcache_count is None and mp.problems(params) == []
    first = read_chunk(ByteReader(memory_of(path), 8), fixture["heap"][0])
    assert first.prev_inuse and not first.non_main_arena


@pytest.mark.parametrize("path", PATHS, ids=IDS)
def test_main_arena_is_found_from_the_top_chunk(path):
    from heap_lens.core.analysis import locate_arena_by_top

    fixture, regions = load(path)
    report = analyse_main(path)
    top = report.arena.top
    pattern = top.to_bytes(fixture["ptrsize"], endian_of(fixture))
    hits = []
    for start, data in regions:
        position = data.find(pattern)
        while position >= 0:
            hits.append(start + position)
            position = data.find(pattern, position + 1)
    found = locate_arena_by_top(reader_of(path), report.params, top, hits)
    assert found is not None and found[0] == fixture["symbols"]["main_arena"]
