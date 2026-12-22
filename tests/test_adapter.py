from __future__ import annotations

import json

import binaryninja as bn
import pytest

from heap_lens import bn_adapter
from heap_lens.core.analysis import AnalysisOptions, analyze_heap
from heap_lens.core.arena import encode_malloc_state
from heap_lens.core.checks import Issue
from heap_lens.core.errors import AnalysisCancelled, ParseError
from heap_lens.core.memory import PagedMemory
from heap_lens.core.params import DEFAULT_GLIBC, HeapParams
from heap_lens.core.safe_linking import protect_ptr

from synthetic_heap import standard_heap, thread_heaps


def scenario_view(scenario=None, *, symbol=True, arch=None):
    scenario = scenario or standard_heap()
    bv = bn.BinaryView(arch=arch or bn.Architecture("x86_64", 8))
    bv.add_segment(scenario.mapping, scenario.heap.to_bytes())
    page = scenario.arena.addr & ~0xFFF
    bv.add_segment(page, bytes(scenario.arena.addr - page) + scenario.builder.arena_bytes() + bytes(0x100))
    if symbol:
        bv.define_user_symbol(bn.Symbol(bn.SymbolType.DataSymbol, scenario.arena.addr, "main_arena"))
    return scenario, bv


def thread_view(threads=None, *, symbol=True):
    threads = threads or thread_heaps()
    bv = bn.BinaryView(arch=bn.Architecture("x86_64", 8))
    for start, data in threads.regions():
        if start == threads.main.arena.addr:
            page = start & ~0xFFF
            bv.add_segment(page, bytes(start - page) + data + bytes(0x100))
        else:
            bv.add_segment(start, data)
    if symbol:
        bv.define_user_symbol(bn.Symbol(bn.SymbolType.DataSymbol, threads.main.arena.addr, "main_arena"))
    return threads, bv


# --- view properties ----------------------------------------------------------


def test_pointer_size_and_endianness():
    assert bn_adapter.view_pointer_size(bn.BinaryView(arch=bn.Architecture("x86", 4))) == 4
    big = bn.BinaryView(arch=bn.Architecture("mips32", 4, bn.Endianness.BigEndian))
    assert bn_adapter.view_endianness(big) == "big"
    assert bn_adapter.view_endianness(bn.BinaryView()) == "little"
    no_arch = bn.BinaryView()
    no_arch.arch = None
    assert bn_adapter.view_pointer_size(no_arch) == 8 and bn_adapter.view_endianness(no_arch) == "little"
    with pytest.raises(ParseError):
        bn_adapter.view_pointer_size(bn.BinaryView(arch=bn.Architecture("avr", 2)))


def test_endianness_falls_back_to_the_architecture():
    class ArchOnly:
        endianness = None
        arch = bn.Architecture("ppc", 4, bn.Endianness.BigEndian)

    assert bn_adapter.view_endianness(ArchOnly()) == "big"


def test_supported_view():
    assert bn_adapter.supported_view(bn.BinaryView())
    assert not bn_adapter.supported_view(None)
    assert not bn_adapter.supported_view(bn.BinaryView(arch=bn.Architecture("msp430", 2)))


@pytest.mark.parametrize(
    "arch, size, version, expected",
    [("x86", 4, (2, 26), 16), ("x86", 4, (2, 25), 8), ("armv7", 4, (2, 35), 8), ("x86_64", 8, (2, 35), 16),
     ("aarch64", 8, (2, 23), 16), ("ppc", 4, (2, 26), 16), ("ppc", 4, (2, 25), 8), ("ppc_le", 4, (2, 35), 16),
     ("ppc64", 8, (2, 35), 16), ("rv32gc", 4, (2, 33), 16), ("mips32", 4, (2, 35), 8), ("thumb2", 4, (2, 35), 8)],
)
def test_default_alignment(arch, size, version, expected):
    bv = bn.BinaryView(arch=bn.Architecture(arch, size))
    assert bn_adapter.default_alignment(bv, size, version) == expected


# --- settings -----------------------------------------------------------------


def test_setting_falls_back_when_unregistered():
    assert bn_adapter.setting("heap_lens.annotate", "bool", True) is True
    assert bn_adapter.setting("heap_lens.maxChunks", "int", 7) == 7
    assert bn_adapter.setting("heap_lens.glibcVersion", "str", "2.31") == "2.31"


def test_options_from_default_settings(settings_registered):
    options = bn_adapter.options_from_settings(bn.BinaryView())
    defaults = AnalysisOptions()
    assert (options.ptrsize, options.glibc_version, options.malloc_alignment) == (8, DEFAULT_GLIBC, 16)
    assert options.max_chunks == defaults.max_chunks and options.max_chain == defaults.max_chain
    assert options.tcache_bins is None and options.tcache_count is None and options.heap_max_size is None
    assert options.page_size == 4096 and options.trust_version is False and options.setting_notes == ()
    assert "no version string was found" in options.version_source and "heap_lens.glibcVersion" in options.version_source
    assert options.alignment_source.startswith("default")
    i386 = bn_adapter.options_from_settings(bn.BinaryView(arch=bn.Architecture("x86", 4)))
    assert i386.ptrsize == 4 and i386.malloc_alignment == 16 and "x86" in i386.alignment_source


def test_options_from_custom_settings(settings_registered):
    settings = settings_registered
    settings.set_string("heap_lens.glibcVersion", "glibc 2.27")
    settings.set_string("heap_lens.safeLinking", "on")
    settings.set_integer("heap_lens.mallocAlignment", 32)
    settings.set_integer("heap_lens.maxChunks", 50_000_000)
    settings.set_integer("heap_lens.maxChainLength", 0)
    settings.set_integer("heap_lens.tcacheBins", 70)
    settings.set_integer("heap_lens.tcacheCount", 9)
    settings.set_integer("heap_lens.pageSize", 0x4000)
    settings.set_integer("heap_lens.heapMaxSize", 0x200000)
    big = bn.BinaryView(arch=bn.Architecture("ppc", 4, bn.Endianness.BigEndian))
    options = bn_adapter.options_from_settings(big)
    assert options.glibc_version == (2, 27) and options.safe_linking is True and options.trust_version
    assert options.version_source == "setting heap_lens.glibcVersion"
    assert options.malloc_alignment == 32 and options.endian == "big" and options.ptrsize == 4
    assert options.alignment_source == "setting heap_lens.mallocAlignment"
    assert options.max_chunks == 5_000_000 and options.max_chain == 1
    assert options.tcache_bins == 70 and options.tcache_count == 9
    assert options.page_size == 0x4000 and options.heap_max_size == 0x200000
    settings.set_string("heap_lens.safeLinking", "off")
    assert bn_adapter.options_from_settings(big).safe_linking is False


def test_invalid_settings_fall_back_with_warnings_and_notes(settings_registered):
    settings = settings_registered
    settings.set_string("heap_lens.glibcVersion", "banana")
    settings.set_integer("heap_lens.mallocAlignment", 12)
    settings.set_string("heap_lens.safeLinking", "maybe")
    settings.set_integer("heap_lens.pageSize", 5000)
    settings.set_integer("heap_lens.heapMaxSize", 0x30000)
    options = bn_adapter.options_from_settings(bn.BinaryView())
    assert options.glibc_version == (2, 35) and options.malloc_alignment == 16 and options.safe_linking is None
    assert options.page_size == 4096 and options.heap_max_size is None and not options.trust_version
    warnings = [text for level, text in bn.LOG if level == "warn"]
    assert len(warnings) == 2 and any("banana" in text for text in warnings)
    notes = " | ".join(options.setting_notes)
    assert "banana" in notes and "mallocAlignment 12" in notes and "pageSize 5000" in notes
    assert "heapMaxSize" in notes


def test_heap_max_size_above_the_registered_maximum_falls_back(settings_registered):
    # Binary Ninja stores a number setting above its registered maxValue (1 TiB) without complaint.
    settings_registered.set_integer("heap_lens.heapMaxSize", 1 << 41)
    options = bn_adapter.options_from_settings(bn.BinaryView())
    assert options.heap_max_size is None
    assert any("heapMaxSize 0x20000000000" in note for note in options.setting_notes)


def test_glibc_version_detection():
    banner = b"\x00" * 64 + b"GNU C Library (Example GLIBC 2.39-0example8.12) stable release version 2.39.\n"
    bv = bn.BinaryView(banner, start=0x7000)
    assert bn_adapter.detect_glibc_version(bv) == ((2, 39), "libc banner at 0x7040")
    path = bn.BinaryView(b"/lib/x86_64-linux-gnu/libc-2.27.so\x00", start=0x1000)
    assert bn_adapter.detect_glibc_version(path) == ((2, 27), "libc file name at 0x1016")
    assert bn_adapter.detect_glibc_version(bn.BinaryView(b"nothing here", start=0)) is None
    decoy = bn.BinaryView(b"GNU C Library is great\x00" * 3, start=0)
    assert bn_adapter.detect_glibc_version(decoy) is None


def _banner(version):
    return f"GNU C Library (Example GLIBC {version}-0example1) stable release version {version}.\n\x00".encode()


def test_glibc_version_in_read_only_memory_wins_over_planted_strings():
    bv = bn.BinaryView(arch=bn.Architecture("x86_64", 8))
    bv.add_segment(0x555555559000, b"\x00" * 0x40 + _banner("2.23"))  # heap data: writable, comes first
    bv.add_segment(0x7FFFF7DD0000, _banner("2.35"), flags=bn.SegmentFlag.SegmentReadable)  # libc .rodata
    assert bn_adapter.detect_glibc_version(bv) == ((2, 35), "libc banner at 0x7ffff7dd0000")
    assert not any(level == "warn" for level, _ in bn.LOG)


def test_disagreeing_version_strings_in_writable_memory_are_not_trusted():
    bv = bn.BinaryView(arch=bn.Architecture("x86_64", 8))
    bv.add_segment(0x555555559000, _banner("2.23"))
    bv.add_segment(0x7FFFF7FF0000, _banner("2.35"))
    assert bn_adapter.detect_glibc_version(bv) is None
    warnings = [text for level, text in bn.LOG if level == "warn"]
    assert len(warnings) == 1 and "disagree" in warnings[0] and "2.23 at 0x555555559000" in warnings[0]
    agreeing = bn.BinaryView(arch=bn.Architecture("x86_64", 8))
    agreeing.add_segment(0x555555559000, _banner("2.35"))
    agreeing.add_segment(0x7FFFF7FF0000, _banner("2.35"))
    assert bn_adapter.detect_glibc_version(agreeing) == ((2, 35), "libc banner at 0x555555559000")
    path_only = bn.BinaryView(arch=bn.Architecture("x86_64", 8))
    path_only.add_segment(0x1000, b"/lib/x86_64-linux-gnu/libc-2.27.so\x00")
    assert bn_adapter.detect_glibc_version(path_only) == ((2, 27), "libc file name at 0x1016")


def test_glibc_version_detection_survives_api_failures(settings_registered):
    class Broken(bn.BinaryView):
        def find_next_data(self, start, data, flags=None):
            raise RuntimeError("search failed")

    assert bn_adapter.detect_glibc_version(Broken(b"GNU C Library", start=0)) is None

    class Unreadable(bn.BinaryView):
        def read(self, addr, length):
            raise RuntimeError("read failed")

    assert bn_adapter.detect_glibc_version(Unreadable(b"GNU C Library", start=0)) is None

    class NoSearch:
        start = 0
        end = 0

    assert list(bn_adapter._hits(NoSearch(), b"x")) == []
    banner = b"GNU C Library (GNU libc) stable release version 2.31.\n"
    bv = bn.BinaryView(banner, start=0x1000)
    options = bn_adapter.options_from_settings(bv)
    assert options.glibc_version == (2, 31) and options.trust_version and "banner" in options.version_source
    assert bn_adapter.options_from_settings(bv, detect=False).glibc_version == DEFAULT_GLIBC


# --- reading ------------------------------------------------------------------


def test_readable_span():
    bv = bn.BinaryView()
    bv.add_segment(0x1000, b"\x00" * 0x100)
    bv.add_segment(0x4000, b"\x00" * 0x10, flags=bn.SegmentFlag.SegmentExecutable)
    assert bn_adapter.readable_span(bv, 0x1080) == (0x1000, 0x1100)
    assert bn_adapter.readable_span(bv, 0x4000) is None
    assert bn_adapter.readable_span(bv, 0x3000) is None
    assert bn_adapter.readable_span(bv, -1) is None and bn_adapter.readable_span(bv, "0x10") is None
    raw = bn.BinaryView(b"\x01" * 0x40, start=0x800)
    assert bn_adapter.readable_span(raw, 0x810) == (0x800, 0x840)
    assert bn_adapter.readable_span(raw, 0x900) is None
    assert bn_adapter.readable_spans(bv) == [(0x1000, 0x1100)]
    assert bn_adapter.readable_spans(raw) == [(0x800, 0x840)]
    assert bn_adapter.readable_spans(bn.BinaryView()) == []


def test_read_memory_budget_and_short_reads():
    bv = bn.BinaryView()
    bv.add_segment(0x1000, b"A" * 0x80, length=0x100)  # unbacked tail
    bv.add_segment(0x9000, b"B" * 0x40)
    memory = bn_adapter.read_memory(bv, [(0x1000, 0x1100), (0x9000, 0x9040), (0x5000, 0x4000)])
    assert memory.regions == ((0x1000, 0x1080), (0x9000, 0x9040))
    capped = bn_adapter.read_memory(bv, [(0x1000, 0x1100), (0x9000, 0x9040)], max_bytes=0x90)
    assert capped.regions == ((0x1000, 0x1080), (0x9000, 0x9010))
    assert bn_adapter.read_memory(bv, [(0x1000, 0x1100)], max_bytes=0).regions == ()


def test_view_memory_reads_on_demand_and_keeps_holes():
    bv = bn.BinaryView()
    bv.add_segment(0x10000, b"A" * 0x1800, length=0x4000)  # backed only for 0x1800 bytes
    bv.add_segment(0x200000, b"B" * 0x100)
    memory = bn_adapter.view_memory(bv, max_bytes=0x10000)
    assert isinstance(memory, PagedMemory) and bv.reads == []
    assert memory.read(0x10ffe, 4) == b"AAAA"
    assert memory.contains(0x200000, 0x100) and not memory.contains(0x11800, 1)
    assert memory.short_reads == (0x11800,)
    assert {start for start, _ in bv.reads} == {0x10000, 0x11000, 0x200000}
    tiny = bn_adapter.view_memory(bv, max_bytes=0x1000)
    assert tiny.contains(0x10000, 0x1000) and not tiny.contains(0x11000, 1)
    assert tiny.budget_stop == 0x11000


def test_find_symbols_and_address_parsing(settings_registered):
    bv = bn.BinaryView()
    assert bn_adapter.find_main_arena(bv) is None and bn_adapter.find_mp(bv) is None
    assert bn_adapter.find_global_max_fast(bv) is None
    bv.define_user_symbol(bn.Symbol(bn.SymbolType.DataSymbol, 0x7000, "main_arena", raw_name="main_arena"))
    bv.define_user_symbol(bn.Symbol(bn.SymbolType.DataSymbol, 0x6000, "mp_"))
    bv.define_user_symbol(bn.Symbol(bn.SymbolType.DataSymbol, 0x6800, "global_max_fast"))
    assert bn_adapter.find_main_arena(bv) == 0x7000 and bn_adapter.find_mp(bv) == 0x6000
    assert bn_adapter.find_global_max_fast(bv) == 0x6800
    settings_registered.set_string("heap_lens.mpAddress", "0x6100")
    assert bn_adapter.find_mp(bv) == 0x6100
    settings_registered.set_string("heap_lens.mpAddress", "junk")
    assert bn_adapter.find_mp(bv) == 0x6000 and any("mpAddress" in text for _, text in bn.LOG)
    other = bn.BinaryView()
    other.define_user_symbol(bn.Symbol(bn.SymbolType.DataSymbol, 0x8000, "main_arena", raw_name="_main_arena_x"))
    assert bn_adapter.find_main_arena(other) == 0x8000
    assert bn_adapter.parse_address_text("0x7ffff7e19c80") == 0x7FFFF7E19C80
    assert bn_adapter.parse_address_text(" 4096 ") == 4096
    assert bn_adapter.parse_address_text("0x7fff_f7e1`9c80") == 0x7FFFF7E19C80
    for bad in ("", "   ", "zz", "-5", "0x", "0x1" + "0" * 17, None):
        assert bn_adapter.parse_address_text(bad) is None


def test_resolve_arena_address(settings_registered):
    bv = bn.BinaryView()
    bn.RESPONSES["address"] = [0x1234]
    assert bn_adapter.resolve_arena_address(bv) == 0x1234 and bn.PROMPTS[-1][0] == "address"
    assert "main_arena was not found" in bn.PROMPTS[-1][1]
    assert bn_adapter.resolve_arena_address(bv) is None  # cancelled prompt
    assert bn_adapter.resolve_arena_address(bv, prompt=False) is None
    bv.define_user_symbol(bn.Symbol(bn.SymbolType.DataSymbol, 0x7000, "main_arena"))
    assert bn_adapter.resolve_arena_address(bv) == 0x7000
    settings_registered.set_string("heap_lens.arenaAddress", "0x9000")
    assert bn_adapter.resolve_arena_address(bv) == 0x9000 and bn_adapter.arena_setting(bv) == 0x9000
    settings_registered.set_string("heap_lens.arenaAddress", "nonsense")
    assert bn_adapter.resolve_arena_address(bv) == 0x7000 and bn_adapter.arena_setting(bv) is None
    assert any("nonsense" in text for level, text in bn.LOG if level == "warn")


def test_arena_address_setting_is_never_global(settings_registered):
    schema = bn.Settings.schema["heap_lens.arenaAddress"]
    assert schema["ignore"] == ["SettingsUserScope"]
    assert bn.Settings.schema["heap_lens.mpAddress"]["ignore"] == ["SettingsUserScope"]


def test_looks_like_thread_heap(settings_registered):
    threads, bv = thread_view()
    assert bn_adapter.looks_like_thread_heap(bv, threads.heap_infos[0])
    first_chunk = threads.builders[0].first_chunk
    assert bn_adapter.looks_like_thread_heap(bv, first_chunk)  # the tcache chunk carries NON_MAIN_ARENA
    assert not bn_adapter.looks_like_thread_heap(bv, threads.main.base)
    assert not bn_adapter.looks_like_thread_heap(bv, 0x10)
    assert not bn_adapter.looks_like_thread_heap(bn.BinaryView(arch=bn.Architecture("z80", 2)), 0)


def test_read_chunk():
    scenario, bv = scenario_view()
    chunk = bn_adapter.read_chunk(bv, scenario["tcache"])
    assert chunk.addr == scenario["tcache"] and chunk.size == 0x290 and chunk.flags == {"PREV_INUSE"}
    with pytest.raises(ParseError):
        bn_adapter.read_chunk(bv, 0x10)
    big = standard_heap(HeapParams(ptrsize=4, endian="big", glibc_version=(2, 31)))
    _, big_view = scenario_view(big, arch=bn.Architecture("mips32", 4, bn.Endianness.BigEndian))
    assert bn_adapter.read_chunk(big_view, big["used1"]).size == big.builder.sizes[big["used1"]]


def test_inspect_chunk_at(settings_registered):
    scenario, bv = scenario_view(standard_heap(HeapParams(glibc_version=(2, 31))))
    view, params = bn_adapter.inspect_chunk_at(bv, scenario["t1"] + 16, user_pointer=True)
    assert view.chunk.addr == scenario["t1"] and params.ptrsize == 8
    assert view.tcache_key is None
    bv.store_metadata(bn_adapter.METADATA_REPORT, {"tcache_key": scenario.tcache_addr})
    view, _ = bn_adapter.inspect_chunk_at(bv, scenario["t1"])
    assert view.tcache_key == scenario.tcache_addr and view.key_matches is True
    with pytest.raises(ParseError):
        bn_adapter.inspect_chunk_at(bv, 0x10)


def test_tcache_from_selection(settings_registered):
    scenario, bv = scenario_view()
    assert bn_adapter.tcache_from_selection(bv, scenario.tcache_addr) == (scenario.tcache_addr, "")
    tcache, note = bn_adapter.tcache_from_selection(bv, scenario["tcache"])
    assert tcache == scenario.tcache_addr and "header of a chunk of size 0x290" in note
    assert bn_adapter.tcache_from_selection(bv, 0x10) == (0x10, "")


# --- analysis -----------------------------------------------------------------


def test_analyze_view_full_heap(settings_registered):
    scenario, bv = scenario_view()
    report = bn_adapter.analyze_view(bv, heap_start=scenario.base, arena_addr=scenario.arena.addr)
    assert report.issues == () and report.walk.status == "top"
    assert {walk.label for walk in report.bins} >= {"tcache[0]", "fastbin[0]", "unsorted"}


def test_analyze_view_uses_the_main_arena_symbol(settings_registered):
    scenario, bv = scenario_view()
    report = bn_adapter.analyze_view(bv, heap_start=scenario.base)
    assert report.arena_addr == scenario.arena.addr and report.arena_source == "main_arena"
    assert report.issues == ()


def test_analyze_view_arena_only_reads_referenced_memory(settings_registered):
    scenario, bv = scenario_view()
    report = bn_adapter.analyze_view(bv, arena_addr=scenario.arena.addr)
    assert report.walk is None and report.issues == ()
    assert any(start <= scenario.mapping + 0x1000 and scenario.mapping <= start + length
               for start, length in bv.reads)
    found = bn_adapter.analyze_view(bv, arena_addr=scenario.arena.addr, discover=True)
    assert found.heaps and found.heaps[0].start == scenario.base and found.issues == ()


def test_analyze_view_follows_links_into_any_segment(settings_registered):
    """Every readable segment can be reached: there is no cap on the segments a free list points into."""
    scenario = standard_heap()
    bv = bn.BinaryView()
    arena = scenario.arena
    targets = [0x10000000 + index * 0x100000 for index in range(20)]
    for target in targets:
        bv.add_segment(target, bytes(0x40))
    for index, target in enumerate(targets[:10]):
        arena = arena.with_fastbin(index, target)
    for index, target in enumerate(targets[10:], start=2):
        arena = arena.with_bin(index, target, target)
    page = arena.addr & ~0xFFF
    bv.add_segment(page, bytes(arena.addr - page) + encode_malloc_state(arena))
    report = bn_adapter.analyze_view(bv, arena_addr=arena.addr)
    read_targets = {start for start, _ in bv.reads if start in targets}
    assert read_targets == set(targets)
    assert report.arena is not None
    assert not any(issue.kind == "corrupted_fd" and "unreadable" in issue.detail for issue in report.issues
                   if issue.addr in targets[:10])


def test_analyze_view_tcache_only_and_errors(settings_registered):
    scenario, bv = scenario_view()
    report = bn_adapter.analyze_view(bv, tcache_addr=scenario.tcache_addr)
    assert [walk.label for walk in report.bins] == ["tcache[0]"]
    with pytest.raises(ParseError, match="not inside a readable segment"):
        bn_adapter.analyze_view(bv, heap_start=0x10)
    with pytest.raises(ParseError, match="not inside a readable segment"):
        bn_adapter.analyze_view(bv, tcache_addr=0x10)
    report = bn_adapter.analyze_view(bv, heap_start=scenario.base, arena_addr=0x20)
    assert "arena_unreadable" in {issue.kind for issue in report.issues}


def test_analyze_view_reports_planted_corruption(settings_registered):
    scenario = standard_heap()
    fast = scenario["fast"]
    scenario.heap.put(fast + 16, protect_ptr(fast + 16, fast))
    _, bv = scenario_view(scenario)
    report = bn_adapter.analyze_view(bv, heap_start=scenario.base, arena_addr=scenario.arena.addr)
    assert ("double_free", fast) in {(issue.kind, issue.addr) for issue in report.issues}


def test_analyze_view_respects_options_and_read_budget(settings_registered):
    scenario, bv = scenario_view()
    options = AnalysisOptions(max_chunks=2)
    report = bn_adapter.analyze_view(bv, heap_start=scenario.base, options=options)
    assert report.walk.status == "limit"
    tiny = bn_adapter.analyze_view(bv, heap_start=scenario.base, max_bytes=0x1000)
    # the first heap page uses up the budget: the arena cannot be read and the report says why
    assert "arena_unreadable" in {issue.kind for issue in tiny.issues}
    assert any("read budget of 0x1000 bytes" in note and "heap_lens.maxReadBytes" in note for note in tiny.notes)


def test_analyze_view_thread_heap_and_arenas(settings_registered):
    threads, bv = thread_view(thread_heaps(heaps=2))
    report = bn_adapter.analyze_view(bv, heap_start=threads.heap_infos[0])
    assert report.arena_kind == "thread" and len(report.heaps) == 2 and report.issues == ()
    arenas = bn_adapter.analyze_view_arenas(bv, threads.main.arena.addr)
    assert arenas.ring == (threads.main.arena.addr, threads.arena.addr) and arenas.error_count == 0
    with pytest.raises(ParseError):
        bn_adapter.analyze_view_arenas(bv, 0x10)


# --- writing ------------------------------------------------------------------


def test_annotate_and_clear_round_trip(settings_registered):
    scenario, bv = scenario_view()
    bv.set_comment_at(scenario["used1"], "user note")
    report = bn_adapter.analyze_view(bv, heap_start=scenario.base, arena_addr=scenario.arena.addr)
    result = bn_adapter.annotate(bv, report)
    count = result.annotated
    assert int(result) == count == len(bv.address_comments) and bv.undo_log == ["begin", "commit"]
    assert result.removed == 0 and result.tagged == 0  # a clean heap has no issues to tag
    used = bv.get_comment_at(scenario["used1"])
    assert used.startswith("user note\n[heap-lens] chunk size=0x30 flags=PREV_INUSE state=in use")
    assert bv.get_comment_at(scenario["fast"]).startswith(
        "[heap-lens] chunk size=0x20 flags=PREV_INUSE state=free (fastbin[0])")
    stored = bv.query_metadata(bn_adapter.METADATA_ANNOTATED)
    assert set(stored) == {"version", "addresses"} and stored["version"] == bn_adapter.STATE_VERSION
    annotated = stored["addresses"]
    assert annotated == sorted(annotated) and scenario["fast"] in annotated
    again = bn_adapter.annotate(bv, report)
    assert again.annotated == count and bv.get_comment_at(scenario["used1"]).count("[heap-lens]") == 1
    removed = bn_adapter.clear_annotations(bv)
    assert removed.comments == count and removed.tags == 0 and removed.types == 0
    assert bv.address_comments == {scenario["used1"]: "user note"}
    with pytest.raises(KeyError):
        bv.query_metadata(bn_adapter.METADATA_ANNOTATED)
    assert bn_adapter.clear_annotations(bv).comments == 0


def test_annotate_removes_stale_comments_and_tags_issues(settings_registered):
    scenario = standard_heap()
    fast = scenario["fast"]
    scenario.heap.put(fast + 16, protect_ptr(fast + 16, fast))
    _, bv = scenario_view(scenario)
    bad = bn_adapter.analyze_view(bv, heap_start=scenario.base, arena_addr=scenario.arena.addr)
    first = bn_adapter.annotate(bv, bad)
    assert first.tagged >= 1 and fast in bv.tagged_addresses
    assert bv.get_tag_type(bn_adapter.TAG_TYPE).icon == bn_adapter.TAG_ICON
    assert "double_free" in bv.get_tags_at(fast)[0].data
    bv.set_comment_at(0x4242, "[heap-lens] stale line from an old run\nmine")
    stored = bv.query_metadata(bn_adapter.METADATA_ANNOTATED)
    bv.store_metadata(bn_adapter.METADATA_ANNOTATED, dict(stored, addresses=stored["addresses"] + [0x4242]))
    # the same view after the corruption is gone: comments and tags follow the new result
    clean_scenario, clean_view = scenario_view()
    clean = bn_adapter.analyze_view(clean_view, heap_start=clean_scenario.base, arena_addr=clean_scenario.arena.addr)
    second = bn_adapter.annotate(bv, clean, max_comments=3)
    assert second.removed >= 1 and bv.get_comment_at(0x4242) == "mine"
    assert bv.tagged_addresses == [] and second.tagged == 0
    assert len([addr for addr, text in bv.address_comments.items() if "[heap-lens]" in text]) == 3


def test_annotate_without_tags_and_tag_failures(settings_registered):
    scenario = standard_heap()
    scenario.heap.put(scenario["fast"] + 16, protect_ptr(scenario["fast"] + 16, scenario["fast"]))
    _, bv = scenario_view(scenario)
    report = bn_adapter.analyze_view(bv, heap_start=scenario.base, arena_addr=scenario.arena.addr)
    assert bn_adapter.annotate(bv, report, tags=False).tagged == 0 and bv.tagged_addresses == []

    class NoTags(bn.BinaryView):
        def create_tag_type(self, name, icon):
            raise RuntimeError("tags unavailable")

    _, broken = scenario_view(scenario)
    broken.__class__ = NoTags
    result = bn_adapter.annotate(broken, report)
    assert result.tagged == 0 and result.annotated > 0
    assert any("could not add issue tags" in text for level, text in bn.LOG if level == "warn")


def test_annotate_respects_limit_and_empty_reports(settings_registered):
    scenario, bv = scenario_view()
    report = bn_adapter.analyze_view(bv, heap_start=scenario.base, arena_addr=scenario.arena.addr)
    assert bn_adapter.annotate(bv, report, max_comments=3).annotated == 3 and len(bv.address_comments) == 3
    fresh = scenario_view()[1]
    assert bn_adapter.annotate(fresh, report, max_comments=0).annotated == 0
    with pytest.raises(KeyError):
        fresh.query_metadata(bn_adapter.METADATA_ANNOTATED)


def test_issue_tags_stay_within_the_comment_budget(settings_registered):
    from dataclasses import replace

    scenario, bv = scenario_view()
    report = bn_adapter.analyze_view(bv, heap_start=scenario.base, arena_addr=scenario.arena.addr)
    planted = [scenario["used1"], scenario["fast"], scenario["used2"]]
    report = replace(report, issues=tuple(Issue("double_free", addr, f"planted at {addr:#x}") for addr in planted))
    result = bn_adapter.annotate(bv, report, max_comments=2)
    assert result.annotated == 2 and result.tagged == 2 and len(bv.tagged_addresses) == 2
    assert bv.tagged_addresses == sorted(planted[:2])  # the issue addresses come first in the budget
    assert bv.query_metadata(bn_adapter.METADATA_TAGGED) == {"version": 1, "addresses": sorted(planted[:2])}


def test_annotate_arena_sets(settings_registered):
    threads, bv = thread_view()
    arenas = bn_adapter.analyze_view_arenas(bv, threads.main.arena.addr)
    result = bn_adapter.annotate(bv, arenas)
    assert result.annotated > 0
    assert any("heap_info (arena" in text for text in bv.address_comments.values())


def test_annotation_metadata_is_sanitised(settings_registered):
    scenario, bv = scenario_view()
    bv.store_metadata(bn_adapter.METADATA_ANNOTATED, "not a list")
    assert bn_adapter.clear_annotations(bv).comments == 0
    bv.store_metadata(bn_adapter.METADATA_ANNOTATED, [True, 2.5, "x", 0x10])  # the plain list of release 1.0.0
    bv.set_comment_at(0x10, "[heap-lens] stale\nkeep")
    assert bn_adapter.clear_annotations(bv).comments == 1 and bv.get_comment_at(0x10) == "keep"
    for broken in ({"version": "1", "addresses": [0x10]}, {"version": 0, "addresses": [0x10]},
                   {"version": 1, "addresses": "x"}, {"addresses": [0x10]}):
        bv.store_metadata(bn_adapter.METADATA_ANNOTATED, broken)
        assert bn_adapter._stored_addresses(bv, bn_adapter.METADATA_ANNOTATED) == [], broken
    bv.store_metadata(bn_adapter.METADATA_ANNOTATED, {"version": 1, "addresses": [0x10, True, "x"]})
    assert bn_adapter._stored_addresses(bv, bn_adapter.METADATA_ANNOTATED) == [0x10]


def test_annotation_state_of_a_newer_version_is_ignored(settings_registered):
    _, bv = scenario_view()
    bv.store_metadata(bn_adapter.METADATA_TAGGED, {"version": 2, "addresses": [0x10], "more": True})
    assert bn_adapter._stored_addresses(bv, bn_adapter.METADATA_TAGGED) == []
    assert any(level == "warn" and "newer Heap Lens (version 2)" in text for level, text in bn.LOG)
    bv.store_metadata(bn_adapter.METADATA_TYPEDEFS, {"version": 2, "types": {"heap_info": "struct heap_info {};"}})
    assert bn_adapter._recorded_types(bv) == {}


def test_undo_group_without_transactions(settings_registered):
    class Plain:
        def __init__(self, view):
            self.view = view

        def __getattr__(self, name):
            if name in ("undoable_transaction", "remove_user_data_tags_of_type"):
                raise AttributeError(name)
            return getattr(self.view, name)

    scenario, bv = scenario_view()
    report = bn_adapter.analyze_view(bv, heap_start=scenario.base, arena_addr=scenario.arena.addr)
    assert bn_adapter.annotate(Plain(bv), report).annotated > 0 and bv.undo_log == []
    bn_adapter._remove_tags(Plain(bv), 0x10)  # no tag API: nothing to do


def test_apply_types_and_clear(settings_registered):
    threads, bv = thread_view()
    report = bn_adapter.analyze_view(bv, heap_start=threads.heap_infos[0])
    defined = bn_adapter.apply_types(bv, report)
    assert defined == 3  # malloc_state, tcache_perthread_struct and heap_info of the thread arena
    assert str(bv.get_data_var_at(threads.arena.addr).type) == "struct malloc_state"
    assert str(bv.get_data_var_at(threads.heap_infos[0]).type) == "struct heap_info"
    assert bv.get_type_by_name("malloc_chunk") is not None
    stored = bv.query_metadata(bn_adapter.METADATA_TYPED)
    assert stored == {"version": 1, "addresses": sorted([threads.arena.addr, threads.heap_infos[0], report.tcache.addr])}
    bv.define_user_data_var(0x5000, "int32_t")
    bv.store_metadata(bn_adapter.METADATA_TYPED, dict(stored, addresses=stored["addresses"] + [0x5000, 0x6000]))
    cleared = bn_adapter.clear_annotations(bv)
    assert cleared.types == 3 and bv.get_data_var_at(0x5000) is not None  # not ours: kept
    assert bv.get_data_var_at(threads.arena.addr) is None


def test_apply_types_reuses_existing_types_and_survives_failures(settings_registered):
    scenario, bv = scenario_view()
    report = bn_adapter.analyze_view(bv, heap_start=scenario.base, arena_addr=scenario.arena.addr)
    marker = bn.Type("struct malloc_state /* from DWARF */")
    bv.define_user_type("malloc_state", marker)
    bv.data_var_failures[scenario.tcache_addr] = RuntimeError("no platform")
    assert bn_adapter.apply_types(bv, report) == 1
    assert bv.get_type_by_name("malloc_state") is marker
    assert any("could not apply struct tcache_perthread_struct" in text for _, text in bn.LOG)
    bv.parse_failure = SyntaxError("bad source")
    assert bn_adapter.apply_types(bv, report) == 0
    assert any("could not parse" in text for _, text in bn.LOG)
    empty = bn_adapter.analyze_view(bv, heap_start=scenario.base, options=AnalysisOptions(max_chunks=1),
                                    main_arena=0x10)
    assert bn_adapter.apply_types(bv, empty) == 0 or empty.tcache is not None


def test_apply_types_names_num_slots_of_a_glibc_2_42_tcache(settings_registered):
    scenario = standard_heap(HeapParams(glibc_version=(2, 42)))
    _, bv = scenario_view(scenario)
    report = bn_adapter.analyze_view(bv, heap_start=scenario.base, arena_addr=scenario.arena.addr,
                                     options=AnalysisOptions(glibc_version=(2, 42)))
    assert report.tcache is not None and report.tcache.slots
    sources = []
    parse = bv.parse_types_from_string

    def recording(text, *args, **kwargs):
        sources.append(text)
        return parse(text, *args, **kwargs)

    bv.parse_types_from_string = recording
    assert bn_adapter.apply_types(bv, report) > 0
    assert "uint16_t num_slots[76];" in sources[0] and "counts[" not in sources[0]


def test_apply_types_redefines_only_its_own_types(settings_registered):
    old = standard_heap(HeapParams(glibc_version=(2, 27)))
    old_report = analyze_heap(old.memory(), old.base, arena_addr=old.arena.addr,
                              options=AnalysisOptions(glibc_version=(2, 27)))
    new, bv = scenario_view()  # glibc 2.35
    new_report = analyze_heap(new.memory(), new.base, arena_addr=new.arena.addr)
    user_type = bn.Type("struct malloc_state /* from DWARF */")
    bv.define_user_type("malloc_state", user_type)
    assert bn_adapter.apply_types(bv, old_report) > 0
    first = bv.get_type_by_name("tcache_perthread_struct")
    stored = bv.query_metadata(bn_adapter.METADATA_TYPEDEFS)
    assert stored["version"] == bn_adapter.STATE_VERSION
    recorded = stored["types"]
    assert "uint8_t counts[64];" in recorded["tcache_perthread_struct"] and "malloc_state" not in recorded
    assert bn_adapter.apply_types(bv, new_report) > 0  # the version changed: Heap Lens' own type is redefined
    assert bv.get_type_by_name("tcache_perthread_struct") is not first
    recorded = bv.query_metadata(bn_adapter.METADATA_TYPEDEFS)["types"]
    assert "uint16_t counts[64];" in recorded["tcache_perthread_struct"]
    assert bv.get_type_by_name("malloc_state") is user_type  # never replaced
    unchanged = bv.get_type_by_name("malloc_chunk")
    bn_adapter.apply_types(bv, new_report)
    assert bv.get_type_by_name("malloc_chunk") is unchanged  # same layout: left as it is
    cleared = bn_adapter.clear_annotations(bv)
    assert cleared.type_names == len(recorded) and bv.get_type_by_name("tcache_perthread_struct") is None
    assert bv.get_type_by_name("malloc_state") is user_type
    with pytest.raises(KeyError):
        bv.query_metadata(bn_adapter.METADATA_TYPEDEFS)


def test_corrupt_stored_metadata_is_ignored(settings_registered):
    class Corrupt(bn.BinaryView):
        def query_metadata(self, key):
            raise RecursionError("maximum recursion depth exceeded while converting the metadata")

    bv = Corrupt()
    assert bn_adapter.load_report(bv) is None and bn_adapter.load_inspection(bv) is None
    assert bn_adapter._stored_addresses(bv, bn_adapter.METADATA_ANNOTATED) == []
    assert bn_adapter.clear_annotations(bv) == bn_adapter.ClearResult(0, 0, 0, 0)
    assert bn_adapter.has_heap_wide_report(bv) is False and bn_adapter.stored_layout(bv, 8, "little") is None
    assert any(level == "warn" and "ignoring unreadable heap_lens.report metadata" in text for level, text in bn.LOG)


def test_reports_in_another_format_are_not_used(settings_registered):
    bv = bn.BinaryView()
    bv.store_metadata(bn_adapter.METADATA_REPORT, {"format": 3, "glibc": "2.35", "malloc_alignment": 16})
    assert bn_adapter.load_report(bv) is None and bn_adapter.stored_layout(bv, 8, "little") is None
    assert any(level == "warn" and "newer Heap Lens (format 3)" in text for level, text in bn.LOG)
    bv.store_metadata(bn_adapter.METADATA_REPORT, {"format": 2, "glibc": "2.35", "malloc_alignment": 16})
    assert bn_adapter.load_report(bv)["glibc"] == "2.35" and bn_adapter.stored_layout(bv, 8, "little") is not None
    bv.store_metadata(bn_adapter.METADATA_INSPECTION, {"format": 1, "tcache_key": 5})
    assert bn_adapter.load_inspection(bv) is None


def test_write_json_builds_the_text_before_opening_the_file(tmp_path):
    data = {"items": list(range(5000))}
    target = tmp_path / "report.json"
    with pytest.raises(AnalysisCancelled):
        bn_adapter.write_json(str(target), data, cancelled=lambda: True)
    assert not target.exists()  # cancelled while building the text: no file at all
    bn_adapter.write_json(str(target), data, cancelled=lambda: False)
    assert target.read_text(encoding="utf-8") == json.dumps(data, indent=1, sort_keys=True) + "\n"


def test_store_load_and_show_report(settings_registered, tmp_path):
    scenario, bv = scenario_view()
    assert bn_adapter.load_report(bv) is None
    report = bn_adapter.analyze_view(bv, heap_start=scenario.base, arena_addr=scenario.arena.addr)
    bn_adapter.store_report(bv, report)
    stored = bv.query_metadata(bn_adapter.METADATA_REPORT)
    assert stored["heap_start"] == scenario.base and stored["error_count"] == 0
    assert bn_adapter.load_report(bv) == stored and stored["tcache_key"] > 0
    bv.store_metadata(bn_adapter.METADATA_REPORT, [1, 2])
    assert bn_adapter.load_report(bv) is None
    bn_adapter.show_report(bv, "title", "# md")
    assert bv.reports == [("title", "# md", "# md")]
    path = tmp_path / "report.json"
    bn_adapter.write_json(str(path), stored)
    assert json.loads(path.read_text(encoding="utf-8"))["heap_start"] == scenario.base

    class Headless:
        pass

    bn_adapter.show_report(Headless(), "t", "body", "plain")
    assert bn.REPORTS == [("t", "body", "plain")]


def test_result_to_dict_for_arena_sets(settings_registered):
    threads, bv = thread_view()
    arenas = bn_adapter.analyze_view_arenas(bv, threads.main.arena.addr)
    data = bn_adapter.result_to_dict(arenas)
    assert data["kind"] == "arenas" and len(data["arenas"]) == 2 and "tcache_key" in data
    bn_adapter.store_report(bv, arenas)
    assert bn_adapter.load_report(bv)["ring"] == [threads.main.arena.addr, threads.arena.addr]


def test_find_arena_for_heap(settings_registered):
    scenario, bv = scenario_view(symbol=False)
    found = bn_adapter.find_arena_for_heap(bv, scenario.base)
    assert found is not None and found[0] == scenario.arena.addr
    assert "top field points at this heap's top chunk" in found[1] and "glibc 2.35 layout" in found[1]
    i386 = standard_heap(HeapParams(ptrsize=4, glibc_version=(2, 35), malloc_alignment=16))
    _, small = scenario_view(i386, symbol=False, arch=bn.Architecture("x86", 4))
    assert bn_adapter.find_arena_for_heap(small, i386.mapping)[0] == i386.arena.addr  # page-aligned start
    heap_only = bn.BinaryView(arch=bn.Architecture("x86_64", 8))
    heap_only.add_segment(scenario.mapping, scenario.heap.to_bytes())
    assert bn_adapter.find_arena_for_heap(heap_only, scenario.base) is None  # nothing stores the top pointer
    assert bn_adapter.find_arena_for_heap(bv, scenario.base + 8) is None  # not a chunk chain to the end
    assert bn_adapter.find_arena_for_heap(bn.BinaryView(arch=bn.Architecture("z80", 2)), 0) is None


def test_find_arena_for_heap_is_bounded(settings_registered, monkeypatch):
    scenario, bv = scenario_view(symbol=False)
    monkeypatch.setattr(bn_adapter, "DISCOVERY_MAX_CHUNKS", 3)  # the walk cannot reach the top chunk
    assert bn_adapter.find_arena_for_heap(bv, scenario.base) is None


# --- what release 1.0.0 stored under "heaplens.*" ------------------------------------------------


def test_legacy_key():
    assert bn_adapter.legacy_key("heap_lens.report") == "heaplens.report"
    assert bn_adapter.legacy_key("heap_lens.maxChunks") == "heaplens.maxChunks"
    assert bn_adapter.legacy_key("other.key") == "other.key" and bn_adapter.legacy_key("heap_lens") == "heap_lens"


def test_view_metadata_of_release_1_0_0_is_read_and_moved(settings_registered):
    scenario, bv = scenario_view()
    report = bn_adapter.result_to_dict(bn_adapter.analyze_view(bv, heap_start=scenario.base,
                                                               arena_addr=scenario.arena.addr))
    bv.store_metadata("heaplens.report", report)
    bv.store_metadata("heaplens.inspection", {"format": 2, "tcache_key": 7})
    bv.store_metadata("heaplens.tagged", [scenario["fast"]])
    bv.store_metadata("heaplens.typed", [scenario.arena.addr])
    bv.store_metadata("heaplens.typedefs", {"heap_info": "struct heap_info {};"})
    # before the move, the old keys are read in place
    assert bn_adapter.load_report(bv) == report and bn_adapter.load_inspection(bv)["tcache_key"] == 7
    assert bn_adapter._stored_addresses(bv, bn_adapter.METADATA_TAGGED) == [scenario["fast"]]
    assert bn_adapter._recorded_types(bv) == {"heap_info": "struct heap_info {};"}
    moved = bn_adapter.migrate_view_state(bv)
    assert moved == [bn_adapter.METADATA_REPORT, bn_adapter.METADATA_INSPECTION, bn_adapter.METADATA_TAGGED,
                     bn_adapter.METADATA_TYPED, bn_adapter.METADATA_TYPEDEFS]
    assert not any(key.startswith("heaplens.") for key in bv.metadata)
    assert bv.query_metadata(bn_adapter.METADATA_TAGGED) == {"version": 1, "addresses": [scenario["fast"]]}
    assert bv.query_metadata(bn_adapter.METADATA_TYPEDEFS) == {"version": 1,
                                                               "types": {"heap_info": "struct heap_info {};"}}
    assert bn_adapter.load_report(bv) == report
    assert any("kept 5 item(s) of view metadata stored by an older version" in text for _, text in bn.LOG)
    assert bn_adapter.migrate_view_state(bv) == []  # once per view and session
    bv.store_metadata("heaplens.annotated", [1])  # written later by an older release: no longer looked at
    assert bn_adapter._stored_addresses(bv, bn_adapter.METADATA_ANNOTATED) == []
    cleared = bn_adapter.clear_annotations(bv)
    assert cleared.tags == 1 and cleared.type_names == 1 and "heaplens.annotated" not in bv.metadata


def test_moving_view_metadata_keeps_the_current_key_and_survives_bad_values(settings_registered):
    _, bv = scenario_view()
    bv.store_metadata("heaplens.report", {"format": 2, "glibc": "2.27"})
    bv.store_metadata(bn_adapter.METADATA_REPORT, {"format": 2, "glibc": "2.35"})
    bv.store_metadata("heaplens.annotated", "not a list")  # moved as it is; readers ignore it
    assert bn_adapter.migrate_view_state(bv) == [bn_adapter.METADATA_ANNOTATED]
    assert bn_adapter.load_report(bv)["glibc"] == "2.35" and "heaplens.report" in bv.metadata
    assert bn_adapter._stored_addresses(bv, bn_adapter.METADATA_ANNOTATED) == []

    class Corrupt(bn.BinaryView):
        def query_metadata(self, key):
            if key.startswith("heaplens."):
                raise RecursionError("too deep")
            return super().query_metadata(key)

    broken = Corrupt()
    broken.store_metadata("heaplens.tagged", [1])
    assert bn_adapter.migrate_view_state(broken) == []
    assert any("could not read the heaplens.tagged metadata" in text for _, text in bn.LOG)

    class Unreadable(bn.BinaryView):
        def query_metadata(self, key):
            if key.startswith("heap_lens."):
                raise RecursionError("too deep")
            return super().query_metadata(key)

    stuck = Unreadable()
    stuck.store_metadata("heaplens.tagged", [1])
    assert bn_adapter.migrate_view_state(stuck) == [] and "heaplens.tagged" in stuck.metadata

    class Unwritable(bn.BinaryView):
        def store_metadata(self, key, md, flags=None, isAuto=None):
            if key.startswith("heap_lens."):
                raise ValueError("read-only database")
            return super().store_metadata(key, md, flags, isAuto)

        def remove_metadata(self, key):
            raise RuntimeError("read-only database")

    frozen = Unwritable()
    frozen.store_metadata("heaplens.tagged", [1])
    assert bn_adapter.migrate_view_state(frozen) == [] and "heaplens.tagged" in frozen.metadata
    assert any("could not move the heaplens.tagged metadata" in text for _, text in bn.LOG)
    bn_adapter._remove(frozen, bn_adapter.METADATA_TAGGED)  # a failing removal is only logged
    assert any("could not remove the heap_lens.tagged metadata" in text for _, text in bn.LOG)

    class NoSession:
        file = None

        def __init__(self):
            self.data = {"heaplens.tagged": [3]}

        def query_metadata(self, key):
            return self.data[key]

        def store_metadata(self, key, md):
            self.data[key] = md

        def remove_metadata(self, key):
            self.data.pop(key, None)

    plain = NoSession()
    assert bn_adapter.migrate_view_state(plain) == [bn_adapter.METADATA_TAGGED]
    plain.data["heaplens.typed"] = [4]  # without a session nothing is cached: looked at again
    assert bn_adapter._stored_addresses(plain, bn_adapter.METADATA_TYPED) == [4]
    assert bn_adapter.migrate_view_state(plain) == [bn_adapter.METADATA_TYPED]


def test_migration_cache_is_bounded(settings_registered):
    views = [bn.BinaryView() for _ in range(bn_adapter.MIGRATION_CACHE_LIMIT + 3)]
    for view in views:
        bn_adapter.migrate_view_state(view)
    assert len(bn_adapter._MIGRATED) <= bn_adapter.MIGRATION_CACHE_LIMIT


def test_settings_migration_edges(settings_registered):
    with pytest.raises(ParseError, match="unknown settings scope"):
        bn_adapter.migrate_settings([], "SettingsDefaultScope")

    class Unreadable:
        def serialize_settings(self, resource=None, scope=None):
            raise RuntimeError("no settings file")

    assert bn_adapter.migrate_settings([("heap_lens.annotate", {"type": "boolean"})], "SettingsUserScope",
                                       settings=Unreadable()) == []

    class Nested:
        written = []

        def serialize_settings(self, resource=None, scope=None):
            return json.dumps({"heaplens": {"maxComments": 12.0, "pageSize": float("nan"), "annotate": True}})

        def set_integer(self, key, value, resource=None, scope=None):
            Nested.written.append((key, value))
            return True

        def set_bool(self, key, value, resource=None, scope=None):
            raise RuntimeError("not writable")

    definitions = [("heap_lens.maxComments", {"type": "number", "minValue": 0, "maxValue": 100}),
                   ("heap_lens.pageSize", {"type": "number"}),
                   ("heap_lens.annotate", {"type": "boolean"}),
                   ("heap_lens.arenaAddress", {"type": "string", "ignore": ["SettingsUserScope"]})]
    assert bn_adapter.migrate_settings(definitions, "SettingsUserScope", settings=Nested()) == [
        "heap_lens.maxComments"]
    assert Nested.written == [("heap_lens.maxComments", 12)]
    assert bn_adapter._carried_value({"type": "array"}, [1]) is None
    assert bn_adapter._carried_value({"type": "string", "enum": ["a"]}, "a") == "a"
    assert bn_adapter._carried_value({"type": "number"}, True) is None

    class NotADocument:
        def serialize_settings(self, resource=None, scope=None):
            return "[1, 2]"

    assert bn_adapter._scope_values(NotADocument(), None) == {}


def test_reports_of_release_1_0_0_name_the_version_setting_the_old_way(settings_registered):
    bv = bn.BinaryView(arch=bn.Architecture("x86_64", 8))
    bv.store_metadata(bn_adapter.METADATA_REPORT, {
        "glibc": "2.27", "malloc_alignment": 16, "glibc_source": "setting heaplens.glibcVersion",
        "requested_glibc": "2.27", "requested_glibc_source": "setting heaplens.glibcVersion"})
    settings_registered.set_string("heap_lens.glibcVersion", "2.27")
    layout = bn_adapter.stored_layout(bv, 8, "little")
    assert layout.source == bn_adapter.SETTING_VERSION_SOURCE
    assert layout.requested == ((2, 27), bn_adapter.SETTING_VERSION_SOURCE)
    opts = bn_adapter.options_from_settings(bv, detect=False)
    assert bn_adapter.setting_changed_since(opts, layout) is False  # the same setting, not changed since


def test_clear_annotations_keeps_types_heap_lens_never_defines(settings_registered):
    # A crafted or stale typedefs record must not make Clear Annotations delete the user's own types.
    bv = bn.BinaryView()
    user_type = bn.Type("struct MyProtocolHeader")
    bv.define_user_type("MyProtocolHeader", user_type)
    bv.store_metadata(bn_adapter.METADATA_TYPEDEFS, {"version": bn_adapter.STATE_VERSION,
                                                     "types": {"MyProtocolHeader": "x", "malloc_chunk": "x"}})
    cleared = bn_adapter.clear_annotations(bv)
    assert bv.get_type_by_name("MyProtocolHeader") is user_type and cleared.type_names == 1


def test_stored_address_lists_are_capped_and_clear_polls_cancellation(settings_registered, monkeypatch):
    monkeypatch.setattr(bn_adapter, "STORED_ADDRESS_LIMIT", 100)
    monkeypatch.setattr(bn_adapter, "CANCEL_POLL", 16)
    bv = bn.BinaryView()
    bv.store_metadata(bn_adapter.METADATA_ANNOTATED, {"version": bn_adapter.STATE_VERSION,
                                                      "addresses": list(range(0, 8 * 1000, 8))})
    assert bn_adapter._annotated_addresses(bv) == list(range(0, 800, 8))
    assert any(level == "warn" and "more than 100 addresses" in text for level, text in bn.LOG)
    polls = []

    def check_cancel(stage):
        polls.append(stage)
        if len(polls) == 3:
            raise AnalysisCancelled("cancelled")

    with pytest.raises(AnalysisCancelled):
        bn_adapter.clear_annotations(bv, check_cancel)
    assert polls == ["removing the comments"] * 3
    assert bn_adapter.clear_annotations(bv).comments == 0


def test_trim_oldest_tolerates_entries_removed_by_another_thread():
    class Racing(dict):
        """Another thread removes the oldest key between ``iter()`` and ``pop()``."""

        def __iter__(self):
            keys = list(super().__iter__())
            super().pop(keys[0], None)
            return iter(keys)

    store = Racing((key, key) for key in range(12))
    bn_adapter.trim_oldest(store, 8)
    assert len(store) <= 8 and 11 in store
    bn_adapter.trim_oldest({}, 0)


# --- bounded view searches and cancellable annotation ----------------------------------


def test_view_search_runs_in_bounded_windows(settings_registered, monkeypatch):
    monkeypatch.setattr(bn_adapter, "HIT_WINDOW", 0x100)
    marker = b"HLMARK01"
    data = bytearray(0x1000)
    # one hit at the very start, one across each of two window boundaries, one at the very end
    spots = [0x0, 0x100 - 3, 0x300 - 7, 0x1000 - len(marker)]
    for spot in spots:
        data[spot:spot + len(marker)] = marker
    bv = bn.BinaryView(bytes(data), start=0x4000)
    assert list(bn_adapter._hits(bv, marker, limit=32)) == [0x4000 + spot for spot in spots]
    # every C-level search covers at most one window plus the marker overlap
    assert bv.searches and all(end - start <= 0x100 + len(marker) - 1 for start, end in bv.searches)
    assert len(bv.searches) == 0x1000 // 0x100
    assert list(bn_adapter._hits(bv, marker, limit=2)) == [0x4000, 0x40FD]
    skipped = list(bn_adapter._hits(bv, marker, limit=32, skip=(0x4000 + 0x100 - 3, 0x4000 + 0x400)))
    assert skipped == [0x4000, 0x4000 + 0x1000 - len(marker)]
    # gaps between segments are never searched
    sparse = bn.BinaryView()
    sparse.add_segment(0x10000, bytes(0x80) + marker + bytes(0x10))
    sparse.add_segment(0x7FFF0000, marker + bytes(0x40))
    assert list(bn_adapter._hits(sparse, marker)) == [0x10080, 0x7FFF0000]
    assert all(0x10000 <= start and end <= 0x10098 or 0x7FFF0000 <= start for start, end in sparse.searches)


def test_view_search_polls_cancel_between_windows(settings_registered, monkeypatch):
    monkeypatch.setattr(bn_adapter, "HIT_WINDOW", 0x100)
    bv = bn.BinaryView(bytes(0x10000), start=0)
    stages = []

    def progress(stage):
        stages.append(stage)
        return len(stages) < 4

    with pytest.raises(AnalysisCancelled):
        list(bn_adapter._hits(bv, b"absent marker", progress=progress, stage="looking"))
    assert len(stages) == 4 and len(bv.searches) == 3 and stages[0].startswith("looking")
    banner = b"GNU C Library (GNU libc) stable release version 2.31.\n"
    view = bn.BinaryView(bytes(0x1000) + banner, start=0)
    with pytest.raises(AnalysisCancelled):
        bn_adapter.detect_glibc_version(view, progress=lambda stage: False)
    seen = []
    assert bn_adapter.detect_glibc_version(view, progress=lambda stage: seen.append(stage) or True)[0] == (2, 31)
    assert seen and all("libc banner" in stage for stage in seen)
    options = bn_adapter.options_from_settings(view, progress=lambda stage: True)
    assert options.glibc_version == (2, 31) and options.trust_version
    with pytest.raises(AnalysisCancelled):
        bn_adapter.options_from_settings(view, progress=lambda stage: False)


def test_view_search_survives_a_failing_windowed_search(settings_registered):
    class Broken(bn.BinaryView):
        def find_all_data(self, start, end, data, flags=None, progress_func=None, match_callback=None):
            raise RuntimeError("search failed")

    assert list(bn_adapter._hits(Broken(b"GNU C Library", start=0), b"GNU")) == []


def test_annotate_polls_cancel_and_reverts(settings_registered, monkeypatch):
    monkeypatch.setattr(bn_adapter, "CANCEL_POLL", 2)
    scenario, bv = scenario_view()
    report = bn_adapter.analyze_view(bv, heap_start=scenario.base)
    assert len(report.chunks) > 6
    polls = []

    def check_cancel(stage):
        polls.append(stage)
        if len(polls) == 3:
            raise AnalysisCancelled("cancelled")

    with pytest.raises(AnalysisCancelled):
        bn_adapter.annotate(bv, report, check_cancel=check_cancel)
    assert polls[0].startswith("writing comments (0 of") and polls[2].startswith("writing comments (4 of")
    assert bv.undo_log[-1] == "revert"
    assert bn_adapter.METADATA_ANNOTATED not in bv.metadata  # the annotation record is left as it was
    done = bn_adapter.annotate(bv, report, check_cancel=lambda stage: None)
    assert done.annotated > 0 and bv.undo_log[-1] == "commit"
