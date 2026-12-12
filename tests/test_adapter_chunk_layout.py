"""The chunk view's layout (version, alignment, safe-linking), partial results and the arena search.

The synthetic process images of ``scene_heaps.py`` are loaded into the fake
Binary Ninja view, with their version string, so the chunk view is checked
against heaps of every supported layout.
"""

from __future__ import annotations

import binaryninja as bn
import pytest

from heap_lens import bn_adapter
from heap_lens.core.analysis import analyze_heap
from heap_lens.core.errors import AnalysisCancelled
from heap_lens.core.params import HeapParams

from synthetic_heap import standard_heap
from test_scene_heaps import SCENES, alignment_of, endian_of, label, load, version_of

ARCH_NAMES = {"x86_64": "x86_64", "x86": "x86", "aarch64": "aarch64", "armv7": "armv7", "s390x": "s390x"}


@pytest.fixture(autouse=True)
def _forget_detections():
    bn_adapter._DETECTED.clear()
    yield
    bn_adapter._DETECTED.clear()


def fixture_view(scene_id):
    fixture, regions = load(scene_id)
    endian = bn.Endianness.BigEndian if endian_of(fixture) == "big" else bn.Endianness.LittleEndian
    bv = bn.BinaryView(arch=bn.Architecture(ARCH_NAMES[fixture["arch"]], fixture["ptrsize"], endian))
    for start, data in regions:
        bv.add_segment(start, data)
    for name, addr in fixture["symbols"].items():
        if addr is not None:
            bv.define_user_symbol(bn.Symbol(bn.SymbolType.DataSymbol, addr, name))
    return fixture, bv


def used_pointers(fixture):
    return [ptr for name, ptr in fixture["labels"] if name in ("first_used", "last_used")]


def check_layout(fixture, view, params):
    version = version_of(fixture)
    assert params.glibc_version == version and params.malloc_alignment == alignment_of(fixture)
    assert not any("aligned" in warning for warning in view.warnings), view.warnings
    labels = [label for label, _ in view.bins]
    if version < (2, 26):
        assert not any(label.startswith("tcache") for label in labels)
    if version >= (2, 43):
        assert not any(label.startswith("fastbin") for label in labels)
    assert view.safe_linking == (version >= (2, 32))
    if version < (2, 32):
        assert view.fd_revealed is None


@pytest.mark.parametrize("scene_id", SCENES)
def test_chunk_view_without_a_stored_analysis_uses_the_libc_banner(settings_registered, scene_id):
    fixture, bv = fixture_view(scene_id)
    for pointer in used_pointers(fixture):
        view, params = bn_adapter.inspect_chunk_at(bv, pointer, user_pointer=True)
        check_layout(fixture, view, params)
        assert "libc banner" in view.layout_source and "no analysis is stored" in view.layout_source


@pytest.mark.parametrize("name", ["2.23-i386", "2.27-x86_64", "2.43-x86_64-threads", "2.43-i386", "2.35-s390x"])
def test_chunk_view_reuses_the_stored_analysis(settings_registered, name):
    scene_id = next(scene_id for scene_id in SCENES if name in scene_id)
    fixture, bv = fixture_view(scene_id)
    report = bn_adapter.analyze_view(bv, heap_start=fixture["heap"][0])
    bn_adapter.store_report(bv, report)
    searched = []
    bv.find_next_data = lambda start, data, flags=None: searched.append(data)  # no banner search now
    opts, source = bn_adapter.chunk_view_options(bv)
    assert opts.tcache_bins == (report.tcache.nbins if report.tcache is not None else None)
    for pointer in used_pointers(fixture):
        view, params = bn_adapter.inspect_chunk_at(bv, pointer, user_pointer=True)
        check_layout(fixture, view, params)
        assert "of the last analysis" in view.layout_source and "libc banner" in view.layout_source
    assert searched == [] and "of the last analysis" in source


def test_glibc_2_43_chunk_view_has_its_bins(settings_registered):
    fixture, bv = fixture_view("glibc-2.43-x86_64-threads")
    first = label(fixture, "first_used")
    view, used = bn_adapter.inspect_chunk_at(bv, first, user_pointer=True)
    assert used.glibc_version == (2, 43) and used.tcache_nbins == 76 and not used.has_fastbins
    assert view.bins and not any(label.startswith("fastbin") for label, _ in view.bins)
    mmapped = label(fixture, "mmapped_used")
    view, _ = bn_adapter.inspect_chunk_at(bv, mmapped, user_pointer=True)
    assert view.munmap_ok is True and view.warnings == () and view.bins == ()


def test_chunk_view_layout_sources(settings_registered):
    scenario = standard_heap(HeapParams(glibc_version=(2, 23)))
    bv = bn.BinaryView(arch=bn.Architecture("x86_64", 8))
    bv.add_segment(scenario.mapping, scenario.heap.to_bytes())
    opts, source = bn_adapter.chunk_view_options(bv)  # no banner, no report: the default, said so
    assert opts.glibc_version == (2, 35) and "default 2.35" in source
    settings_registered.set_string("heap_lens.glibcVersion", "2.23")
    opts, source = bn_adapter.chunk_view_options(bv)
    assert opts.glibc_version == (2, 23) and "setting heap_lens.glibcVersion" in source
    view, params = bn_adapter.inspect_chunk_at(bv, scenario["t1"])
    assert params.glibc_version == (2, 23) and not any(label.startswith("tcache") for label, _ in view.bins)
    assert view.fd_revealed is None and view.safe_linking is False


def test_detection_for_the_chunk_view_runs_once_per_session(settings_registered, monkeypatch):
    calls = []
    monkeypatch.setattr(bn_adapter, "detect_glibc_version", lambda bv: calls.append(bv) or ((2, 31), "libc banner"))
    first, second = bn.BinaryView(), bn.BinaryView()
    assert bn_adapter.detect_glibc_version_cached(first) == ((2, 31), "libc banner")
    assert bn_adapter.detect_glibc_version_cached(first) == ((2, 31), "libc banner")
    assert bn_adapter.detect_glibc_version_cached(second) == ((2, 31), "libc banner")
    assert calls == [first, second]

    class NoSession:
        file = None

    view = NoSession()
    bn_adapter.detect_glibc_version_cached(view)
    bn_adapter.detect_glibc_version_cached(view)
    assert calls[-2:] == [view, view]  # no session id: nothing is cached
    views = [bn.BinaryView() for _ in range(bn_adapter.DETECTION_CACHE_LIMIT + 2)]
    for item in views:
        bn_adapter.detect_glibc_version_cached(item)
    assert len(bn_adapter._DETECTED) == bn_adapter.DETECTION_CACHE_LIMIT


def test_cached_detection_runs_again_when_the_view_extent_changes(settings_registered, monkeypatch):
    """A banner mapped in later in the session is found, even after an earlier "not found" result."""
    scenario = standard_heap(HeapParams(glibc_version=(2, 23)))
    bv = bn.BinaryView(arch=bn.Architecture("x86_64", 8))
    bv.add_segment(scenario.mapping, scenario.heap.to_bytes())
    searches = []
    real_detect = bn_adapter.detect_glibc_version
    monkeypatch.setattr(bn_adapter, "detect_glibc_version", lambda view: searches.append(view) or real_detect(view))
    assert bn_adapter.detect_glibc_version_cached(bv) is None
    assert bn_adapter.detect_glibc_version_cached(bv) is None
    assert len(searches) == 1  # "not found" is cached while the view is unchanged
    banner = b"GNU C Library (Example GLIBC 2.27-3example1) stable release version 2.27.\n\x00"
    bv.add_segment(0x7F0000000000, banner)  # the libc data becomes readable later
    found = bn_adapter.detect_glibc_version_cached(bv)
    assert len(searches) == 2 and found is not None and found[0] == (2, 27)
    assert bn_adapter.detect_glibc_version_cached(bv) == found and len(searches) == 2
    opts, source = bn_adapter.chunk_view_options(bv)
    assert opts.glibc_version == (2, 27) and "libc banner" in source and len(searches) == 2
    assert len(bn_adapter._DETECTED) == 1


def test_view_extent_tolerates_odd_views():
    class Odd:
        start = "x"
        end = None

        @property
        def segments(self):
            raise RuntimeError("no segments")

    assert bn_adapter._view_extent(Odd()) == (0, 0, 0)
    assert bn_adapter._view_extent(object()) == (0, 0, 0)


def test_a_setting_made_after_the_analysis_wins_over_the_stored_layout(settings_registered):
    fixture, bv = fixture_view("glibc-2.27-x86_64-threads")
    report = bn_adapter.analyze_view(bv, heap_start=fixture["heap"][0])
    bn_adapter.store_report(bv, report)
    stored = bn_adapter.load_report(bv)
    assert stored["requested_glibc"] == "2.27" and "libc banner" in stored["requested_glibc_source"]
    opts, source = bn_adapter.chunk_view_options(bv)
    assert "of the last analysis" in source and opts.glibc_version == (2, 27)
    settings_registered.set_string("heap_lens.glibcVersion", "2.23")  # set after the analysis
    opts, source = bn_adapter.chunk_view_options(bv)
    assert opts.glibc_version == (2, 23) and opts.trust_version
    assert source == ("glibc version: setting heap_lens.glibcVersion (2.23), set after the last analysis, which used "
                      "glibc 2.27; run the analysis again to use its layout")
    pointer = used_pointers(fixture)[0]
    view, params = bn_adapter.inspect_chunk_at(bv, pointer, user_pointer=True)
    assert params.glibc_version == (2, 23) and view.layout_source == source
    # analysed again with the setting: its layout (and any of its corrections) is used again
    report = bn_adapter.analyze_view(bv, heap_start=fixture["heap"][0])
    bn_adapter.store_report(bv, report)
    assert bn_adapter.load_report(bv)["requested_glibc_source"] == bn_adapter.SETTING_VERSION_SOURCE
    opts, source = bn_adapter.chunk_view_options(bv)
    assert "of the last analysis" in source
    settings_registered.set_string("heap_lens.glibcVersion", "auto")  # back to auto: the stored layout stays
    opts, source = bn_adapter.chunk_view_options(bv)
    assert "of the last analysis" in source


@pytest.mark.parametrize("stored, setting, overrides", [
    # the analysis was started with the setting 2.31 and corrected it to 2.27: the correction stays
    ({"glibc": "2.27", "requested_glibc": "2.31", "requested_glibc_source": "setting heap_lens.glibcVersion"},
     "2.31", False),
    ({"glibc": "2.27", "requested_glibc": "2.31", "requested_glibc_source": "setting heap_lens.glibcVersion"},
     "2.35", True),
    ({"glibc": "2.27", "requested_glibc": "2.27", "requested_glibc_source": "libc banner at 0x10"}, "2.27", True),
    # older reports without the requested version: compared with what they used
    ({"glibc": "2.27", "glibc_source": "setting heap_lens.glibcVersion"}, "2.27", False),
    ({"glibc": "2.27", "glibc_source": "setting heap_lens.glibcVersion"}, "2.31", True),
    ({"glibc": "2.27", "glibc_source": "libc banner at 0x10"}, "2.27", True),
    ({"glibc": "2.27", "requested_glibc": "9.9", "requested_glibc_source": "x"}, "2.31", True),  # unreadable
    ({"glibc": "2.27", "requested_glibc": "2.31"}, "auto", False),  # no explicit setting
])
def test_setting_changed_since(settings_registered, stored, setting, overrides):
    bv = bn.BinaryView(arch=bn.Architecture("x86_64", 8))
    bv.store_metadata(bn_adapter.METADATA_REPORT, dict(stored, malloc_alignment=16))
    settings_registered.set_string("heap_lens.glibcVersion", setting)
    opts = bn_adapter.options_from_settings(bv, detect=False)
    layout = bn_adapter.stored_layout(bv, 8, "little")
    assert bn_adapter.setting_changed_since(opts, layout) is overrides
    opts, source = bn_adapter.chunk_view_options(bv)
    assert ("set after the last analysis" in source) is overrides


@pytest.mark.parametrize("stored, expected", [
    ({"glibc": "2.27", "malloc_alignment": 16, "ptrsize": 8, "endian": "little", "safe_linking": False,
      "tcache_bins": 64, "glibc_source": "libc banner at 0x10"},
     ((2, 27), 16, False, 64, "libc banner at 0x10")),
    ({"kind": "arenas", "arenas": [{"glibc": "2.43", "malloc_alignment": 16, "tcache_bins": 76}]},
     ((2, 43), 16, None, 76, "")),
    ({"glibc": "2.35", "malloc_alignment": 16, "tcache_bins": 5000, "safe_linking": "yes"},
     ((2, 35), 16, None, None, "")),
])
def test_stored_layout(stored, expected):
    bv = bn.BinaryView()
    bv.store_metadata(bn_adapter.METADATA_REPORT, stored)
    layout = bn_adapter.stored_layout(bv, 8, "little")
    assert (layout.glibc_version, layout.malloc_alignment, layout.safe_linking, layout.tcache_bins,
            layout.source) == expected


@pytest.mark.parametrize("stored", [
    {"tcache_key": 5},  # no layout at all
    {"glibc": "2.35"},  # no alignment
    {"glibc": 235, "malloc_alignment": 16},
    {"glibc": "3.1", "malloc_alignment": 16},  # not a glibc 2 version
    {"glibc": "2.35", "malloc_alignment": 24},  # not a power of two
    {"glibc": "2.35", "malloc_alignment": True},
    {"glibc": "2.35", "malloc_alignment": 16, "ptrsize": 4},  # another target
    {"glibc": "2.35", "malloc_alignment": 16, "endian": "big"},
    {"kind": "arenas", "arenas": []},
    {"kind": "arenas", "arenas": "x"},
    {"kind": "arenas", "arenas": [7]},
])
def test_stored_layout_rejects_unusable_reports(stored):
    bv = bn.BinaryView()
    bv.store_metadata(bn_adapter.METADATA_REPORT, stored)
    assert bn_adapter.stored_layout(bv, 8, "little") is None
    assert bn_adapter.stored_layout(bn.BinaryView(), 8, "little") is None


def test_stored_layout_keeps_the_safe_linking_setting_when_the_report_has_none(settings_registered):
    scenario = standard_heap()
    bv = bn.BinaryView(arch=bn.Architecture("x86_64", 8))
    bv.add_segment(scenario.mapping, scenario.heap.to_bytes())
    bv.store_metadata(bn_adapter.METADATA_REPORT, {"glibc": "2.35", "malloc_alignment": 16})
    settings_registered.set_string("heap_lens.safeLinking", "off")
    opts, source = bn_adapter.chunk_view_options(bv)
    assert opts.safe_linking is False and source == ("glibc version, MALLOC_ALIGNMENT and safe-linking of the "
                                                     "last analysis")
    view, _ = bn_adapter.inspect_chunk_at(bv, scenario["t1"])
    assert view.fd_revealed is None


# --- partial results: tcache-only and arena-only inspections ---------------------------------------


def synthetic_view():
    scenario = standard_heap()
    bv = bn.BinaryView(arch=bn.Architecture("x86_64", 8))
    bv.add_segment(scenario.mapping, scenario.heap.to_bytes())
    page = scenario.arena.addr & ~0xFFF
    bv.add_segment(page, bytes(scenario.arena.addr - page) + scenario.builder.arena_bytes() + bytes(0x100))
    return scenario, bv


def test_partial_results_do_not_replace_a_heap_wide_report(settings_registered):
    scenario, bv = synthetic_view()
    tcache_only = analyze_heap(scenario.memory(), tcache_addr=scenario.tcache_addr)
    assert bn_adapter.is_partial(tcache_only) and not bn_adapter.has_heap_wide_report(bv)
    assert bn_adapter.store_report(bv, tcache_only) is False  # nothing to keep: it becomes the report
    assert bn_adapter.load_report(bv)["chunk_count"] == 0 and bn_adapter.load_inspection(bv) is None
    full = bn_adapter.analyze_view(bv, heap_start=scenario.base, arena_addr=scenario.arena.addr)
    assert not bn_adapter.is_partial(full)
    assert bn_adapter.store_report(bv, full) is False and bn_adapter.has_heap_wide_report(bv)
    assert bn_adapter.store_report(bv, tcache_only) is True
    assert bn_adapter.load_report(bv)["chunk_count"] == len(full.chunks)
    assert bn_adapter.load_inspection(bv)["tcache"] == scenario.tcache_addr
    assert bn_adapter.store_report(bv, full) is False and bn_adapter.load_inspection(bv) is None
    bv.store_metadata(bn_adapter.METADATA_REPORT, {"kind": "arenas"})
    assert bn_adapter.has_heap_wide_report(bv)
    bv.store_metadata(bn_adapter.METADATA_REPORT, {"chunk_count": True})
    assert not bn_adapter.has_heap_wide_report(bv)
    assert not bn_adapter.is_partial(object())


def test_tcache_key_hint_falls_back_to_the_inspection():
    bv = bn.BinaryView()
    bv.store_metadata(bn_adapter.METADATA_REPORT, {"chunk_count": 3})
    bv.store_metadata(bn_adapter.METADATA_INSPECTION, {"tcache_key": 0x1234})
    assert bn_adapter._tcache_key_hint(bv) == 0x1234
    bv.store_metadata(bn_adapter.METADATA_REPORT, {"chunk_count": 3, "tcache_key": 0x99})
    assert bn_adapter._tcache_key_hint(bv) == 0x99
    bv.store_metadata(bn_adapter.METADATA_INSPECTION, {"tcache_key": False})
    bv.remove_metadata(bn_adapter.METADATA_REPORT)
    assert bn_adapter._tcache_key_hint(bv) is None


def test_annotate_keep_previous_adds_beside_earlier_annotations(settings_registered):
    scenario = standard_heap()
    fast = scenario["fast"]
    from heap_lens.core.safe_linking import protect_ptr

    scenario.heap.put(fast + 16, protect_ptr(fast + 16, fast))  # a fastbin loop: double_free at fast
    bv = bn.BinaryView(arch=bn.Architecture("x86_64", 8))
    bv.add_segment(scenario.mapping, scenario.heap.to_bytes())
    page = scenario.arena.addr & ~0xFFF
    bv.add_segment(page, bytes(scenario.arena.addr - page) + scenario.builder.arena_bytes() + bytes(0x100))
    full = bn_adapter.analyze_view(bv, heap_start=scenario.base, arena_addr=scenario.arena.addr)
    first = bn_adapter.annotate(bv, full)
    comments = dict(bv.address_comments)
    tags = {addr: [tag.data for tag in bv.get_tags_at(addr)] for addr in bv.tagged_addresses}
    assert first.tagged and fast in tags
    bv.set_comment_at(scenario.tcache_addr, "my note")
    tcache_only = analyze_heap(scenario.memory(), tcache_addr=scenario.tcache_addr)
    second = bn_adapter.annotate(bv, tcache_only, keep_previous=True)
    assert second.removed == 0
    for addr, text in comments.items():  # every earlier line is still there
        assert set(text.splitlines()) <= set(bv.get_comment_at(addr).splitlines())
    assert bv.get_comment_at(scenario.tcache_addr).startswith("my note\n[heap-lens] tcache_perthread_struct")
    assert set(tags) <= set(bv.tagged_addresses)
    assert set(bv.query_metadata(bn_adapter.METADATA_ANNOTATED)["addresses"]) >= set(comments)
    assert set(bv.query_metadata(bn_adapter.METADATA_TAGGED)["addresses"]) == set(tags)
    again = bn_adapter.annotate(bv, tcache_only, keep_previous=True)  # nothing new: no duplicate lines
    assert again.annotated == second.annotated
    assert bv.get_comment_at(scenario.tcache_addr).count("tcache_perthread_struct") == 1
    # an issue at an already tagged address: the earlier issue text stays in the merged tag
    merged = bn_adapter.annotate(bv, full, keep_previous=True)
    assert merged.tagged == first.tagged
    assert [tag.data for tag in bv.get_tags_at(fast)] == tags[fast]
    replaced = bn_adapter.annotate(bv, tcache_only)  # a normal run removes what it no longer describes
    assert replaced.removed > 0 and fast not in bv.tagged_addresses
    assert bv.get_comment_at(scenario.tcache_addr) == "my note\n[heap-lens] tcache_perthread_struct (64 bins)"


def test_annotate_keep_previous_without_tags_and_with_unreadable_tags(settings_registered):
    scenario, bv = synthetic_view()
    full = bn_adapter.analyze_view(bv, heap_start=scenario.base, arena_addr=scenario.arena.addr)
    bn_adapter.annotate(bv, full, tags=False)
    tcache_only = analyze_heap(scenario.memory(), tcache_addr=scenario.tcache_addr)
    result = bn_adapter.annotate(bv, tcache_only, tags=False, keep_previous=True)
    assert result.tagged == 0
    with pytest.raises(KeyError):
        bv.query_metadata(bn_adapter.METADATA_TAGGED)

    class Broken:
        def get_tags_at(self, addr):
            raise RuntimeError("no tags")

    assert bn_adapter._tag_texts(Broken(), 0) == [] and bn_adapter._tag_texts(object(), 0) == []


# --- the arena search reports progress and can be cancelled --------------------------------------


def test_find_arena_for_heap_reports_progress(settings_registered):
    scenario, bv = synthetic_view()
    stages = []
    found = bn_adapter.find_arena_for_heap(bv, scenario.base, progress=lambda text: stages.append(text) or True)
    assert found is not None and found[0] == scenario.arena.addr
    assert stages[0] == "looking for the arena: walking the heap to its top chunk"
    assert any("searching the view for the top chunk pointer" in stage for stage in stages)
    assert any("place(s) hold" in stage for stage in stages)


def test_copies_of_the_top_pointer_in_the_heap_do_not_hide_the_arena(settings_registered):
    scenario = standard_heap()
    top = scenario["top"]
    spray = scenario["large1"] + 0x40  # user data of a free chunk: the headers the walk reads stay intact
    for index in range(bn_adapter.MAX_TOP_HITS + 8):
        scenario.heap.put(spray + 8 * index, top)
    _, bv = synthetic_view_of(scenario)
    found = bn_adapter.find_arena_for_heap(bv, scenario.base)
    assert found is not None and found[0] == scenario.arena.addr
    hits = list(bn_adapter._hits(bv, top.to_bytes(8, "little"), limit=3, skip=(scenario.mapping, scenario.heap.end)))
    assert hits and all(not scenario.mapping <= hit < scenario.heap.end for hit in hits)
    assert len(list(bn_adapter._hits(bv, top.to_bytes(8, "little"), limit=3))) == 3  # without skip: all in the heap


def synthetic_view_of(scenario):
    bv = bn.BinaryView(arch=bn.Architecture("x86_64", 8))
    bv.add_segment(scenario.mapping, scenario.heap.to_bytes())
    page = scenario.arena.addr & ~0xFFF
    bv.add_segment(page, bytes(scenario.arena.addr - page) + scenario.builder.arena_bytes() + bytes(0x100))
    return scenario, bv


@pytest.mark.parametrize("stop_at", ["walking the heap", "searching the view", "place(s) hold"])
def test_find_arena_for_heap_can_be_cancelled(settings_registered, stop_at):
    scenario, bv = synthetic_view()
    with pytest.raises(AnalysisCancelled):
        bn_adapter.find_arena_for_heap(bv, scenario.base, progress=lambda text: stop_at not in text)
