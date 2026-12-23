"""The heap_lens.report_meta hint: written with each report, trusted only when it cannot lose a report."""

from __future__ import annotations

import json

import binaryninja as bn

from heap_lens import bn_adapter, plugin
from heap_lens.core.analysis import analyze_heap
from heap_lens.core.report import REPORT_FORMAT

from synthetic_heap import standard_heap


def scenario_view():
    scenario = standard_heap()
    bv = bn.BinaryView(arch=bn.Architecture("x86_64", 8))
    bv.add_segment(scenario.mapping, scenario.heap.to_bytes())
    page = scenario.arena.addr & ~0xFFF
    bv.add_segment(page, bytes(scenario.arena.addr - page) + scenario.builder.arena_bytes() + bytes(0x100))
    bv.define_user_symbol(bn.Symbol(bn.SymbolType.DataSymbol, scenario.arena.addr, "main_arena"))
    return scenario, bv


class Counting(bn.BinaryView):
    """Records every metadata key read."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.queries = []

    def query_metadata(self, key):
        self.queries.append(key)
        return super().query_metadata(key)


def counting_view():
    scenario = standard_heap()
    bv = Counting(arch=bn.Architecture("x86_64", 8))
    bv.add_segment(scenario.mapping, scenario.heap.to_bytes())
    page = scenario.arena.addr & ~0xFFF
    bv.add_segment(page, bytes(scenario.arena.addr - page) + scenario.builder.arena_bytes() + bytes(0x100))
    return scenario, bv


def test_store_report_writes_the_hint(settings_registered):
    scenario, bv = scenario_view()
    assert bn_adapter.report_meta(bv) is None
    tcache_only = analyze_heap(scenario.memory(), tcache_addr=scenario.tcache_addr)
    bn_adapter.store_report(bv, tcache_only)
    assert bv.query_metadata(bn_adapter.METADATA_REPORT_META) == {
        "version": bn_adapter.STATE_VERSION, "format": REPORT_FORMAT, "heap_wide": False}
    full = bn_adapter.analyze_view(bv, heap_start=scenario.base, arena_addr=scenario.arena.addr)
    bn_adapter.store_report(bv, full)
    assert bn_adapter.report_meta(bv)["heap_wide"] is True
    # an inspection kept beside the report leaves the hint alone
    assert bn_adapter.store_report(bv, tcache_only) is True
    assert bn_adapter.report_meta(bv)["heap_wide"] is True
    # the report keeps its format: the hint is a separate key
    assert "heap_wide" not in bn_adapter.load_report(bv)


def test_the_report_itself_decides_even_with_a_heap_wide_hint(settings_registered):
    # A hint alone cannot prove the report still exists (it may have been removed or replaced), so the
    # report is always read; the matching hint is only read, never rewritten.
    scenario, bv = counting_view()
    full = bn_adapter.analyze_view(bv, heap_start=scenario.base, arena_addr=scenario.arena.addr)
    bn_adapter.store_report(bv, full)
    bv.queries.clear()
    assert bn_adapter.has_heap_wide_report(bv, use_hint=True)
    assert bv.queries == [bn_adapter.METADATA_REPORT, bn_adapter.METADATA_REPORT_META]
    bv.queries.clear()
    tcache_only = analyze_heap(scenario.memory(), tcache_addr=scenario.tcache_addr)
    assert bn_adapter.store_report(bv, tcache_only) is True
    assert bn_adapter.METADATA_REPORT in bv.queries
    # without use_hint only the report is read
    bv.queries.clear()
    assert bn_adapter.has_heap_wide_report(bv)
    assert bv.queries == [bn_adapter.METADATA_REPORT]


def test_a_stale_hint_never_loses_a_heap_wide_report(settings_registered):
    scenario, bv = scenario_view()
    full = bn_adapter.analyze_view(bv, heap_start=scenario.base, arena_addr=scenario.arena.addr)
    bn_adapter.store_report(bv, full)
    # an older Heap Lens replaced the report and left a hint saying "no heap walked"
    bv.store_metadata(bn_adapter.METADATA_REPORT_META,
                      {"version": bn_adapter.STATE_VERSION, "format": REPORT_FORMAT, "heap_wide": False})
    assert bn_adapter.has_heap_wide_report(bv, use_hint=True)
    assert bn_adapter.report_meta(bv)["heap_wide"] is True  # rewritten from the report
    tcache_only = analyze_heap(scenario.memory(), tcache_addr=scenario.tcache_addr)
    assert bn_adapter.store_report(bv, tcache_only) is True
    assert bn_adapter.load_report(bv)["chunk_count"] == len(full.chunks)


def test_a_missing_hint_falls_back_to_the_report_and_is_rebuilt(settings_registered):
    _, bv = scenario_view()
    bv.store_metadata(bn_adapter.METADATA_REPORT, {"kind": "arenas"})
    assert bn_adapter.has_heap_wide_report(bv, use_hint=True)
    assert bn_adapter.report_meta(bv)["heap_wide"] is True
    empty = bn.BinaryView()
    assert not bn_adapter.has_heap_wide_report(empty, use_hint=True) and bn_adapter.report_meta(empty) is None


def test_unusable_hints_are_ignored(settings_registered):
    bv = bn.BinaryView()
    for bad in ([1], {"version": 2, "format": REPORT_FORMAT, "heap_wide": True},
                {"version": 1, "format": REPORT_FORMAT + 1, "heap_wide": True},
                {"version": 1, "format": REPORT_FORMAT, "heap_wide": 1},
                {"version": True, "format": REPORT_FORMAT, "heap_wide": True}):
        bv.store_metadata(bn_adapter.METADATA_REPORT_META, bad)
        assert bn_adapter.report_meta(bv) is None
        assert not bn_adapter.has_heap_wide_report(bv, use_hint=True)

    class Unreadable(bn.BinaryView):
        def query_metadata(self, key):
            raise RecursionError("too deep")

    assert bn_adapter.report_meta(Unreadable()) is None
    assert any(level == "warn" and "unreadable heap_lens.report_meta" in text for level, text in bn.LOG)


def test_a_hint_that_cannot_be_stored_is_only_logged(settings_registered):
    class ReadOnlyHint(bn.BinaryView):
        def store_metadata(self, key, md, flags=None, isAuto=None):
            if key == bn_adapter.METADATA_REPORT_META:
                raise RuntimeError("read-only")
            return super().store_metadata(key, md, flags, isAuto)

    scenario = standard_heap()
    bv = ReadOnlyHint(arch=bn.Architecture("x86_64", 8))
    bv.add_segment(scenario.mapping, scenario.heap.to_bytes())
    tcache_only = analyze_heap(scenario.memory(), tcache_addr=scenario.tcache_addr)
    assert bn_adapter.store_report(bv, tcache_only) is False
    assert bn_adapter.load_report(bv) is not None and bn_adapter.report_meta(bv) is None
    assert any(level == "warn" and "could not store the heap_lens.report_meta" in text for level, text in bn.LOG)


def test_clear_annotations_drops_the_hint_but_keeps_the_report(settings_registered):
    scenario, bv = scenario_view()
    plugin.analyze_heap_command(bv, scenario.base)
    assert bn_adapter.report_meta(bv) is not None
    plugin.remove_annotations_command(bv)
    assert bn_adapter.report_meta(bv) is None and bn_adapter.load_report(bv) is not None


def test_export_reads_the_report_in_the_background_when_hinted(settings_registered, tmp_path, monkeypatch):
    scenario, bv = counting_view()
    bv.define_user_symbol(bn.Symbol(bn.SymbolType.DataSymbol, scenario.arena.addr, "main_arena"))
    plugin.analyze_heap_command(bv, scenario.base)
    plugin._LAST.clear()
    plugin._LAST_WIDE.clear()
    bv.queries.clear()
    seen = {}
    target = tmp_path / "hinted.json"

    def save(*args):
        seen["queries"] = list(bv.queries)  # what the main thread read before the dialog
        return str(target)

    monkeypatch.setattr(bn, "get_save_filename_input", save)
    task = plugin.export_report_command(bv)
    assert seen["queries"] == [bn_adapter.METADATA_REPORT_META]
    assert task.result == str(target) and bn_adapter.METADATA_REPORT in bv.queries
    data = json.loads(target.read_text(encoding="utf-8"))
    assert data["heap_start"] == scenario.base


def test_export_of_a_view_without_the_hint_adds_it(settings_registered, tmp_path):
    scenario, bv = scenario_view()
    plugin.analyze_heap_command(bv, scenario.base)
    plugin._LAST.clear()
    plugin._LAST_WIDE.clear()
    bv.remove_metadata(bn_adapter.METADATA_REPORT_META)  # as saved by Heap Lens 1.0.4
    bn.RESPONSES["save"] = [str(tmp_path / "legacy.json")]
    assert plugin.export_report_command(bv).result == str(tmp_path / "legacy.json")
    assert bn_adapter.report_meta(bv)["heap_wide"] is True


def test_export_with_a_hint_but_no_report(settings_registered, tmp_path):
    bv = bn.BinaryView(arch=bn.Architecture("x86_64", 8))
    bv.store_metadata(bn_adapter.METADATA_REPORT_META,
                      {"version": bn_adapter.STATE_VERSION, "format": REPORT_FORMAT, "heap_wide": True})
    target = tmp_path / "none.json"
    bn.RESPONSES["save"] = [str(target)]
    task = plugin.export_report_command(bv)
    assert task.result is None and not target.exists() and "No Heap Lens report" in bn.MESSAGES[-1][1]
    # the stale hint is dropped, so the next export says so before any dialog
    assert bn_adapter.report_meta(bv) is None
    bn.RESPONSES["save"] = [str(target)]
    assert plugin.export_report_command(bv) is None
    assert bn.RESPONSES["save"] == [str(target)]  # the dialog was not opened


TRUE_HINT = {"version": bn_adapter.STATE_VERSION, "format": REPORT_FORMAT, "heap_wide": True}


def test_a_heap_wide_hint_without_its_report_is_not_trusted(settings_registered):
    scenario, bv = scenario_view()
    full = bn_adapter.analyze_view(bv, heap_start=scenario.base, arena_addr=scenario.arena.addr)
    bn_adapter.store_report(bv, full)
    assert bn_adapter.report_meta(bv)["heap_wide"] is True
    bv.remove_metadata(bn_adapter.METADATA_REPORT)  # removed from the console; the hint stays
    assert not bn_adapter.has_heap_wide_report(bv, use_hint=True)
    assert bn_adapter.report_meta(bv) is None  # the stale hint is dropped
    bv.store_metadata(bn_adapter.METADATA_REPORT_META, TRUE_HINT)
    tcache_only = analyze_heap(scenario.memory(), tcache_addr=scenario.tcache_addr)
    assert bn_adapter.store_report(bv, tcache_only) is False  # it becomes the report, not a hidden inspection
    assert bn_adapter.load_report(bv) is not None and bn_adapter.load_inspection(bv) is None
    assert bn_adapter.report_meta(bv)["heap_wide"] is False


def test_a_heap_wide_hint_beside_a_report_without_a_heap_is_corrected(settings_registered):
    scenario, bv = scenario_view()
    tcache_only = analyze_heap(scenario.memory(), tcache_addr=scenario.tcache_addr)
    # Heap Lens 1.0.4 wrote a report that walked no heap and left the newer True hint alone
    bv.store_metadata(bn_adapter.METADATA_REPORT, bn_adapter.result_to_dict(tcache_only))
    bv.store_metadata(bn_adapter.METADATA_REPORT_META, TRUE_HINT)
    assert bn_adapter.has_heap_wide_report(bv) is False
    assert bn_adapter.has_heap_wide_report(bv, use_hint=True) is False
    assert bn_adapter.report_meta(bv)["heap_wide"] is False
    bv.store_metadata(bn_adapter.METADATA_REPORT_META, TRUE_HINT)
    assert bn_adapter.store_report(bv, tcache_only) is False


def test_the_analysis_task_adds_no_kept_note_for_a_stale_hint(settings_registered):
    scenario, bv = scenario_view()
    bv.store_metadata(bn_adapter.METADATA_REPORT_META, TRUE_HINT)  # no report stored
    task = plugin.HeapTask(bv, "tcache", tcache_addr=scenario.tcache_addr)
    task.run()
    assert task.report is not None and plugin.KEPT_NOTE not in task.report.notes
    assert bn_adapter.load_report(bv) is not None and bn_adapter.load_inspection(bv) is None


class CountingStores(bn.BinaryView):
    """Records every metadata key written or removed."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.writes = []

    def store_metadata(self, key, md, flags=None, isAuto=None):
        self.writes.append(key)
        return super().store_metadata(key, md, flags, isAuto)

    def remove_metadata(self, key):
        self.writes.append(("remove", key))
        return super().remove_metadata(key)


def test_a_matching_hint_is_not_rewritten(settings_registered):
    bv = CountingStores()
    bv.store_metadata(bn_adapter.METADATA_REPORT, {"kind": "arenas"})
    bv.store_metadata(bn_adapter.METADATA_REPORT_META, TRUE_HINT)
    bv.writes.clear()
    for _ in range(3):
        assert bn_adapter.has_heap_wide_report(bv, use_hint=True)
    assert bv.writes == []
    bv.store_metadata(bn_adapter.METADATA_REPORT, {"kind": "heap", "chunk_count": 0})
    bv.writes.clear()
    for _ in range(3):
        assert not bn_adapter.has_heap_wide_report(bv, use_hint=True)
    assert bv.writes == [bn_adapter.METADATA_REPORT_META]  # corrected once, then left alone


def test_a_cancelled_export_does_not_change_the_view(settings_registered):
    bv = CountingStores(arch=bn.Architecture("x86_64", 8))
    bv.store_metadata(bn_adapter.METADATA_REPORT, {"kind": "arenas"})  # as saved by Heap Lens 1.0.4: no hint
    bv.writes.clear()
    bn.RESPONSES["save"] = [None]
    assert plugin.export_report_command(bv) is None
    assert bv.writes == [] and bn_adapter.report_meta(bv) is None
