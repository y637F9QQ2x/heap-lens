from __future__ import annotations

import json
import re

import binaryninja as bn
import pytest

from heap_lens import bn_adapter, plugin
from heap_lens.core.errors import ParseError
from heap_lens.core.safe_linking import protect_ptr

from synthetic_heap import standard_heap, thread_heaps


@pytest.fixture
def fresh_plugin(monkeypatch):
    monkeypatch.setattr(plugin, "_REGISTERED", False)
    return plugin


@pytest.fixture(autouse=True)
def _forget_last_reports():
    plugin._LAST.clear()
    plugin._LAST_WIDE.clear()
    plugin._RUNNING.clear()
    yield
    plugin._LAST.clear()
    plugin._LAST_WIDE.clear()
    plugin._RUNNING.clear()


def new_session():
    """Forget this session's results: only the view's metadata is left."""
    plugin._LAST.clear()
    plugin._LAST_WIDE.clear()


def scenario_view(scenario=None, *, symbol=True):
    scenario = scenario or standard_heap()
    bv = bn.BinaryView(arch=bn.Architecture("x86_64", 8))
    bv.add_segment(scenario.mapping, scenario.heap.to_bytes())
    page = scenario.arena.addr & ~0xFFF
    bv.add_segment(page, bytes(scenario.arena.addr - page) + scenario.builder.arena_bytes())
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


# --- registration ---------------------------------------------------------------


def test_settings_register_cleanly(fresh_plugin):
    fresh_plugin._register_settings()
    assert bn.Settings.rejected == []
    assert set(bn.Settings.schema) == {key for key, _ in plugin.SETTINGS}
    assert bn.Settings.groups == {"heap_lens": "Heap Lens"}
    for key, properties in plugin.SETTINGS:
        assert json.loads(json.dumps(properties)) == bn.Settings.schema[key]
        assert key.startswith("heap_lens.") and properties["aliases"] == ["heaplens." + key.split(".", 1)[1]]
    versions = bn.Settings.schema["heap_lens.glibcVersion"]["enum"]
    assert versions[0] == "auto" and "2.23" in versions and "2.44" in versions
    assert bn.Settings.schema["heap_lens.glibcVersion"]["default"] == "auto"
    assert "resource scope" in bn.Settings.schema["heap_lens.glibcVersion"]["description"]
    assert "addresses with issues first, then chunk headers" in bn.Settings.schema["heap_lens.maxComments"][
        "description"]
    assert bn.Settings.schema["heap_lens.applyTypes"]["default"] is False
    assert bn.Settings.schema["heap_lens.tagIssues"]["default"] is True


def test_settings_saved_by_release_1_0_0_are_carried_over(fresh_plugin):
    user = bn.SettingsScope.SettingsUserScope
    bn.Settings._save("heaplens.maxComments", 42, user)
    bn.Settings._save("heaplens.annotate", False, user)
    bn.Settings._save("heaplens.safeLinking", "sideways", user)  # not a choice the setting offers: dropped
    bn.Settings._save("heaplens.maxChunks", 10 ** 9, user)  # clamped to the setting's range
    bn.Settings._save("heap_lens.tagIssues", False, user)
    bn.Settings._save("heaplens.tagIssues", True, user)  # the current key already has a value: it wins
    fresh_plugin._register_settings()
    settings = bn.Settings()
    assert settings.get_integer("heap_lens.maxComments") == 42 and settings.get_bool("heap_lens.annotate") is False
    assert settings.get_string("heap_lens.safeLinking") == "auto"
    assert settings.get_integer("heap_lens.maxChunks") == 5_000_000
    assert settings.get_bool("heap_lens.tagIssues") is False
    assert any("ignored the old setting heaplens.safeLinking" in text for _, text in bn.LOG)
    assert any("kept 3 setting(s) saved by an older version" in text for _, text in bn.LOG)
    assert bn.Settings.values["heaplens.maxComments"] == 42  # the old entry stays for an older release
    assert plugin.migrate_legacy_settings() == []  # nothing left to carry over


def test_per_view_settings_and_metadata_of_release_1_0_0_are_carried_over(settings_registered):
    scenario, bv = scenario_view(symbol=False)
    resource = bn.SettingsScope.SettingsResourceScope
    bn.Settings._save("heaplens.arenaAddress", hex(scenario.arena.addr), resource, bv)
    bn.Settings._save("heaplens.glibcVersion", "2.35", bn.SettingsScope.SettingsProjectScope)
    bv.store_metadata("heaplens.annotated", [scenario["used1"]])
    bv.set_comment_at(scenario["used1"], "mine\n[heap-lens] from release 1.0.0")
    task = plugin.analyze_heap_command(bv, scenario.base)
    assert task.report is not None and task.report.arena_addr == scenario.arena.addr
    assert settings_registered.get_string("heap_lens.arenaAddress", bv) == hex(scenario.arena.addr)
    assert settings_registered.get_string("heap_lens.glibcVersion", bv) == "2.35"
    with pytest.raises(KeyError):
        bv.query_metadata("heaplens.annotated")
    assert scenario["used1"] in bv.query_metadata(bn_adapter.METADATA_ANNOTATED)["addresses"]
    assert bv.get_comment_at(scenario["used1"]).splitlines()[0] == "mine"
    assert bv.get_comment_at(scenario["used1"]).count("[heap-lens]") == 1  # the old line was replaced


def test_a_failed_carry_over_never_stops_a_command(settings_registered, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("settings unavailable")

    monkeypatch.setattr(bn_adapter, "migrate_view_settings", broken)
    scenario, bv = scenario_view()
    task = plugin.analyze_heap_command(bv, scenario.base)
    assert task is not None and task.report is not None
    assert any(level == "warn" and "could not carry over the settings or metadata" in text for level, text in bn.LOG)


def test_register_is_idempotent(fresh_plugin):
    assert fresh_plugin.register() is True
    names = [command.name for command in bn.PluginCommand.registered]
    assert names == [entry[1] for entry in plugin.COMMANDS] and len(names) == 10
    assert all(name.startswith("Heap Lens\\") for name in names)
    assert [command.kind for command in bn.PluginCommand.registered] == [entry[0] for entry in plugin.COMMANDS]
    assert fresh_plugin.register() is False
    assert len(bn.PluginCommand.registered) == 10


def test_command_names_are_title_case(fresh_plugin):
    fresh_plugin.register()
    keep = {"tcache_perthread_struct", "malloc_state", "(malloc_state)", "as", "for", "JSON..."}
    for command in bn.PluginCommand.registered:
        for word in command.name.split("\\", 1)[1].split():
            assert word in keep or word[0].isupper(), (command.name, word)


def test_validity_callbacks(fresh_plugin):
    fresh_plugin.register()
    good = bn.BinaryView(arch=bn.Architecture("x86", 4))
    odd = bn.BinaryView(arch=bn.Architecture("z80", 2))
    for command in bn.PluginCommand.registered:
        assert command.description
        if command.kind == "address":
            assert command.is_valid(good, 0x1000) is True
            assert command.is_valid(good, -1) is False
            assert command.is_valid(good, "0x10") is False
            assert command.is_valid(good, True) is False
            assert command.is_valid(None, 0x1000) is False
            assert command.is_valid(odd, 0x1000) is False
        else:
            assert command.is_valid(good) is True and command.is_valid(None) is False


def test_validity_never_raises(fresh_plugin, monkeypatch):
    def boom(_bv):
        raise RuntimeError("API failure")

    monkeypatch.setattr(bn_adapter, "supported_view", boom)
    assert plugin._valid_view(bn.BinaryView()) is False


# --- analysis commands ------------------------------------------------------------


def test_analyze_heap_command_end_to_end(settings_registered):
    scenario, bv = scenario_view()
    task = plugin.analyze_heap_command(bv, scenario.base)
    assert task.error is None and task.finished and task.report is not None and not task.was_cancelled
    assert task.main_arena == scenario.arena.addr and task.report.arena_addr == scenario.arena.addr
    assert task.report.issues == () and not bn.PROMPTS
    stored = bv.query_metadata(bn_adapter.METADATA_REPORT)
    assert stored["heap_start"] == scenario.base and stored["chunk_count"] == len(task.report.chunks)
    assert task.annotated == len(bv.address_comments) > 0
    title, markdown, plain = bv.reports[-1]
    assert title == f"Heap Lens: heap at {scenario.base:#x}"
    assert "# Heap Lens report" in markdown and f"(binaryninja://?expr={scenario.base:#x})" in markdown
    assert "binaryninja://" not in plain
    assert any(level == "info" and "0 error(s)" in text for level, text in bn.LOG)
    assert task.progress_history[0] == f"Heap Lens: heap at {scenario.base:#x}..."
    assert any("walking the chunks" in text for text in task.progress_history)
    assert bn.BackgroundTaskThread.started == [task]
    assert bn.MESSAGES == []


def test_analyze_heap_command_finds_corruption(settings_registered):
    scenario = standard_heap()
    fast = scenario["fast"]
    scenario.heap.put(fast + 16, protect_ptr(fast + 16, fast))
    _, bv = scenario_view(scenario)
    task = plugin.analyze_heap_command(bv, scenario.base)
    assert ("double_free", fast) in {(issue.kind, issue.addr) for issue in task.report.issues}
    assert "[heap-lens] ERROR double_free" in bv.get_comment_at(fast)
    assert fast in bv.tagged_addresses


def heap_only_view(scenario=None):
    """A view with the heap but without the arena: the arena can be neither found nor read."""
    scenario = scenario or standard_heap()
    bv = bn.BinaryView(arch=bn.Architecture("x86_64", 8))
    bv.add_segment(scenario.mapping, scenario.heap.to_bytes())
    return scenario, bv


def test_analyze_without_annotations_and_without_arena(settings_registered):
    settings_registered.set_bool("heap_lens.annotate", False)
    scenario, bv = heap_only_view()
    task = plugin.analyze_heap_command(bv, scenario.base)  # prompt is cancelled -> no arena
    assert bn.PROMPTS and "cancel to analyse without an arena" in bn.PROMPTS[-1][1]
    assert task.arena_addr is None and task.error is None
    assert bv.address_comments == {} and task.annotated == 0
    assert any("treated as the top chunk" in note for note in task.report.notes)
    assert any("no arena given" in note for note in task.report.notes)


def test_analyze_finds_the_arena_from_the_top_chunk(settings_registered):
    scenario, bv = scenario_view(symbol=False)
    task = plugin.analyze_heap_command(bv, scenario.base)
    assert not bn.PROMPTS and task.arena_addr == scenario.arena.addr and task.report.issues == ()
    assert any("no main_arena symbol: the arena was found at" in note and "top chunk" in note
               for note in task.report.notes)


def test_analyze_with_the_arena_setting_or_a_prompted_arena(settings_registered):
    scenario, bv = scenario_view(symbol=False)
    bv.find_next_data = lambda start, data, flags=None: None  # the search for the top pointer finds nothing
    bn.RESPONSES["address"] = [scenario.arena.addr]
    task = plugin.analyze_heap_command(bv, scenario.base)
    assert task.arena_addr == scenario.arena.addr and task.report.issues == ()
    assert bn.PROMPTS and "main_arena was not found" in bn.PROMPTS[-1][1]
    settings_registered.set_string("heap_lens.arenaAddress", hex(scenario.arena.addr))
    task = plugin.analyze_heap_command(bv, scenario.base)
    assert len(bn.PROMPTS) == 1 and task.report.arena_source == "given"


def test_analyze_thread_heap_needs_no_arena(settings_registered):
    threads, bv = thread_view(symbol=False)
    task = plugin.analyze_heap_command(bv, threads.heap_infos[0])
    assert not bn.PROMPTS and task.report.arena_addr == threads.arena.addr
    assert task.report.arena_kind == "thread" and task.report.issues == ()


def test_analyze_main_heap_and_all_arenas(settings_registered):
    threads, bv = thread_view()
    task = plugin.analyze_main_heap_command(bv)
    assert task.report.heaps[0].start == threads.main.base and task.report.issues == ()
    assert bv.reports[-1][0] == "Heap Lens: main heap"
    every = plugin.analyze_all_arenas_command(bv)
    assert every.report.ring == (threads.main.arena.addr, threads.arena.addr)
    title, markdown, _ = bv.reports[-1]
    assert title == "Heap Lens: all arenas" and "# Heap Lens report: all arenas" in markdown
    assert bv.query_metadata(bn_adapter.METADATA_REPORT)["kind"] == "arenas"


def test_main_heap_commands_without_main_arena(settings_registered):
    _, bv = scenario_view(symbol=False)
    assert plugin.analyze_main_heap_command(bv) is None
    assert plugin.analyze_all_arenas_command(bv) is None
    assert len(bn.MESSAGES) == 2 and "No main_arena" in bn.MESSAGES[0][1]
    assert bn.MESSAGE_ICONS[0] == bn.MessageBoxIcon.ErrorIcon


def test_inspect_commands(settings_registered):
    scenario, bv = scenario_view()
    arena_task = plugin.inspect_arena_command(bv, scenario.arena.addr)
    assert arena_task.error is None and arena_task.report.walk is not None  # the arena's heap is walked too
    assert {walk.label for walk in arena_task.report.bins} >= {"fastbin[0]", "unsorted"}
    assert arena_task.report.issues == ()
    tcache_task = plugin.inspect_tcache_command(bv, scenario.tcache_addr)
    assert [walk.label for walk in tcache_task.report.bins] == ["tcache[0]"]
    header_task = plugin.inspect_tcache_command(bv, scenario["tcache"])  # the chunk header was selected
    assert header_task.tcache_addr == scenario.tcache_addr
    assert any("is used as the tcache_perthread_struct" in note for note in header_task.report.notes)


def test_show_chunk_commands(settings_registered):
    scenario, bv = scenario_view()
    task = plugin.show_chunk_command(bv, scenario["unsorted"])
    assert bn.BackgroundTaskThread.started[-1] is task and task.finished and task.error is None
    text = task.result
    assert text is not None and "| size | 0x90 (raw 0x91) |" in text and "PREV_INUSE is clear" in text
    assert bv.reports[-1][0] == f"Heap Lens: chunk at {scenario['unsorted']:#x}"
    user = plugin.show_user_chunk_command(bv, scenario["used1"] + 16).result
    assert user is not None and f"# Chunk at {scenario['used1']:#x} (for user pointer" in user
    hint = plugin.show_chunk_command(bv, scenario["used1"] + 16).result
    assert hint is not None and "looks like a user pointer" in hint
    failed = plugin.show_chunk_command(bv, 0x10)
    assert failed.result is None and failed.error is not None and failed.finished
    assert any(level == "error" for level, _ in bn.LOG) and bn.MESSAGES and "chunk at 0x10" in bn.MESSAGES[-1][1]


def test_show_chunk_loads_the_stored_report_once(settings_registered):
    scenario, bv = scenario_view()
    plugin.analyze_heap_command(bv, scenario.base)  # stores a report that knows the tcache key
    queries = []
    query = bv.query_metadata

    def counting(key):
        queries.append(key)
        return query(key)

    bv.query_metadata = counting
    task = plugin.show_chunk_command(bv, scenario["t1"])
    assert task.result is not None and bn.BackgroundTaskThread.started[-1] is task
    assert queries == [bn_adapter.METADATA_REPORT]  # the report has the key: no inspection is read
    stored = query(bn_adapter.METADATA_REPORT)
    del stored["tcache_key"]
    bv.store_metadata(bn_adapter.METADATA_REPORT, stored)
    queries.clear()
    assert plugin.show_chunk_command(bv, scenario["t1"]).result is not None
    assert queries == [bn_adapter.METADATA_REPORT, bn_adapter.METADATA_INSPECTION]


def test_show_last_report(settings_registered):
    scenario, bv = scenario_view()
    none = plugin.show_last_report_command(bv)
    assert none.result is None and none.error is None and "No Heap Lens report" in bn.MESSAGES[-1][1]
    plugin.analyze_heap_command(bv, scenario.base)
    task = plugin.show_last_report_command(bv)
    live = task.result
    assert bn.BackgroundTaskThread.started[-1] is task and task.finished
    assert live is not None and live.startswith("# Heap Lens report\n") and bv.reports[-1][0] == "Heap Lens: last report"
    plugin._LAST.clear()  # a new session: only the stored metadata is left
    stored = plugin.show_last_report_command(bv).result
    assert stored is not None and stored.startswith("# Heap Lens report (stored)")


def test_export_last_report(settings_registered, tmp_path):
    scenario, bv = scenario_view()
    assert plugin.export_report_command(bv) is None and "No Heap Lens report" in bn.MESSAGES[-1][1]
    plugin.analyze_heap_command(bv, scenario.base)
    assert plugin.export_report_command(bv) is None  # the save dialog was cancelled
    target = tmp_path / "out.json"
    bn.RESPONSES["save"] = [str(target)]
    task = plugin.export_report_command(bv)
    assert bn.BackgroundTaskThread.started[-1] is task and task.finished
    assert task.result == str(target) and task.error is None
    data = json.loads(target.read_text(encoding="utf-8"))
    assert data["heap_start"] == scenario.base and data["chunk_count"] == len(data["chunks"])
    assert "Report written to" in bn.MESSAGES[-1][1]
    plugin._LAST.clear()
    bn.RESPONSES["save"] = [str(tmp_path / "stored.json").encode()]
    assert plugin.export_report_command(bv).result == str(tmp_path / "stored.json")
    bn.RESPONSES["save"] = [str(tmp_path / "missing" / "dir" / "x.json")]
    failed = plugin.export_report_command(bv)
    assert failed.result is None and "could not write" in failed.error
    assert bn.MESSAGE_ICONS[-1] == bn.MessageBoxIcon.ErrorIcon


def test_cancelled_export_writes_no_file(settings_registered, tmp_path):
    scenario, bv = scenario_view()
    plugin.analyze_heap_command(bv, scenario.base)
    bn.BackgroundTaskThread.cancel_on_start = True
    target = tmp_path / "cancelled.json"
    bn.RESPONSES["save"] = [str(target)]
    task = plugin.export_report_command(bv)
    assert task.was_cancelled and task.result is None and task.finished and not target.exists()
    assert any(level == "warn" and "cancelled" in text for level, text in bn.LOG)


def test_remove_annotations_command(settings_registered):
    scenario, bv = scenario_view()
    task = plugin.analyze_heap_command(bv, scenario.base)
    clear = plugin.remove_annotations_command(bv)
    assert bn.BackgroundTaskThread.started[-1] is clear and clear.finished
    assert clear.result == task.annotated
    assert bv.address_comments == {}
    assert re.search(r"Removed comments at \d+ address\(es\), 0 issue tag\(s\)", bn.MESSAGES[-1][1])


def test_apply_types_setting(settings_registered):
    settings_registered.set_bool("heap_lens.applyTypes", True)
    scenario, bv = scenario_view()
    plugin.analyze_heap_command(bv, scenario.base)
    assert str(bv.get_data_var_at(scenario.arena.addr).type) == "struct malloc_state"
    clear = plugin.remove_annotations_command(bv)
    assert clear.error is None and bn.BackgroundTaskThread.started[-1] is clear
    assert "applied structure(s)" in bn.MESSAGES[-1][1] and "structure type(s)" in bn.MESSAGES[-1][1]
    assert bv.get_type_by_name("malloc_state") is None


# --- errors, cancellation, feedback ------------------------------------------------


def test_task_reports_parse_errors(settings_registered):
    _, bv = scenario_view()
    task = plugin.analyze_heap_command(bv, 0x10)
    assert task.error is not None and "not inside a readable segment" in task.error and task.finished
    assert any(level == "error" and "Heap Lens:" in text for level, text in bn.LOG)
    assert bn.MESSAGES and "not inside a readable segment" in bn.MESSAGES[-1][1]
    assert bn.MESSAGE_ICONS[-1] == bn.MessageBoxIcon.ErrorIcon and bn.MAIN_THREAD_CALLS
    with pytest.raises(KeyError):
        bv.query_metadata(bn_adapter.METADATA_REPORT)


def test_messages_in_headless_sessions_and_on_the_main_thread(settings_registered, monkeypatch):
    bn.UI_STATE["ui"] = False
    _, bv = scenario_view()
    plugin.analyze_heap_command(bv, 0x10)
    assert bn.MESSAGES == [] and any(level == "error" for level, _ in bn.LOG)
    bn.UI_STATE.update({"ui": True, "main": True})
    plugin._message("hello")
    assert bn.MESSAGES[-1] == ("Heap Lens", "hello") and bn.MAIN_THREAD_CALLS == []

    def broken():
        raise RuntimeError("no core")

    monkeypatch.setattr(bn, "core_ui_enabled", broken)
    monkeypatch.setattr(bn, "is_main_thread", broken)
    assert plugin._ui_enabled() is False
    plugin._message("quiet")
    assert bn.MESSAGES[-1] == ("Heap Lens", "hello")


def test_task_contains_unexpected_failures(settings_registered, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("core went away")

    monkeypatch.setattr(bn_adapter, "analyze_view", broken)
    scenario, bv = scenario_view()
    task = plugin.inspect_tcache_command(bv, scenario.tcache_addr)
    assert task.error == "unexpected error: RuntimeError('core went away')" and task.finished
    assert "core went away" in bn.MESSAGES[-1][1]


def test_cancelled_task_stores_nothing(settings_registered):
    bn.BackgroundTaskThread.cancel_on_start = True
    scenario, bv = scenario_view()
    task = plugin.analyze_heap_command(bv, scenario.base)
    assert task.cancelled and task.was_cancelled and task.report is None and task.finished
    assert bv.address_comments == {} and bv.reports == [] and task.progress == "Heap Lens: cancelled"
    with pytest.raises(KeyError):
        bv.query_metadata(bn_adapter.METADATA_REPORT)
    assert any(level == "warn" and "cancelled" in text for level, text in bn.LOG)
    assert bn.MESSAGES == []


def test_cancel_during_the_analysis(settings_registered, monkeypatch):
    scenario, bv = scenario_view()
    stages = []
    original = plugin.HeapTask._on_progress

    def spy(self, stage):
        stages.append(stage)
        if "free lists" in stage:
            self.cancelled = True
        return original(self, stage)

    monkeypatch.setattr(plugin.HeapTask, "_on_progress", spy)
    task = plugin.analyze_heap_command(bv, scenario.base)
    assert task.was_cancelled and task.report is None and bv.reports == []
    assert "walking the chunks" not in stages  # it stopped right there


def test_cancel_after_the_analysis(settings_registered, monkeypatch):
    scenario, bv = scenario_view()
    original = bn_adapter.analyze_view

    def finish_then_cancel(*args, **kwargs):
        result = original(*args, **kwargs)
        plugin.HeapTask.started_tasks[-1].cancelled = True
        return result

    monkeypatch.setattr(plugin.HeapTask, "started_tasks", [], raising=False)
    original_init = plugin.HeapTask.__init__

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        plugin.HeapTask.started_tasks.append(self)

    monkeypatch.setattr(plugin.HeapTask, "__init__", init)
    monkeypatch.setattr(bn_adapter, "analyze_view", finish_then_cancel)
    task = plugin.analyze_heap_command(bv, scenario.base)
    assert task.was_cancelled and task.report is None and bv.reports == []


def test_cancel_while_annotating(settings_registered, monkeypatch):
    scenario, bv = scenario_view()
    original = plugin.HeapTask._on_progress

    def spy(self, stage):
        if stage.startswith("writing comments"):
            self.cancelled = True
        return original(self, stage)

    monkeypatch.setattr(plugin.HeapTask, "_on_progress", spy)
    task = plugin.analyze_heap_command(bv, scenario.base)
    assert task.was_cancelled and task.annotated == 0 and bv.undo_log[-1] == "revert"
    assert bn_adapter.load_report(bv) is not None  # stored before the annotation started
    assert any(level == "warn" and "cancelled while annotating" in text and "undone" in text
               for level, text in bn.LOG)


def test_analysis_task_polls_cancel_during_the_version_search(settings_registered, monkeypatch):
    scenario, bv = scenario_view()
    stages = []
    original = plugin.HeapTask._on_progress

    def spy(self, stage):
        stages.append(stage)
        if stage.startswith("searching the view"):
            self.cancelled = True
        return original(self, stage)

    monkeypatch.setattr(plugin.HeapTask, "_on_progress", spy)
    task = plugin.analyze_heap_command(bv, scenario.base)
    assert task.was_cancelled and task.report is None and bv.reports == []
    assert any(stage.startswith("searching the view for the libc banner") for stage in stages)


def test_chunk_view_polls_cancel_during_the_version_search(settings_registered, monkeypatch):
    scenario, bv = scenario_view()
    stages = []
    original = plugin._CommandTask.check_cancel

    def spy(self, stage):
        stages.append(stage)
        if stage.startswith("searching the view"):
            self.cancelled = True
        return original(self, stage)

    monkeypatch.setattr(plugin._CommandTask, "check_cancel", spy)
    task = plugin.show_chunk_command(bv, scenario["t1"])
    assert task.was_cancelled and task.result is None and bv.reports == []
    assert any(stage.startswith("searching the view for the libc banner") for stage in stages)


def test_read_budget_setting(settings_registered):
    settings_registered.set_integer("heap_lens.maxReadBytes", 0x1000)
    scenario, bv = scenario_view()
    task = plugin.analyze_heap_command(bv, scenario.base)
    assert any("read budget" in note for note in task.report.notes)


def test_out_of_range_number_settings_are_clamped(settings_registered):
    # Binary Ninja keeps values outside the registered range; the analysis must still store and annotate.
    settings_registered.set_integer("heap_lens.maxComments", 20_000_000)
    settings_registered.set_integer("heap_lens.maxReadBytes", (1 << 62) + 1)
    scenario, bv = scenario_view()
    task = plugin.analyze_heap_command(bv, scenario.base)
    assert task.error is None and task.report is not None and task.annotated > 0


def test_last_reports_are_bounded(settings_registered):
    views = [scenario_view()[1] for _ in range(plugin._LAST_LIMIT + 3)]
    for view in views:
        plugin._remember(view, object())
    assert len(plugin._LAST) == plugin._LAST_LIMIT
    assert plugin._remembered(views[0]) is None and plugin._remembered(views[-1]) is not None

    class NoFile:
        file = None

    plugin._remember(NoFile(), "x")
    assert "x" in plugin._LAST.values()


def test_parse_error_type_is_shared():
    assert plugin.ParseError is ParseError


def test_all_arenas_task_needs_main_arena(settings_registered):
    _, bv = scenario_view()
    task = plugin.HeapTask(bv, "all arenas", all_arenas=True)
    task.start()
    assert task.error == "analysing all arenas needs main_arena" and "needs main_arena" in bn.MESSAGES[-1][1]


# --- the arena search runs in the background task --------------------------------------------------


def test_arena_search_runs_inside_the_task(settings_registered, monkeypatch):
    scenario, bv = scenario_view(symbol=False)
    original = bn_adapter.find_arena_for_heap
    seen = []

    def spy(view, heap_start, options=None, *, progress=None):
        seen.append((list(bn.BackgroundTaskThread.started), progress))
        return original(view, heap_start, options, progress=progress)

    monkeypatch.setattr(bn_adapter, "find_arena_for_heap", spy)
    task = plugin.analyze_heap_command(bv, scenario.base)
    (started, progress), = seen
    assert started == [task] and progress is not None  # the task was already running, with its progress
    assert task.arena_addr == scenario.arena.addr and task.report.issues == ()
    assert any("looking for the arena" in text for text in task.progress_history)
    assert not bn.PROMPTS


def test_arena_search_is_skipped_when_the_arena_is_known(settings_registered, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("the arena search must not run")

    monkeypatch.setattr(bn_adapter, "find_arena_for_heap", fail)
    scenario, bv = scenario_view()  # main_arena symbol
    assert plugin.analyze_heap_command(bv, scenario.base).find_arena is False
    threads, view = thread_view(symbol=False)  # a thread heap names its arena
    task = plugin.analyze_heap_command(view, threads.heap_infos[0])
    assert task.find_arena is True and task.report.arena_addr == threads.arena.addr
    unset = plugin.HeapTask(bv, "no heap", find_arena=True)
    assert unset._locate_arena(bn_adapter.options_from_settings(bv)) == ()


def test_cancel_during_the_arena_search(settings_registered, monkeypatch):
    scenario, bv = scenario_view(symbol=False)
    original = plugin.HeapTask._on_progress

    def cancel_in_search(self, stage):
        if "searching the view" in stage:
            self.cancelled = True
        return original(self, stage)

    monkeypatch.setattr(plugin.HeapTask, "_on_progress", cancel_in_search)
    task = plugin.analyze_heap_command(bv, scenario.base)
    assert task.was_cancelled and task.report is None and not bn.PROMPTS and bv.reports == []
    with pytest.raises(KeyError):
        bv.query_metadata(bn_adapter.METADATA_REPORT)


def test_cancel_before_the_arena_prompt(settings_registered, monkeypatch):
    scenario, bv = scenario_view(symbol=False)
    bv.find_next_data = lambda start, data, flags=None: None
    original = plugin.HeapTask._on_progress

    def cancel_at_prompt(self, stage):
        if stage == "asking for the arena":
            self.cancelled = True
        return original(self, stage)

    monkeypatch.setattr(plugin.HeapTask, "_on_progress", cancel_at_prompt)
    task = plugin.analyze_heap_command(bv, scenario.base)
    assert task.was_cancelled and not bn.PROMPTS


@pytest.mark.parametrize("ui, main, waits", [(True, False, 1), (True, True, 0), (False, False, 0)])
def test_arena_prompt_runs_on_the_main_thread(settings_registered, ui, main, waits):
    scenario, bv = scenario_view(symbol=False)
    bv.find_next_data = lambda start, data, flags=None: None  # the top-chunk search finds nothing
    bn.UI_STATE.update({"ui": ui, "main": main})
    bn.RESPONSES["address"] = [scenario.arena.addr]
    task = plugin.analyze_heap_command(bv, scenario.base)
    assert len(bn.MAIN_THREAD_WAIT_CALLS) == waits and bn.PROMPTS
    assert task.arena_addr == scenario.arena.addr and task.report.issues == ()


def test_arena_prompt_when_the_thread_check_fails(settings_registered, monkeypatch):
    scenario, bv = scenario_view(symbol=False)
    bv.find_next_data = lambda start, data, flags=None: None

    def broken():
        raise RuntimeError("no core")

    monkeypatch.setattr(bn, "is_main_thread", broken)
    plugin.analyze_heap_command(bv, scenario.base)
    assert bn.PROMPTS and len(bn.MAIN_THREAD_WAIT_CALLS) == 1


# --- inspections that walk no heap keep the heap-wide results ---------------------------------------


def test_tcache_inspection_keeps_the_heap_analysis(settings_registered, tmp_path):
    scenario = standard_heap()
    fast = scenario["fast"]
    scenario.heap.put(fast + 16, protect_ptr(fast + 16, fast))
    _, bv = scenario_view(scenario)
    heap_task = plugin.analyze_heap_command(bv, scenario.base)
    comments = dict(bv.address_comments)
    tagged = list(bv.tagged_addresses)
    assert fast in tagged and len(comments) == heap_task.annotated
    tcache_task = plugin.inspect_tcache_command(bv, scenario.tcache_addr)
    assert plugin.KEPT_NOTE in tcache_task.report.notes and tcache_task.report.walk is None
    assert "this inspection walked no heap" in bv.reports[-1][1]
    for addr, text in comments.items():
        assert set(text.splitlines()) <= set(bv.get_comment_at(addr).splitlines())
    assert set(tagged) <= set(bv.tagged_addresses)
    assert bn_adapter.load_report(bv)["chunk_count"] == len(heap_task.report.chunks)
    assert bn_adapter.load_inspection(bv)["tcache"] == scenario.tcache_addr
    shown = plugin.show_last_report_command(bv).result
    assert shown.startswith("# Heap Lens report\n") and plugin.SEPARATOR in shown
    wide, inspection = shown.split(plugin.SEPARATOR)
    assert f"{scenario.base:#x}" in wide and "double_free" in wide
    assert "tcache[0]" in inspection and "this inspection walked no heap" in inspection
    bn.RESPONSES["save"] = [str(tmp_path / "live.json")]
    plugin.export_report_command(bv)
    data = json.loads((tmp_path / "live.json").read_text(encoding="utf-8"))
    assert data["chunk_count"] == len(heap_task.report.chunks) and data["last_inspection"]["chunk_count"] == 0
    new_session()
    stored = plugin.show_last_report_command(bv).result
    assert stored.startswith("# Heap Lens report (stored)") and stored.count("# Heap Lens report (stored)") == 2
    bn.RESPONSES["save"] = [str(tmp_path / "stored.json")]
    plugin.export_report_command(bv)
    data = json.loads((tmp_path / "stored.json").read_text(encoding="utf-8"))
    assert data["last_inspection"]["tcache"] == scenario.tcache_addr
    # a heap-wide run replaces everything again and drops the inspection
    plugin.analyze_heap_command(bv, scenario.base)
    assert bn_adapter.load_inspection(bv) is None
    assert plugin.SEPARATOR not in plugin.show_last_report_command(bv).result


def test_tcache_inspection_without_an_earlier_analysis(settings_registered):
    scenario, bv = scenario_view()
    task = plugin.inspect_tcache_command(bv, scenario.tcache_addr)
    assert plugin.KEPT_NOTE not in task.report.notes and bn_adapter.load_inspection(bv) is None
    assert bn_adapter.load_report(bv)["tcache"] == scenario.tcache_addr
    shown = plugin.show_last_report_command(bv).result
    assert plugin.SEPARATOR not in shown and not any("no arena given" in note for note in task.report.notes)


def test_remember_tracks_the_last_heap_wide_result(settings_registered):
    scenario, bv = scenario_view()
    heap = plugin.analyze_heap_command(bv, scenario.base).report
    tcache = plugin.inspect_tcache_command(bv, scenario.tcache_addr).report
    assert plugin._remembered(bv) is tcache and plugin._remembered_wide(bv) is heap
    plugin._remember(bv, "something else")
    assert plugin._remembered_wide(bv) is None and plugin._view_key(bv) not in plugin._LAST_WIDE


# --- one analysis per view, and the views of one file kept apart ---------------------------------------


class _Unfinished:
    """Stands in for an analysis task that is still running."""

    finished = False


def test_only_one_analysis_runs_per_view(settings_registered):
    scenario, bv = scenario_view()
    busy = _Unfinished()
    plugin._RUNNING[plugin._view_key(bv)] = busy
    for start in (lambda: plugin.analyze_heap_command(bv, scenario.base), lambda: plugin.analyze_main_heap_command(bv),
                  lambda: plugin.analyze_all_arenas_command(bv),
                  lambda: plugin.inspect_arena_command(bv, scenario.arena.addr),
                  lambda: plugin.inspect_tcache_command(bv, scenario.tcache_addr)):
        assert start() is None and "already analysing this view" in bn.MESSAGES[-1][1]
    assert bn.BackgroundTaskThread.started == [] and plugin._RUNNING[plugin._view_key(bv)] is busy
    _, other = scenario_view()
    assert plugin.analyze_heap_command(other, scenario.base).report is not None  # another view is not blocked
    busy.finished = True  # the earlier analysis ended: a new one starts
    task = plugin.analyze_heap_command(bv, scenario.base)
    assert task is not None and task.report is not None and task.error is None
    assert plugin._view_key(bv) not in plugin._RUNNING  # removed again when it finished


def test_views_of_one_file_keep_their_own_results(settings_registered):
    scenario, elf = scenario_view()
    raw = bn.BinaryView(arch=bn.Architecture("x86_64", 8))
    raw.file = elf.file  # one file, two views: they share the session
    raw.view_type, elf.view_type = "Raw", "ELF"
    assert plugin._view_key(raw) != plugin._view_key(elf)
    task = plugin.analyze_heap_command(elf, scenario.base)
    assert plugin._remembered(elf) is task.report and plugin._remembered(raw) is None
    shown = plugin.show_last_report_command(raw)
    assert shown.result is None and "No Heap Lens report" in bn.MESSAGES[-1][1]
    assert plugin.show_last_report_command(elf).result.startswith("# Heap Lens report\n")


def test_clear_annotations_never_interleaves_with_an_analysis(settings_registered, monkeypatch):
    scenario, bv = scenario_view()
    key = plugin._view_key(bv)
    plugin._RUNNING[key] = _Unfinished()  # an analysis of this view is still storing and annotating
    assert plugin.remove_annotations_command(bv) is None and "already analysing this view" in bn.MESSAGES[-1][1]
    assert bn.BackgroundTaskThread.started == []
    plugin._RUNNING.pop(key)
    seen = []
    original = bn_adapter.clear_annotations

    def clear(view, check_cancel=None):
        seen.append(plugin._RUNNING.get(key))
        seen.append(plugin.analyze_heap_command(view, scenario.base))  # refused while the clear runs
        return original(view, check_cancel)

    monkeypatch.setattr(bn_adapter, "clear_annotations", clear)
    task = plugin.remove_annotations_command(bv)
    assert task is not None and task.error is None and seen == [task, None]
    assert key not in plugin._RUNNING  # removed again when it finished
