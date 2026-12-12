"""Load the plugin the way Binary Ninja does: the repository folder imported as a package.

The install folder name is chosen by the extension manager, so the entry
point is imported under a random package name here.  Any absolute import of
the inner package would either fail or load a second copy under the plain
name, which these tests detect.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import uuid

import binaryninja as bn
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKAGE_DIR = next(
    entry.name for entry in os.scandir(ROOT) if entry.is_dir() and os.path.isfile(os.path.join(entry.path, "plugin.py"))
)


def _load_entry(name: str):
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(ROOT, "__init__.py"), submodule_search_locations=[ROOT]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _unload(name: str) -> None:
    for module_name in [m for m in sys.modules if m == name or m.startswith(name + ".")]:
        del sys.modules[module_name]


def _plain_package_modules():
    return {m for m in sys.modules if m == PACKAGE_DIR or m.startswith(PACKAGE_DIR + ".")}


def test_entry_point_registers_under_a_random_package_name():
    name = "bnplugin_" + uuid.uuid4().hex[:12]
    before = _plain_package_modules()
    try:
        _load_entry(name)
        plugin = sys.modules[f"{name}.{PACKAGE_DIR}.plugin"]
        assert f"{name}.{PACKAGE_DIR}.bn_adapter" in sys.modules
        for core_module in ("analysis", "arena", "bins", "checks", "chunk", "memory", "params", "report",
                            "safe_linking"):
            assert f"{name}.{PACKAGE_DIR}.core.{core_module}" in sys.modules, core_module
        assert _plain_package_modules() == before

        names = [command.name for command in bn.PluginCommand.registered]
        assert names == [entry[1] for entry in plugin.COMMANDS]
        assert names == [
            "Heap Lens\\Analyze Heap Starting Here",
            "Heap Lens\\Analyze Main Heap",
            "Heap Lens\\Analyze All Arenas",
            "Heap Lens\\Inspect Arena (malloc_state) Here",
            "Heap Lens\\Inspect tcache_perthread_struct Here",
            "Heap Lens\\Show Chunk Header Here",
            "Heap Lens\\Show Chunk for User Pointer Here",
            "Heap Lens\\Show Last Report",
            "Heap Lens\\Export Last Report as JSON...",
            "Heap Lens\\Clear Annotations",
        ]
        assert set(bn.Settings.schema) == {key for key, _ in plugin.SETTINGS}
        assert bn.Settings.rejected == []

        # a second call is a no-op
        assert plugin.register() is False
        assert [command.name for command in bn.PluginCommand.registered] == names
    finally:
        _unload(name)


def test_two_independent_loads_do_not_share_state():
    first, second = ("bnplugin_" + uuid.uuid4().hex[:12] for _ in range(2))
    try:
        _load_entry(first)
        _load_entry(second)
        assert len(bn.PluginCommand.registered) == 20  # each copy registers once
        assert sys.modules[f"{first}.{PACKAGE_DIR}.plugin"].register() is False
        assert sys.modules[f"{second}.{PACKAGE_DIR}.plugin"].register() is False
        assert len(bn.PluginCommand.registered) == 20
    finally:
        _unload(first)
        _unload(second)


def test_registered_commands_run_through_the_loaded_copy():
    name = "bnplugin_" + uuid.uuid4().hex[:12]
    try:
        _load_entry(name)
        bv = bn.BinaryView(b"\x00" * 8 + (0x21).to_bytes(8, "little") + b"\x00" * 16, start=0x1000)
        command = next(c for c in bn.PluginCommand.registered if c.name.endswith("Show Chunk Header Here"))
        assert command.is_valid(bv, 0x1000) and not command.is_valid(None, 0x1000)
        task = command.action(bv, 0x1000)  # the work runs in a background task (synchronous in the fake)
        assert task.error is None and "| size | 0x20 (raw 0x21) |" in task.result
        remove = next(c for c in bn.PluginCommand.registered if c.name.endswith("Clear Annotations"))
        assert remove.action(bv).result == 0
    finally:
        _unload(name)


def test_entry_point_swallows_import_error_without_binary_ninja(monkeypatch):
    name = "bnplugin_" + uuid.uuid4().hex[:12]
    monkeypatch.setitem(sys.modules, "binaryninja", None)  # makes "import binaryninja" raise ImportError
    try:
        module = _load_entry(name)
        assert module.__name__ == name
        assert bn.PluginCommand.registered == []
    finally:
        _unload(name)


def test_entry_point_logs_and_raises_a_broken_plugin_module(monkeypatch):
    """A missing module inside the plugin must not make it vanish silently."""
    name = "bnplugin_" + uuid.uuid4().hex[:12]
    monkeypatch.setitem(sys.modules, f"{name}.{PACKAGE_DIR}.core.report", None)  # importing it now fails
    try:
        with pytest.raises(ImportError):
            _load_entry(name)
        assert any(level == "error" and "Heap Lens could not be loaded" in text for level, text in bn.LOG)
        assert bn.PluginCommand.registered == []
    finally:
        _unload(name)
