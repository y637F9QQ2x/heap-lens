"""Binary Ninja glue: turns views into core models and writes results back.

This is the only module besides :mod:`.plugin` that imports
``binaryninja``.  Memory is read on demand, page by page, through
``BinaryView.read`` (:class:`~.core.memory.PagedMemory`), so links into any
readable segment can be followed and an unreadable page only leaves a hole.
Writing is limited to address comments (marked with :data:`COMMENT_MARKER`
so they can be removed again), data tags of the :data:`TAG_TYPE` type,
optionally the glibc structure types, and view metadata.  Stored metadata is
read tolerantly: unreadable values and reports in another format are
ignored.
"""

from __future__ import annotations

import contextlib
import json
import math
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import binaryninja

from .core.analysis import AnalysisOptions, ArenaSet, HeapReport, analyze_arenas, analyze_heap, locate_arena_by_top
from .core.bins import MAX_CHAIN_LIMIT
from .core.cdecls import STRUCT_NAMES, c_declarations
from .core.chunk import MAX_CHUNKS_LIMIT, WALK_END, Chunk, parse_chunk, read_chunk as core_read_chunk, walk_heap
from .core.chunkview import ChunkView, inspect_chunk
from .core.errors import AnalysisCancelled, ParseError
from .core.heaps import heap_for_ptr, read_heap_info
from .core.memory import ByteReader, Memory, PagedMemory
from .core.params import (
    DEFAULT_GLIBC,
    DEFAULT_PAGE_SIZE,
    TCACHE_BINS_LIMIT,
    TCACHE_COUNT_LIMIT,
    HeapParams,
    check_page_size,
    format_glibc_version,
    parse_glibc_version,
)
from .core.progress import as_ticker
from .core.report import REPORT_FORMAT, annotations_for, annotations_for_set, arena_set_to_dict, report_to_dict
from .core.version import BANNER_MARKER, LIBC_PATH_MARKER, version_from_banner, version_from_path

__all__ = [
    "COMMENT_MARKER",
    "DEFAULT_MAX_READ",
    "LEGACY_SETTINGS_GROUP",
    "METADATA_ANNOTATED",
    "METADATA_INSPECTION",
    "METADATA_KEYS",
    "METADATA_REPORT",
    "METADATA_TAGGED",
    "METADATA_TYPED",
    "METADATA_TYPEDEFS",
    "SETTINGS_GROUP",
    "STATE_VERSION",
    "TAG_TYPE",
    "AnnotateResult",
    "StoredLayout",
    "analyze_view",
    "analyze_view_arenas",
    "annotate",
    "apply_types",
    "arena_setting",
    "chunk_view_options",
    "clear_annotations",
    "default_alignment",
    "detect_glibc_version",
    "detect_glibc_version_cached",
    "find_arena_for_heap",
    "find_global_max_fast",
    "find_main_arena",
    "find_mp",
    "has_heap_wide_report",
    "inspect_chunk_at",
    "is_partial",
    "legacy_key",
    "load_inspection",
    "load_report",
    "looks_like_thread_heap",
    "migrate_settings",
    "migrate_view_settings",
    "migrate_view_state",
    "options_from_settings",
    "parse_address_text",
    "read_chunk",
    "read_memory",
    "readable_span",
    "report_meta",
    "resolve_arena_address",
    "setting",
    "setting_changed_since",
    "show_report",
    "store_report",
    "stored_layout",
    "supported_view",
    "tcache_from_selection",
    "trim_oldest",
    "view_endianness",
    "view_memory",
    "view_pointer_size",
    "write_report_meta",
]

COMMENT_MARKER = "[heap-lens]"
SETTINGS_GROUP = "heap_lens"
"""The settings group, and the prefix of every settings key and view metadata key."""
LEGACY_SETTINGS_GROUP = "heaplens"
"""The group and prefix release 1.0.0 used; what it stored there is carried over (see :func:`legacy_key`)."""
STATE_VERSION = 1
"""Version of the documents Heap Lens keeps in view metadata besides the reports (which carry ``format``)."""
METADATA_REPORT = "heap_lens.report"
METADATA_INSPECTION = "heap_lens.inspection"
METADATA_ANNOTATED = "heap_lens.annotated"
METADATA_TAGGED = "heap_lens.tagged"
METADATA_TYPED = "heap_lens.typed"
METADATA_TYPEDEFS = "heap_lens.typedefs"
"""``{"version": 1, "types": {type name: C source}}``: the structure types Heap Lens itself defined."""
METADATA_REPORT_META = "heap_lens.report_meta"
"""``{"version": 1, "format": n, "heap_wide": bool}``: a small hint about the stored report.

Written next to every report :func:`store_report` saves, so the main thread
need not convert the whole report before the Export dialog.  It is only a
hint: decisions about the report (:func:`has_heap_wide_report`) are read
from the report itself, which also corrects or drops a stale hint, and a
missing or unreadable one (views saved by an older Heap Lens) falls back to
the report.
"""
METADATA_KEYS = (METADATA_REPORT, METADATA_INSPECTION, METADATA_ANNOTATED, METADATA_TAGGED, METADATA_TYPED,
                 METADATA_TYPEDEFS)
ADDRESS_KEYS = (METADATA_ANNOTATED, METADATA_TAGGED, METADATA_TYPED)
"""Keys holding ``{"version": 1, "addresses": [...]}`` (release 1.0.0 stored a plain list)."""
TAG_TYPE = "Heap Lens issue"
TAG_ICON = "HL"
DEFAULT_MAX_READ = 256 * 1024 * 1024
ARENA_SYMBOLS = ("main_arena",)
MP_SYMBOLS = ("mp_",)
GLOBAL_MAX_FAST_SYMBOLS = ("global_max_fast",)
MAX_VERSION_HITS = 8
HIT_WINDOW = 8 << 20
"""Bytes one ``find_all_data`` call searches, so that Cancel is polled between short C-level searches."""
SUPPORTED_GLIBC = tuple(f"2.{minor}" for minor in range(17, 45))
DETECTION_CACHE_LIMIT = 16
SETTING_VERSION_SOURCE = "setting heap_lens.glibcVersion"
LEGACY_SETTING_VERSION_SOURCE = "setting heaplens.glibcVersion"
"""How reports stored by release 1.0.0 name the same setting."""
# session id -> (view extent fingerprint at detection time, detection result)
_DETECTED: Dict[int, Tuple[Tuple[int, int, int], Optional[Tuple[Tuple[int, int], str]]]] = {}
MIGRATION_CACHE_LIMIT = 64
# (session id, view type) of the views whose metadata migrate_view_state() already looked at in this session
_MIGRATED: Dict[Tuple[int, str], bool] = {}

Result = Union[HeapReport, ArenaSet]


# ---------------------------------------------------------------------------
# view properties and settings
# ---------------------------------------------------------------------------


def view_pointer_size(bv: Any) -> int:
    """Pointer size of the view's architecture (falls back to ``bv.address_size``)."""
    arch = getattr(bv, "arch", None)
    size = getattr(arch, "address_size", None) if arch is not None else None
    if not size:
        size = getattr(bv, "address_size", None)
    if size not in (4, 8):
        raise ParseError(f"unsupported address size {size!r}; Heap Lens handles 32- and 64-bit targets")
    return int(size)


def view_endianness(bv: Any) -> str:
    big = getattr(getattr(binaryninja, "Endianness", None), "BigEndian", None)
    value = getattr(bv, "endianness", None)
    if value is None:
        value = getattr(getattr(bv, "arch", None), "endianness", None)
    return "big" if big is not None and value == big else "little"


def supported_view(bv: Any) -> bool:
    """True for views whose pointer size Heap Lens understands."""
    if bv is None:
        return False
    try:
        view_pointer_size(bv)
    except ParseError:
        return False
    return True


def _arch_name(bv: Any) -> str:
    return str(getattr(getattr(bv, "arch", None), "name", "") or "").lower()


def default_alignment(bv: Any, ptrsize: int, glibc_version: Tuple[int, int]) -> int:
    """``MALLOC_ALIGNMENT`` glibc uses for the view's architecture.

    glibc's generic definition is ``max(2 * SIZE_SZ, __alignof__(long
    double))``; i386 defines 16 explicitly (glibc 2.26+).  Among 32-bit
    targets that gives 16 for i386 (2.26+), 32-bit PowerPC (128-bit long
    double; 2.26+, earlier releases kept 8 for ABI compatibility) and RV32
    (128-bit long double); every other target uses ``2 * SIZE_SZ``.
    """
    return _default_alignment(bv, ptrsize, glibc_version)[0]


def _default_alignment(bv: Any, ptrsize: int, glibc_version: Tuple[int, int]) -> Tuple[int, str]:
    if ptrsize == 4:
        name = _arch_name(bv)
        if name in ("x86", "i386", "i686") and glibc_version >= (2, 26):
            return 16, f"default for {name} with glibc 2.26+"
        if (name.startswith("ppc") or name.startswith("powerpc")) and "64" not in name and glibc_version >= (2, 26):
            return 16, f"default for 32-bit PowerPC ({name}) with glibc 2.26+: 128-bit long double"
        if name.startswith("rv32") or name.startswith("riscv32"):
            return 16, f"default for RV32 ({name}): 128-bit long double"
    return 2 * ptrsize, "default: twice the pointer size"


def setting(key: str, kind: str, default: Any, bv: Any = None, settings: Any = None) -> Any:
    """Read one setting, falling back to ``default`` when it is not registered."""
    store = settings if settings is not None else binaryninja.Settings()
    if not store.contains(key):
        return default
    if kind == "bool":
        return bool(store.get_bool(key, bv))
    if kind == "int":
        return int(store.get_integer(key, bv))
    return str(store.get_string(key, bv))


def legacy_key(key: str) -> str:
    """The name release 1.0.0 used for a settings or metadata ``key`` (``heap_lens.x`` -> ``heaplens.x``)."""
    group, dot, name = key.partition(".")
    return f"{LEGACY_SETTINGS_GROUP}.{name}" if dot and group == SETTINGS_GROUP else key


_SETTERS = {"boolean": "set_bool", "number": "set_integer", "string": "set_string"}
_SCOPES = ("SettingsUserScope", "SettingsProjectScope", "SettingsResourceScope")


def _scope_values(settings: Any, scope: Any, resource: Any = None) -> Dict[str, Any]:
    """The values saved in one settings scope (empty when they cannot be read)."""
    try:
        raw = settings.serialize_settings(resource, scope)
        data = json.loads(raw) if raw else {}
    except Exception:  # an unreadable scope simply has nothing to carry over
        return {}
    return data if isinstance(data, dict) else {}


def _saved(data: Dict[str, Any], key: str) -> Tuple[bool, Any]:
    """``(found, value)`` of ``key`` in a flat or a group-nested settings document."""
    if key in data:
        return True, data[key]
    node: Any = data
    for part in key.split("."):
        if not isinstance(node, dict) or part not in node:
            return False, None
        node = node[part]
    return True, node


def _carried_value(properties: Dict[str, Any], value: Any) -> Any:
    """``value`` converted for a setting with ``properties``, or ``None`` when it does not fit."""
    kind = properties.get("type")
    if kind == "boolean":
        return value if isinstance(value, bool) else None
    if kind == "string":
        if not isinstance(value, str):
            return None
        return value if "enum" not in properties or value in properties["enum"] else None
    if kind != "number" or isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    number = int(value)
    return _clamp(number, int(properties.get("minValue", number)), int(properties.get("maxValue", number)))


def migrate_settings(definitions: Sequence[Tuple[str, Dict[str, Any]]], scope_name: str, *, resource: Any = None,
                     settings: Any = None) -> List[str]:
    """Carry values saved under the keys of release 1.0.0 (``heaplens.*``) over to the current keys.

    For each ``(key, properties)`` in ``definitions`` whose scope ``scope_name``
    is not ignored: a value saved in that scope under :func:`legacy_key` is
    copied to ``key`` unless ``key`` already has a value there, so running it
    again changes nothing.  Values of the wrong type are skipped (with a log
    line) and numbers are clamped to the setting's range.  The old entries
    stay where they are.  ``resource`` is the view for the project and
    resource scopes.  Returns the keys written.
    """
    if scope_name not in _SCOPES:
        raise ParseError(f"unknown settings scope {scope_name!r}")
    scope = getattr(getattr(binaryninja, "SettingsScope", None), scope_name, None)
    if scope is None:
        return []
    store = settings if settings is not None else binaryninja.Settings()
    saved = _scope_values(store, scope, resource)
    written: List[str] = []
    for key, properties in definitions:
        if scope_name in properties.get("ignore", ()) or _saved(saved, key)[0]:
            continue
        found, value = _saved(saved, legacy_key(key))
        if not found:
            continue
        value = _carried_value(properties, value)
        if value is None:
            binaryninja.log_warn(f"Heap Lens: ignored the old setting {legacy_key(key)} (unexpected value)")
            continue
        try:
            done = getattr(store, _SETTERS[properties["type"]])(key, value, resource, scope)
        except Exception:  # a setting that cannot be written is left at its default
            done = False
        if done:
            written.append(key)
    if written:
        binaryninja.log_info(f"Heap Lens: kept {len(written)} setting(s) saved by an older version "
                             f"({', '.join(written)})")
    return written


def migrate_view_settings(bv: Any, definitions: Sequence[Tuple[str, Dict[str, Any]]],
                          settings: Any = None) -> List[str]:
    """:func:`migrate_settings` for the resource scope of ``bv`` (its database) and its project scope."""
    written: List[str] = []
    for scope_name in ("SettingsResourceScope", "SettingsProjectScope"):
        written += migrate_settings(definitions, scope_name, resource=bv, settings=settings)
    return written


def trim_oldest(store: Dict[Any, Any], limit: int) -> None:
    """Drop the oldest entries of ``store`` until it holds at most ``limit``.

    Worker threads of different views share these caches without a lock: an
    entry another thread already removed, or a change during ``iter()``, is
    not an error here.
    """
    while len(store) > limit:
        try:
            oldest = next(iter(store))
        except StopIteration:
            return
        except RuntimeError:  # changed size during iteration: look again
            continue
        store.pop(oldest, None)


def _clamp(value: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, value))


def _search_spans(bv: Any, start: int, end: int) -> List[Tuple[int, int]]:
    """The readable parts of ``[start, end)``, adjacent segments merged, lowest first."""
    try:
        spans = sorted(readable_spans(bv))
    except Exception:  # an unreadable segment list: search the whole view range
        spans = [(start, end)]
    merged: List[Tuple[int, int]] = []
    for lo, hi in spans:
        lo, hi = max(lo, start), min(hi, end)
        if lo >= hi:
            continue
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return merged


def _windowed_hits(bv: Any, finder: Callable[..., Any], marker: bytes, *, limit: int,
                   skip: Optional[Tuple[int, int]], ticker: Any, stage: str) -> Iterator[int]:
    """:func:`_hits` with ``find_all_data``: one bounded search per :data:`HIT_WINDOW` bytes.

    A window searches ``[position, stop + len(marker) - 1)`` and keeps the
    matches that start in ``[position, stop)``, so a match across a window
    boundary is found once.  ``ticker`` is told the progress before every
    window and raises :class:`~.core.errors.AnalysisCancelled` on Cancel.
    """
    start = int(getattr(bv, "start", 0) or 0)
    end = int(getattr(bv, "end", 0) or 0)
    overlap = len(marker) - 1
    count = searched = 0
    for span_start, span_end in _search_spans(bv, start, end):
        position = span_start
        while position < span_end and count < limit:
            if skip is not None and skip[0] <= position < skip[1]:
                position = skip[1]
                continue
            stop = min(position + HIT_WINDOW, span_end)
            if skip is not None and position < skip[0] < stop:
                stop = skip[0]
            ticker.report(f"{stage} ({searched >> 20} MiB searched)")
            found: List[int] = []
            want = limit - count
            low = position

            def on_match(addr: Any, _data: Any, low: int = low, stop: int = stop, found: List[int] = found,
                         want: int = want) -> bool:
                if isinstance(addr, int) and not isinstance(addr, bool) and low <= addr < stop:
                    found.append(addr)
                return len(found) < want

            try:
                finder(position, min(stop + overlap, span_end), marker, match_callback=on_match)
            except Exception:  # a failed search simply finds nothing
                return
            for addr in sorted(set(found))[:want]:
                yield addr
                count += 1
            searched += stop - position
            position = stop


def _hits(bv: Any, marker: bytes, *, limit: int = MAX_VERSION_HITS,
          skip: Optional[Tuple[int, int]] = None, progress: Optional[Callable[[str], object]] = None,
          stage: str = "searching the view") -> Iterator[int]:
    """Addresses of ``marker`` in the view, lowest first, at most ``limit``.

    Hits inside ``skip`` (``[start, end)``) are passed over without counting
    toward ``limit``: the search continues at ``skip``'s end.  With
    ``find_all_data`` (Binary Ninja) the view is searched in bounded windows
    and ``progress`` (told the stage, a false result cancels) is polled
    between them; ``find_next_data``, which scans to the end of the view in
    one call, is used only by objects without it.
    """
    ticker = as_ticker(progress)
    finder_all = getattr(bv, "find_all_data", None)
    if callable(finder_all):
        yield from _windowed_hits(bv, finder_all, marker, limit=limit, skip=skip, ticker=ticker, stage=stage)
        return
    finder = getattr(bv, "find_next_data", None)
    if not callable(finder):
        return
    position = int(getattr(bv, "start", 0) or 0)
    end = int(getattr(bv, "end", 0) or 0)
    count = 0
    while count < limit:
        ticker.report(stage)
        try:
            found = finder(position, marker)
        except Exception:  # a failed search simply finds nothing
            return
        if found is None or not isinstance(found, int) or found < position or (end and found >= end):
            return
        if skip is not None and skip[0] <= found < skip[1]:
            position = skip[1]  # beyond found, so the search always moves on
            continue
        yield found
        count += 1
        position = found + 1


def _read_only_segment(bv: Any, addr: int) -> bool:
    """True when ``addr`` lies in a segment that is not writable (libc's read-only data)."""
    try:
        segment = bv.get_segment_at(addr)
    except Exception:  # an unknown segment proves nothing
        return False
    return segment is not None and not getattr(segment, "writable", True)


def detect_glibc_version(bv: Any, *, progress: Optional[Callable[[str], object]] = None
                         ) -> Optional[Tuple[Tuple[int, int], str]]:
    """glibc version announced in the view (libc banner, else a ``libc-2.NN.so`` file name).

    A version string in a read-only segment (libc's ``.rodata``) is used at
    once.  Strings in writable memory, which a process can plant, or in a view
    without segments are used only when they all name the same version;
    otherwise the version is not trusted (``None``, with a warning) and the
    analysis corrects its default from the data.  File names are searched
    only when no banner names a version.  ``progress`` is polled while the
    view is searched; when it returns a false value
    :class:`~.core.errors.AnalysisCancelled` is raised.
    """
    has_segments = bool(list(getattr(bv, "segments", None) or []))
    for marker, parse, what in ((BANNER_MARKER, version_from_banner, "libc banner"),
                                (LIBC_PATH_MARKER, version_from_path, "libc file name")):
        collected: List[Tuple[Tuple[int, int], int]] = []
        for addr in _hits(bv, marker, progress=progress, stage=f"searching the view for the {what}"):
            try:
                data = bytes(bv.read(addr, 256) or b"")
            except Exception:
                continue
            version = parse(data)
            if version is None:
                continue
            if has_segments and _read_only_segment(bv, addr):
                return version, f"{what} at {addr:#x}"
            collected.append((version, addr))
        if not collected:
            continue
        if len({version for version, _ in collected}) == 1:
            version, addr = collected[0]
            return version, f"{what} at {addr:#x}"
        shown = ", ".join(f"{format_glibc_version(version)} at {addr:#x}" for version, addr in collected)
        binaryninja.log_warn(f"Heap Lens: libc version strings in the view disagree ({shown}); the version is not "
                             f"trusted")
        return None
    return None


def _session_key(bv: Any) -> Optional[int]:
    session = getattr(getattr(bv, "file", None), "session_id", None)
    return session if isinstance(session, int) and not isinstance(session, bool) else None


def _view_extent(bv: Any) -> Tuple[int, int, int]:
    """A cheap fingerprint of the view's mapped extent: start, end and segment count."""
    def number(value: Any) -> int:
        try:
            return int(value or 0)
        except (TypeError, ValueError):
            return 0

    try:
        segments = len(list(getattr(bv, "segments", None) or []))
    except Exception:  # an unreadable segment list counts as none
        segments = 0
    return number(getattr(bv, "start", 0)), number(getattr(bv, "end", 0)), segments


def detect_glibc_version_cached(bv: Any, *, progress: Optional[Callable[[str], object]] = None
                                ) -> Optional[Tuple[Tuple[int, int], str]]:
    """:func:`detect_glibc_version`, searched once per view session (for the interactive chunk view).

    The search runs again when the view's mapped extent (start, end or
    number of segments) changed since the cached result, so a banner mapped
    in later (a new segment, a loaded file) is found without reopening the
    view; that includes an earlier "nothing found" result.
    """
    key = _session_key(bv)
    extent = _view_extent(bv)
    cached = _DETECTED.get(key) if key is not None else None
    if cached is not None and cached[0] == extent:
        return cached[1]
    found = detect_glibc_version(bv, progress=progress) if progress is not None else detect_glibc_version(bv)
    if key is not None:
        _DETECTED.pop(key, None)  # re-inserted last: the newest entry is evicted last
        _DETECTED[key] = (extent, found)
        trim_oldest(_DETECTED, DETECTION_CACHE_LIMIT)
    return found


def options_from_settings(
    bv: Any,
    settings: Any = None,
    *,
    detect: bool = True,
    detector: Optional[Callable[..., Optional[Tuple[Tuple[int, int], str]]]] = None,
    progress: Optional[Callable[[str], object]] = None,
) -> AnalysisOptions:
    """Build :class:`~.core.analysis.AnalysisOptions` from the view and the ``heap_lens.*`` settings.

    With ``detect`` and ``heap_lens.glibcVersion`` ``auto`` the version is
    searched for in the view with ``detector`` (default
    :func:`detect_glibc_version`), which polls ``progress`` when it is given.
    """
    ptrsize = view_pointer_size(bv)
    endian = view_endianness(bv)
    notes: List[str] = []
    text = setting("heap_lens.glibcVersion", "str", "auto", bv, settings).strip()
    version = DEFAULT_GLIBC
    trust = False
    source = (f"default {format_glibc_version(DEFAULT_GLIBC)}: no version string was found in the view; set "
              f"heap_lens.glibcVersion to fix it")
    if text and text.lower() != "auto":
        try:
            version = parse_glibc_version(text)
            trust, source = True, SETTING_VERSION_SOURCE
        except ParseError as exc:
            message = (f"heap_lens.glibcVersion {text!r} is not a glibc version ({exc}); the version was detected "
                       f"instead")
            binaryninja.log_warn(f"Heap Lens: {message}")
            notes.append(message)
    if not trust and detect:
        search = detector or detect_glibc_version
        found = search(bv, progress=progress) if progress is not None else search(bv)
        if found is not None:
            version, where = found
            trust, source = True, where
    mode = setting("heap_lens.safeLinking", "str", "auto", bv, settings).strip().lower()
    safe_linking = {"on": True, "off": False}.get(mode)
    alignment = setting("heap_lens.mallocAlignment", "int", 0, bv, settings)
    alignment_source = "setting heap_lens.mallocAlignment"
    if alignment:
        try:
            HeapParams(ptrsize=ptrsize, malloc_alignment=alignment)
        except ParseError as exc:
            message = f"heap_lens.mallocAlignment {alignment} is invalid ({exc}); the architecture default is used"
            binaryninja.log_warn(f"Heap Lens: {message}")
            notes.append(message)
            alignment = 0
    if not alignment:
        alignment, alignment_source = _default_alignment(bv, ptrsize, version)
    max_chunks = _clamp(setting("heap_lens.maxChunks", "int", 100_000, bv, settings), 1, MAX_CHUNKS_LIMIT)
    max_chain = _clamp(setting("heap_lens.maxChainLength", "int", 100_000, bv, settings), 1, MAX_CHAIN_LIMIT)
    tcache_bins = setting("heap_lens.tcacheBins", "int", 0, bv, settings)
    tcache_count = setting("heap_lens.tcacheCount", "int", 0, bv, settings)
    page_size = setting("heap_lens.pageSize", "int", DEFAULT_PAGE_SIZE, bv, settings)
    try:
        page_size = check_page_size(page_size)
    except ParseError as exc:
        notes.append(f"heap_lens.pageSize {page_size} is invalid ({exc}); 4096 is used")
        page_size = DEFAULT_PAGE_SIZE
    heap_max = setting("heap_lens.heapMaxSize", "int", 0, bv, settings)
    if heap_max and (heap_max < (1 << 16) or heap_max > (1 << 40) or heap_max & (heap_max - 1)):
        notes.append(f"heap_lens.heapMaxSize {heap_max:#x} is not a power of two from 64 KiB to 1 TiB; the default "
                     f"is used")
        heap_max = 0
    return AnalysisOptions(
        ptrsize=ptrsize,
        endian=endian,
        glibc_version=version,
        malloc_alignment=alignment,
        safe_linking=safe_linking,
        max_chunks=max_chunks,
        max_chain=max_chain,
        tcache_bins=_clamp(tcache_bins, 1, TCACHE_BINS_LIMIT) if tcache_bins > 0 else None,
        tcache_count=_clamp(tcache_count, 1, TCACHE_COUNT_LIMIT) if tcache_count > 0 else None,
        page_size=page_size,
        heap_max_size=heap_max or None,
        trust_version=trust,
        version_source=source,
        alignment_source=alignment_source,
        setting_notes=tuple(notes),
    )


# ---------------------------------------------------------------------------
# reading memory
# ---------------------------------------------------------------------------


def readable_span(bv: Any, addr: int) -> Optional[Tuple[int, int]]:
    """``(start, end)`` of the readable segment holding ``addr``.

    Views without segments (raw files) use the whole view range.
    """
    if not isinstance(addr, int) or addr < 0:
        return None
    segments = list(getattr(bv, "segments", None) or [])
    if segments:
        segment = bv.get_segment_at(addr)
        if segment is None or not segment.readable:
            return None
        return int(segment.start), int(segment.end)
    start, end = int(bv.start), int(bv.end)
    if start <= addr < end:
        return start, end
    return None


def readable_spans(bv: Any) -> List[Tuple[int, int]]:
    """Every readable segment of the view (the whole view range when it has no segments)."""
    segments = list(getattr(bv, "segments", None) or [])
    if segments:
        return [(int(segment.start), int(segment.end)) for segment in segments if segment.readable]
    start, end = int(bv.start), int(bv.end)
    return [(start, end)] if end > start else []


def view_memory(bv: Any, *, max_bytes: int = DEFAULT_MAX_READ) -> PagedMemory:
    """Demand-paged memory over every readable segment of ``bv`` (at most ``max_bytes`` read)."""

    def fetch(addr: int, size: int) -> bytes:
        return bytes(bv.read(addr, size) or b"")

    return PagedMemory(readable_spans(bv), fetch, page_size=4096, max_bytes=max(0, int(max_bytes)))


def read_memory(bv: Any, spans: Sequence[Tuple[int, int]], *, max_bytes: int = DEFAULT_MAX_READ) -> Memory:
    """Read ``(start, end)`` spans from the view into a :class:`~.core.memory.Memory` (eager, for tools and tests).

    At most ``max_bytes`` are read in total; short reads keep what the view
    returned.
    """
    regions: List[Tuple[int, bytes]] = []
    budget = max(0, int(max_bytes))
    for start, end in spans:
        if budget <= 0:
            break
        length = min(end - start, budget)
        if length <= 0:
            continue
        data = bytes(bv.read(start, length) or b"")[:length]
        budget -= len(data)
        if data:
            regions.append((start, data))
    return Memory(regions)


def _symbol(bv: Any, names: Sequence[str]) -> Optional[int]:
    for name in names:
        symbol = bv.get_symbol_by_raw_name(name)
        if symbol is None:
            matches = bv.get_symbols_by_name(name)
            symbol = matches[0] if matches else None
        if symbol is not None:
            return int(symbol.address)
    return None


def find_main_arena(bv: Any) -> Optional[int]:
    """Address of the ``main_arena`` symbol, if the view has it."""
    return _symbol(bv, ARENA_SYMBOLS)


def find_mp(bv: Any) -> Optional[int]:
    """``mp_`` (``struct malloc_par``): the ``heap_lens.mpAddress`` setting, else the symbol."""
    text = setting("heap_lens.mpAddress", "str", "", bv)
    if text.strip():
        value = parse_address_text(text)
        if value is not None:
            return value
        binaryninja.log_warn(f"Heap Lens: ignoring invalid heap_lens.mpAddress {text!r}")
    return _symbol(bv, MP_SYMBOLS)


def find_global_max_fast(bv: Any) -> Optional[int]:
    """Address of the ``global_max_fast`` variable, if the view has the symbol."""
    return _symbol(bv, GLOBAL_MAX_FAST_SYMBOLS)


def parse_address_text(text: str) -> Optional[int]:
    """Parse ``"0x7ffff7e19c80"``/decimal text; ``None`` for empty or invalid input."""
    value = (text or "").strip().replace("_", "").replace("`", "")
    if not value:
        return None
    try:
        number = int(value, 16) if value.lower().startswith("0x") else int(value, 10)
    except ValueError:
        return None
    return number if 0 <= number <= (1 << 64) - 1 else None


def arena_setting(bv: Any) -> Optional[int]:
    """The ``heap_lens.arenaAddress`` setting, when it holds a valid address."""
    text = setting("heap_lens.arenaAddress", "str", "", bv)
    if text.strip():
        value = parse_address_text(text)
        if value is not None:
            return value
        binaryninja.log_warn(f"Heap Lens: ignoring invalid heap_lens.arenaAddress {text!r}")
    return None


ARENA_PROMPT = ("main_arena was not found in this view. Enter the address of the malloc_state (for example "
                "main_arena), or cancel to continue without an arena")


def resolve_arena_address(bv: Any, *, prompt: bool = True, prompt_text: str = ARENA_PROMPT) -> Optional[int]:
    """Arena to analyse: the ``heap_lens.arenaAddress`` setting, the ``main_arena`` symbol, or a prompt."""
    value = arena_setting(bv)
    if value is not None:
        return value
    found = find_main_arena(bv)
    if found is not None or not prompt:
        return found
    answer = binaryninja.get_address_input(prompt_text, "Heap Lens")
    return int(answer) if isinstance(answer, int) and answer >= 0 else None


def looks_like_thread_heap(bv: Any, addr: int, options: Optional[AnalysisOptions] = None) -> bool:
    """True when ``addr`` belongs to a thread-arena heap (``heap_info`` there, or a NON_MAIN_ARENA chunk)."""
    try:
        opts = options if options is not None else options_from_settings(bv, detect=False)
        params = opts.params
        reader = ByteReader(view_memory(bv, max_bytes=1 << 20), params.ptrsize, params.endian)
        heap_max = opts.heap_max_size or params.default_heap_max_size
        info = read_heap_info(reader, params, heap_for_ptr(addr, heap_max))
        plausible = info.struct_size < info.size <= heap_max and info.ar_ptr != 0 and reader.contains(info.ar_ptr, 8)
        if plausible and addr == info.addr:
            return True
        if reader.contains(addr, 2 * params.ptrsize):
            chunk = core_read_chunk(reader, addr)
            return plausible and chunk.non_main_arena and not chunk.is_mmapped
    except (ParseError, ValueError):
        return False
    return False


MAX_TOP_HITS = 32
DISCOVERY_MAX_CHUNKS = 50_000
"""Chunks walked to find the top chunk when looking for the arena (in the background task)."""


def find_arena_for_heap(bv: Any, heap_start: int, options: Optional[AnalysisOptions] = None, *,
                        progress: Optional[Callable[[str], object]] = None) -> Optional[Tuple[int, str]]:
    """Find the main arena of the heap at ``heap_start`` without symbols.

    The heap is walked without an arena; its last chunk, which ends at the
    end of the readable heap, is the top chunk, and ``main_arena.top`` holds
    its address.  That pointer value is searched for in the view, and each
    place it is stored is tried as the ``top`` field of a ``malloc_state``
    whose empty bins link to themselves.  Returns ``(arena, description)``.
    ``progress`` is told the stage, every few thousand chunks and after every
    search hit; when it returns a false value
    :class:`~.core.errors.AnalysisCancelled` is raised.
    """
    ticker = as_ticker(progress)
    ticker.report("looking for the arena: walking the heap to its top chunk")
    try:
        opts = options if options is not None else options_from_settings(bv, detect=False)
        params = opts.params
        memory = view_memory(bv, max_bytes=64 << 20)
        reader = ByteReader(memory, params.ptrsize, params.endian)
        start = heap_start
        if start % 4096 == 0 and params.misaligned_chunk(start):
            start = params.first_chunk_at(start)
        walk = walk_heap(reader, params, start, max_chunks=min(opts.max_chunks, DISCOVERY_MAX_CHUNKS),
                         progress=ticker)
        if walk.status != WALK_END or not walk.chunks:
            return None
        top = walk.chunks[-1].addr
        bounds = memory.region_bounds(start)
        pattern = top.to_bytes(params.ptrsize, params.endian)
        stage = f"looking for the arena: searching the view for the top chunk pointer {top:#x}"
        ticker.report(stage)
        hits = []
        # copies of the pointer inside the heap itself (stale or sprayed) must not use up the hit limit
        for count, hit in enumerate(_hits(bv, pattern, limit=MAX_TOP_HITS, skip=bounds, progress=ticker,
                                          stage=stage), 1):
            ticker.report(f"looking for the arena: {count} place(s) hold {top:#x}")
            if bounds is None or not bounds[0] <= hit < bounds[1]:
                hits.append(hit)
        found = locate_arena_by_top(reader, params, top, hits)
    except (ParseError, ValueError):
        return None
    if found is None:
        return None
    addr, layout, score = found
    return addr, (f"found at {addr:#x}: its top field points at this heap's top chunk {top:#x} and {score} of its "
                  f"bins are empty (glibc {format_glibc_version(layout.glibc_version)} layout)")


def read_chunk(bv: Any, addr: int) -> Chunk:
    """Parse the chunk header at ``addr`` straight from the view."""
    ptrsize = view_pointer_size(bv)
    data = bytes(bv.read(addr, 2 * ptrsize) or b"")
    return parse_chunk(data, 0, ptrsize, base=addr, endian=view_endianness(bv))


def _plain_int(value: Any) -> Optional[int]:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


_NOT_LOADED: Any = object()
"""Marks a ``stored`` argument that was not passed: the stored report is then loaded from the view."""


def _tcache_key_hint(bv: Any, stored: Any = _NOT_LOADED) -> Optional[int]:
    """The ``tcache_key`` of the stored report (``stored``, when already loaded), else of the inspection."""
    report = load_report(bv) if stored is _NOT_LOADED else stored
    value = _plain_int(report.get("tcache_key")) if isinstance(report, dict) else None
    if value is not None:
        return value
    inspection = load_inspection(bv)  # read only when the report has no key
    return _plain_int(inspection.get("tcache_key")) if inspection is not None else None


@dataclass(frozen=True)
class StoredLayout:
    """The target layout the last stored analysis used (after its own detection and corrections)."""

    glibc_version: Tuple[int, int]
    malloc_alignment: int
    safe_linking: Optional[bool]
    tcache_bins: Optional[int]
    source: str
    # the glibc version and its source the analysis was started with (before its corrections);
    # None for a report stored by an older version of the plugin
    requested: Optional[Tuple[Tuple[int, int], str]] = None


def _current_source(source: Any) -> Any:
    """A stored version source, with release 1.0.0's name of the glibc version setting brought up to date."""
    return SETTING_VERSION_SOURCE if source == LEGACY_SETTING_VERSION_SOURCE else source


def stored_layout(bv: Any, ptrsize: int, endian: str, stored: Any = _NOT_LOADED) -> Optional[StoredLayout]:
    """glibc version, ``MALLOC_ALIGNMENT``, safe-linking mode and tcache bins of the stored report.

    For an all-arenas report the first (main) arena's values are used.
    ``None`` when no report is stored, when it describes another pointer
    size or byte order, or when its values are missing or invalid.
    ``stored`` is the report when the caller already loaded it.
    """
    if stored is _NOT_LOADED:
        stored = load_report(bv)
    entry: Any = stored
    if stored is not None and stored.get("kind") == "arenas":
        arenas = stored.get("arenas")
        entry = arenas[0] if isinstance(arenas, list) and arenas else None
    if not isinstance(entry, dict):
        return None
    if entry.get("ptrsize", ptrsize) != ptrsize or entry.get("endian", endian) != endian:
        return None
    text, alignment = entry.get("glibc"), _plain_int(entry.get("malloc_alignment"))
    if not isinstance(text, str) or alignment is None:
        return None
    try:
        params = HeapParams(ptrsize=ptrsize, endian=endian, glibc_version=parse_glibc_version(text),
                            malloc_alignment=alignment)
    except ParseError:
        return None
    safe = entry.get("safe_linking")
    bins = _plain_int(entry.get("tcache_bins"))
    source = _current_source(entry.get("glibc_source"))
    requested: Optional[Tuple[Tuple[int, int], str]] = None
    asked, asked_source = entry.get("requested_glibc"), _current_source(entry.get("requested_glibc_source"))
    if isinstance(asked, str) and isinstance(asked_source, str):
        try:
            requested = parse_glibc_version(asked), asked_source
        except ParseError:
            requested = None
    return StoredLayout(
        glibc_version=params.glibc_version,
        malloc_alignment=params.malloc_alignment,
        safe_linking=safe if isinstance(safe, bool) else None,
        tcache_bins=bins if bins is not None and 1 <= bins <= TCACHE_BINS_LIMIT else None,
        source=source if isinstance(source, str) else "",
        requested=requested,
    )


def setting_changed_since(opts: AnalysisOptions, layout: StoredLayout) -> bool:
    """True when ``heap_lens.glibcVersion`` names a version the stored analysis was not started with.

    That is an explicit setting made or changed after the last analysis; the
    analysis' own corrections of a version it was given are kept otherwise.
    """
    if opts.version_source != SETTING_VERSION_SOURCE:
        return False
    if layout.requested is not None:
        version, source = layout.requested
    else:  # an older report: only what it ended up using is known
        version, source = layout.glibc_version, layout.source
    return not (source == SETTING_VERSION_SOURCE and version == opts.glibc_version)


def chunk_view_options(bv: Any, settings: Any = None, *, stored: Any = _NOT_LOADED,
                       progress: Optional[Callable[[str], object]] = None) -> Tuple[AnalysisOptions, str]:
    """Options for the chunk view and a description of where its layout came from.

    The layout of the last stored analysis (its detected or corrected glibc
    version, ``MALLOC_ALIGNMENT``, safe-linking mode and tcache bin count) is
    reused, unless ``heap_lens.glibcVersion`` was set to another version
    after that analysis.  Without one, the ``heap_lens.glibcVersion`` setting
    or the version string in the view (searched once per session) decides.
    ``stored`` is the stored report when the caller already loaded it;
    ``progress`` is polled while the view is searched.
    """
    opts = options_from_settings(bv, settings, detect=False)
    layout = stored_layout(bv, opts.ptrsize, opts.endian, load_report(bv) if stored is _NOT_LOADED else stored)
    if layout is not None and setting_changed_since(opts, layout):
        return opts, (f"glibc version: {opts.version_source} ({format_glibc_version(opts.glibc_version)}), set "
                      f"after the last analysis, which used glibc {format_glibc_version(layout.glibc_version)}; "
                      f"run the analysis again to use its layout")
    if layout is not None:
        safe = layout.safe_linking if layout.safe_linking is not None else opts.safe_linking
        opts = replace(opts, glibc_version=layout.glibc_version, malloc_alignment=layout.malloc_alignment,
                       safe_linking=safe, tcache_bins=layout.tcache_bins or opts.tcache_bins, trust_version=True,
                       version_source=layout.source or "the last analysis")
        detail = f"; the analysis took the version from {layout.source}" if layout.source else ""
        return opts, f"glibc version, MALLOC_ALIGNMENT and safe-linking of the last analysis{detail}"
    if not opts.trust_version:
        opts = options_from_settings(bv, settings, detector=detect_glibc_version_cached, progress=progress)
    return opts, f"glibc version: {opts.version_source}; no analysis is stored for this view"


def inspect_chunk_at(bv: Any, addr: int, *, user_pointer: bool = False,
                     options: Optional[AnalysisOptions] = None,
                     progress: Optional[Callable[[str], object]] = None) -> Tuple[ChunkView, HeapParams]:
    """:func:`~.core.chunkview.inspect_chunk` on the view.

    Without ``options`` the layout comes from :func:`chunk_view_options`:
    the last stored analysis, else the setting or the view's version string.
    The stored report is converted from the view's metadata once per call.
    """
    stored = load_report(bv)
    if options is not None:
        opts, source = options, options.version_source
    else:
        opts, source = chunk_view_options(bv, stored=stored, progress=progress)
    params = opts.params
    reader = ByteReader(view_memory(bv, max_bytes=1 << 20), params.ptrsize, params.endian)
    view = inspect_chunk(reader, params, addr, user_pointer=user_pointer, safe_linking=opts.safe_linking,
                         tcache_key=_tcache_key_hint(bv, stored), tcache_bins=opts.tcache_bins,
                         page_size=opts.page_size, layout_source=source)
    return view, params


def tcache_from_selection(bv: Any, addr: int, options: Optional[AnalysisOptions] = None) -> Tuple[int, str]:
    """The tcache struct for a selection: ``addr``, or ``addr + 2 * SIZE_SZ`` when ``addr`` is its chunk header."""
    try:
        opts = options if options is not None else options_from_settings(bv, detect=False)
        params = opts.params
        reader = ByteReader(view_memory(bv, max_bytes=1 << 16), params.ptrsize, params.endian)
        if reader.contains(addr, 2 * params.ptrsize):
            chunk = core_read_chunk(reader, addr)
            sizes = {params.tcache_chunk_size(bins, width) for bins, width in ((64, 1), (64, 2), (76, 2))}
            if chunk.size in sizes and not params.misaligned_chunk(addr):
                return chunk.mem, (f"{addr:#x} is the header of a chunk of size {chunk.size:#x}; its user data "
                                   f"{chunk.mem:#x} is used as the tcache_perthread_struct")
    except (ParseError, ValueError):
        pass
    return addr, ""


def analyze_view(
    bv: Any,
    *,
    heap_start: Optional[int] = None,
    arena_addr: Optional[int] = None,
    tcache_addr: Optional[int] = None,
    options: Optional[AnalysisOptions] = None,
    max_bytes: int = DEFAULT_MAX_READ,
    main_arena: Optional[int] = None,
    mp_addr: Optional[int] = None,
    global_max_fast_addr: Optional[int] = None,
    discover: bool = False,
    progress: Optional[Callable[[str], object]] = None,
) -> HeapReport:
    """Run :func:`~.core.analysis.analyze_heap` on demand-paged view memory.

    ``main_arena``, ``mp_addr`` and ``global_max_fast_addr`` default to the
    view's symbols.  Raises :class:`~.core.errors.ParseError` when the heap
    start or tcache address is not readable at all.
    """
    opts = options if options is not None else options_from_settings(bv)
    memory = view_memory(bv, max_bytes=max_bytes)
    for name, addr in (("heap start", heap_start), ("tcache", tcache_addr)):
        if addr is not None and not memory.contains(addr, 1):
            raise ParseError(f"{name} {addr:#x} is not inside a readable segment of the view")
    if main_arena is None:
        main_arena = find_main_arena(bv)
    if mp_addr is None:
        mp_addr = find_mp(bv)
    if global_max_fast_addr is None:
        global_max_fast_addr = find_global_max_fast(bv)
    return analyze_heap(memory, heap_start, arena_addr=arena_addr, tcache_addr=tcache_addr, options=opts,
                        main_arena=main_arena, mp_addr=mp_addr, global_max_fast_addr=global_max_fast_addr,
                        discover=discover, progress=progress)


def analyze_view_arenas(
    bv: Any,
    main_arena: int,
    *,
    options: Optional[AnalysisOptions] = None,
    max_bytes: int = DEFAULT_MAX_READ,
    progress: Optional[Callable[[str], object]] = None,
) -> ArenaSet:
    """Run :func:`~.core.analysis.analyze_arenas` on demand-paged view memory."""
    opts = options if options is not None else options_from_settings(bv)
    memory = view_memory(bv, max_bytes=max_bytes)
    if not memory.contains(main_arena, 1):
        raise ParseError(f"main_arena {main_arena:#x} is not inside a readable segment of the view")
    return analyze_arenas(memory, main_arena, options=opts, mp_addr=find_mp(bv),
                          global_max_fast_addr=find_global_max_fast(bv), progress=progress)


# ---------------------------------------------------------------------------
# writing results back
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _undo_group(bv: Any) -> Iterator[None]:
    transaction = getattr(bv, "undoable_transaction", None)
    if callable(transaction):
        with transaction():
            yield
        return
    yield


def _strip_marked(comment: str) -> List[str]:
    return [line for line in (comment or "").splitlines() if not line.startswith(COMMENT_MARKER)]


# --- view metadata: current keys, the keys of release 1.0.0 and versioned documents ------------------


def _migration_key(bv: Any) -> Optional[Tuple[int, str]]:
    session = _session_key(bv)
    return None if session is None else (session, str(getattr(bv, "view_type", "") or ""))


def _query(bv: Any, key: str) -> Tuple[bool, Any]:
    """``(found, value)`` of the view metadata ``key``.

    Until :func:`migrate_view_state` has looked at the view in this session,
    a missing ``key`` is also looked up under the name release 1.0.0 used
    (:func:`legacy_key`).  Unreadable metadata (for example from a crafted
    database) is logged and treated as missing, never fatal.
    """
    names = [key]
    marker = _migration_key(bv)
    if marker is None or marker not in _MIGRATED:
        names.append(legacy_key(key))
    for name in names:
        try:
            return True, bv.query_metadata(name)
        except KeyError:
            continue
        except Exception as exc:
            binaryninja.log_warn(f"Heap Lens: ignoring unreadable {name} metadata: {exc!r}")
            return False, None
    return False, None


def _drop(bv: Any, key: str) -> None:
    try:
        bv.remove_metadata(key)  # a no-op in Binary Ninja when the key is absent
    except Exception as exc:  # nothing to clean up is not an error
        binaryninja.log_warn(f"Heap Lens: could not remove the {key} metadata: {exc!r}")


def _store(bv: Any, key: str, value: Any) -> None:
    """Store ``value`` under ``key`` and drop what release 1.0.0 kept under the old name."""
    bv.store_metadata(key, value)
    _drop(bv, legacy_key(key))


def _remove(bv: Any, key: str) -> None:
    """Remove ``key`` and its release 1.0.0 name."""
    _drop(bv, key)
    _drop(bv, legacy_key(key))


def _state_body(key: str, stored: Any, field_name: str) -> Any:
    """The payload of a versioned document ``{"version": n, field_name: ...}``; older plain values pass through.

    A document written by a newer Heap Lens (a higher ``version``) or one
    without a usable version is ignored (``None``), with a warning for the
    newer one.
    """
    if not isinstance(stored, dict) or "version" not in stored:
        return stored
    version = _plain_int(stored.get("version"))
    if version is None or version < 1:
        return None
    if version > STATE_VERSION:
        binaryninja.log_warn(f"Heap Lens: the {key} metadata was written by a newer Heap Lens (version {version}); "
                             f"update Heap Lens to read it")
        return None
    return stored.get(field_name)


def _address_state(addresses: Any) -> Dict[str, Any]:
    return {"version": STATE_VERSION, "addresses": sorted(addresses)}


def _upgraded(key: str, value: Any) -> Any:
    """A value release 1.0.0 stored under ``legacy_key(key)``, in the current document shape."""
    if key in ADDRESS_KEYS and isinstance(value, list):
        return {"version": STATE_VERSION, "addresses": value}
    if key == METADATA_TYPEDEFS and isinstance(value, dict) and "version" not in value:
        return {"version": STATE_VERSION, "types": value}
    return value


def migrate_view_state(bv: Any) -> List[str]:
    """Move what release 1.0.0 stored in the view under ``heaplens.*`` to the ``heap_lens.*`` keys.

    Looks at each view once per session.  A value stored under an old key is
    copied (address lists and the type record become versioned documents)
    only when the current key is absent, and the old key is then removed, so
    an upgrade keeps the stored report, the last inspection and the
    bookkeeping that Clear Annotations needs.  Old values that cannot be read
    are logged and left alone.  Returns the keys written.
    """
    marker = _migration_key(bv)
    if marker is not None and marker in _MIGRATED:
        return []
    moved: List[str] = []
    for key in METADATA_KEYS:
        old = legacy_key(key)
        try:
            value = bv.query_metadata(old)
        except KeyError:
            continue
        except Exception as exc:
            binaryninja.log_warn(f"Heap Lens: could not read the {old} metadata of an older Heap Lens: {exc!r}")
            continue
        try:
            bv.query_metadata(key)
        except KeyError:
            pass
        except Exception:  # something unreadable is stored under the current key: leave both alone
            continue
        else:
            continue  # the current key wins
        try:
            bv.store_metadata(key, _upgraded(key, value))
        except Exception as exc:
            binaryninja.log_warn(f"Heap Lens: could not move the {old} metadata to {key}: {exc!r}")
            continue
        _drop(bv, old)
        moved.append(key)
    if marker is not None:
        _MIGRATED[marker] = True
        trim_oldest(_MIGRATED, MIGRATION_CACHE_LIMIT)
    if moved:
        binaryninja.log_info(f"Heap Lens: kept {len(moved)} item(s) of view metadata stored by an older version "
                             f"({', '.join(moved)})")
    return moved


STORED_ADDRESS_LIMIT = 2_000_000
"""Addresses read back from one address list of the view metadata (twice the heap_lens.maxComments maximum)."""
CANCEL_POLL = 4096
"""Addresses :func:`clear_annotations` handles between two cancellation checks."""


def _stored_addresses(bv: Any, key: str) -> List[int]:
    found, stored = _query(bv, key)
    if not found:
        return []
    stored = _state_body(key, stored, "addresses")
    if not isinstance(stored, list):
        return []
    addresses: List[int] = []
    for value in stored:  # view metadata can come from a crafted database: read at most the limit
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            if len(addresses) >= STORED_ADDRESS_LIMIT:
                binaryninja.log_warn(f"Heap Lens: the view metadata {key} lists more than {STORED_ADDRESS_LIMIT} "
                                     f"addresses; only the first {STORED_ADDRESS_LIMIT} are used")
                break
            addresses.append(value)
    return addresses


def _annotated_addresses(bv: Any) -> List[int]:
    return _stored_addresses(bv, METADATA_ANNOTATED)


@dataclass(frozen=True)
class AnnotateResult:
    """What :func:`annotate` changed: addresses commented, stale comments removed, tags added."""

    annotated: int
    removed: int
    tagged: int

    def __int__(self) -> int:
        return self.annotated


def _issue_lines(result: Result) -> Dict[int, List[str]]:
    reports = result.reports if isinstance(result, ArenaSet) else (result,)
    lines: Dict[int, List[str]] = {}
    for report in reports:
        for issue in report.issues:
            lines.setdefault(issue.addr, []).append(f"{issue.severity.upper()} {issue.kind}: {issue.detail}")
    return lines


def _remove_tags(bv: Any, addr: int) -> None:
    remover = getattr(bv, "remove_user_data_tags_of_type", None)
    if callable(remover):
        try:
            remover(addr, TAG_TYPE)
        except Exception:  # a missing tag type is not an error here
            pass


def is_partial(result: Result) -> bool:
    """True for a result that walked no heap: a tcache-only inspection, or an arena whose heap was not found."""
    return isinstance(result, HeapReport) and result.walk is None


def _tag_texts(bv: Any, addr: int) -> List[str]:
    getter = getattr(bv, "get_tags_at", None)
    if not callable(getter):
        return []
    try:
        tags = list(getter(addr) or [])
    except Exception:  # unreadable tags are simply not merged
        return []
    return [str(tag.data) for tag in tags
            if getattr(getattr(tag, "type", None), "name", None) == TAG_TYPE and getattr(tag, "data", None)]


def annotate(bv: Any, result: Result, *, max_comments: int = 10_000, tags: bool = True,
             keep_previous: bool = False, check_cancel: Optional[Callable[[str], None]] = None) -> AnnotateResult:
    """Attach marked comments (and issue tags) for chunks and issues, in one undo action.

    Existing user comments are kept.  Normally Heap Lens lines from an
    earlier run are replaced, and removed at addresses the new result no
    longer describes.  With ``keep_previous`` (used for results that walked
    no heap, see :func:`is_partial`) nothing earlier is removed: the new lines
    and issue texts are added next to the ones already there.  Issue tags
    share the ``max_comments`` budget: they go to the annotated addresses
    with issues, which come first in it.

    ``check_cancel(stage)`` is called every :data:`CANCEL_POLL` addresses; when
    it raises, the undo action reverts what was already written and the
    annotation records are left as they were.
    """
    limit = max(0, int(max_comments))
    if isinstance(result, ArenaSet):
        items = annotations_for_set(result, max_items=limit)
    else:
        items = annotations_for(result, max_items=limit)
    wanted = {addr for addr, _ in items}
    issue_lines = {addr: lines for addr, lines in _issue_lines(result).items() if addr in wanted} if tags else {}
    previous = set(_annotated_addresses(bv))
    previous_tags = set(_stored_addresses(bv, METADATA_TAGGED))
    stale = [] if keep_previous else sorted(previous - wanted)
    stale_tags = [] if keep_previous else sorted(previous_tags - set(issue_lines))
    removed = tagged = 0
    with _undo_group(bv):
        for position, addr in enumerate(stale):
            if check_cancel is not None and position % CANCEL_POLL == 0:
                check_cancel("removing the comments of the earlier run")
            current = bv.get_comment_at(addr) or ""
            remaining = "\n".join(_strip_marked(current))
            if remaining != current:
                bv.set_comment_at(addr, remaining)
                removed += 1
        for position, addr in enumerate(stale_tags):
            if check_cancel is not None and position % CANCEL_POLL == 0:
                check_cancel("removing the issue tags of the earlier run")
            _remove_tags(bv, addr)
        for position, (addr, lines) in enumerate(items):
            if check_cancel is not None and position % CANCEL_POLL == 0:
                check_cancel(f"writing comments ({position} of {len(items)})")
            marked = [f"{COMMENT_MARKER} {line}" for line in lines]
            if keep_previous:
                kept = (bv.get_comment_at(addr) or "").splitlines()
                marked = [line for line in marked if line not in kept]
                if not marked:
                    continue
            else:
                kept = _strip_marked(bv.get_comment_at(addr))
            kept.extend(marked)
            bv.set_comment_at(addr, "\n".join(kept))
        if issue_lines:
            try:
                if bv.get_tag_type(TAG_TYPE) is None:
                    bv.create_tag_type(TAG_TYPE, TAG_ICON)
                for position, (addr, lines) in enumerate(sorted(issue_lines.items())):
                    if check_cancel is not None and position % CANCEL_POLL == 0:
                        check_cancel("adding the issue tags")
                    texts = _tag_texts(bv, addr) if keep_previous and addr in previous_tags else []
                    texts.extend(line for line in lines if not any(line in text for text in texts))
                    _remove_tags(bv, addr)
                    bv.add_tag(addr, TAG_TYPE, "; ".join(texts), True)
                    tagged += 1
            except AnalysisCancelled:
                raise
            except Exception as exc:  # tags are a convenience; comments are already written
                binaryninja.log_warn(f"Heap Lens: could not add issue tags: {exc}")
    annotated = wanted | previous if keep_previous else wanted
    if annotated:
        _store(bv, METADATA_ANNOTATED, _address_state(annotated))
    else:
        _remove(bv, METADATA_ANNOTATED)
    tag_addrs = (set(issue_lines) if tagged else set()) | (previous_tags if keep_previous else set())
    if tag_addrs:
        _store(bv, METADATA_TAGGED, _address_state(tag_addrs))
    else:
        _remove(bv, METADATA_TAGGED)
    return AnnotateResult(len(items), removed, tagged)


def _typed_targets(result: Result) -> List[Tuple[int, str]]:
    reports = result.reports if isinstance(result, ArenaSet) else (result,)
    targets: List[Tuple[int, str]] = []
    for report in reports:
        if report.arena is not None:
            targets.append((report.arena.addr, "malloc_state"))
        if report.tcache is not None:
            targets.append((report.tcache.addr, "tcache_perthread_struct"))
        for region in report.heaps:
            if region.heap_info is not None:
                targets.append((region.heap_info.addr, "heap_info"))
        if report.mp is not None:
            targets.append((report.mp.addr, "malloc_par"))
    return sorted(set(targets))


def _recorded_types(bv: Any) -> Dict[str, str]:
    """``{type name: C source}`` of the structure types Heap Lens itself defined in this view."""
    found, stored = _query(bv, METADATA_TYPEDEFS)
    if not found:
        return {}
    stored = _state_body(METADATA_TYPEDEFS, stored, "types")
    if not isinstance(stored, dict):
        return {}
    # Heap Lens only ever defines STRUCT_NAMES: any other name in a (crafted or stale) record is not ours.
    return {name: text for name, text in stored.items()
            if isinstance(name, str) and name in STRUCT_NAMES and isinstance(text, str)}


def apply_types(bv: Any, result: Result) -> int:
    """Define the glibc structure types and apply them at the arena, tcache, heap_info and mp_.

    Types the view already has under these names (for example from libc's
    debug information) are used as they are.  Types Heap Lens defined itself
    are recorded (:data:`METADATA_TYPEDEFS`) and redefined when the layout
    changed since, for example after the glibc version was corrected.
    Returns the number of data variables defined; failures are logged and
    leave the view unchanged.
    """
    first = result.reports[0] if isinstance(result, ArenaSet) else result
    tcache = first.tcache
    options: Dict[str, Any] = {"tcache_bins": tcache.nbins if tcache is not None else None,
                               "counts_size": tcache.counts_size if tcache is not None else None,
                               "slots": tcache.slots if tcache is not None else None}
    source = c_declarations(first.params, **options)
    targets = _typed_targets(result)
    if not targets:
        return 0
    try:
        parsed = bv.parse_types_from_string(source)
    except Exception as exc:
        binaryninja.log_warn(f"Heap Lens: could not parse the glibc structure types: {exc}")
        return 0
    defined = 0
    typed: List[int] = []
    recorded = _recorded_types(bv)
    changed = False
    with _undo_group(bv):
        for name, type_obj in dict(getattr(parsed, "types", {}) or {}).items():
            key = str(name)
            text = c_declarations(first.params, names=(key,), **options) if key in STRUCT_NAMES else source
            if bv.get_type_by_name(name) is None or (key in recorded and recorded[key] != text):
                bv.define_user_type(name, type_obj)  # new, or one of ours from another layout
                recorded[key] = text
                changed = True
            # else: a user or debug-information type (left alone), or ours and still current
        for addr, struct in targets:
            try:
                bv.define_user_data_var(addr, f"struct {struct}")
            except Exception as exc:
                binaryninja.log_warn(f"Heap Lens: could not apply struct {struct} at {addr:#x}: {exc}")
                continue
            typed.append(addr)
            defined += 1
    if changed:
        _store(bv, METADATA_TYPEDEFS, {"version": STATE_VERSION, "types": recorded})
    if typed:
        _store(bv, METADATA_TYPED, _address_state(set(_stored_addresses(bv, METADATA_TYPED)) | set(typed)))
    return defined


@dataclass(frozen=True)
class ClearResult:
    comments: int
    tags: int
    types: int
    type_names: int = 0
    """Structure types Heap Lens had defined and removed again."""


def clear_annotations(bv: Any, check_cancel: Optional[Callable[[str], None]] = None) -> ClearResult:
    """Remove every Heap Lens comment line, issue tag, applied structure and defined type (one undo action).

    ``check_cancel(stage)`` is called every :data:`CANCEL_POLL` addresses; when
    it raises, the undo action reverts what was already removed.
    """
    comments = tags = types = type_names = 0
    addresses = _annotated_addresses(bv)
    tagged = _stored_addresses(bv, METADATA_TAGGED)
    typed = _stored_addresses(bv, METADATA_TYPED)
    recorded = _recorded_types(bv)
    with _undo_group(bv):
        for position, addr in enumerate(addresses):
            if check_cancel is not None and position % CANCEL_POLL == 0:
                check_cancel("removing the comments")
            current = bv.get_comment_at(addr) or ""
            remaining = "\n".join(_strip_marked(current))
            if remaining != current:
                bv.set_comment_at(addr, remaining)
                comments += 1
        for position, addr in enumerate(tagged):
            if check_cancel is not None and position % CANCEL_POLL == 0:
                check_cancel("removing the issue tags")
            _remove_tags(bv, addr)
            tags += 1
        getter = getattr(bv, "get_data_var_at", None)
        for addr in typed:
            var = getter(addr) if callable(getter) else None
            name = str(getattr(var, "type", "") or "")
            if var is not None and any(name.startswith(f"struct {struct}") for struct in STRUCT_NAMES):
                bv.undefine_user_data_var(addr)
                types += 1
        undefine = getattr(bv, "undefine_user_type", None)
        for type_name in sorted(recorded) if callable(undefine) else ():
            try:
                undefine(type_name)
            except Exception as exc:  # keep going: the other types and the metadata are still cleaned up
                binaryninja.log_warn(f"Heap Lens: could not remove the type {type_name}: {exc}")
                continue
            type_names += 1
    for key in (METADATA_ANNOTATED, METADATA_TAGGED, METADATA_TYPED, METADATA_TYPEDEFS):
        _remove(bv, key)
    _drop(bv, METADATA_REPORT_META)  # only a hint: the next reader rebuilds it from the stored report
    return ClearResult(comments, tags, types, type_names)


def result_to_dict(result: Result, *, max_items: int = 20_000) -> Dict[str, object]:
    if isinstance(result, ArenaSet):
        data = arena_set_to_dict(result, max_items=max_items)
        reports = result.reports
    else:
        data = report_to_dict(result, max_items=max_items)
        reports = (result,)
    key = _tcache_key(reports)
    if key is not None:
        data["tcache_key"] = key
    return data


def _tcache_key(reports: Sequence[HeapReport]) -> Optional[int]:
    """The key value tcache entries carry (for the chunk view), if the analysis saw one."""
    for report in reports:
        if report.tcache_key is not None:
            return report.tcache_key
    return None


def _is_heap_wide(stored: Dict[str, Any]) -> bool:
    chunks = _plain_int(stored.get("chunk_count"))
    return stored.get("kind") == "arenas" or (chunks is not None and chunks > 0)


def write_report_meta(bv: Any, stored: Dict[str, Any]) -> None:
    """Store the :data:`METADATA_REPORT_META` hint for the report ``stored`` (a failure only loses the hint)."""
    meta = {"version": STATE_VERSION, "format": REPORT_FORMAT, "heap_wide": _is_heap_wide(stored)}
    try:
        bv.store_metadata(METADATA_REPORT_META, meta)
    except Exception as exc:
        binaryninja.log_warn(f"Heap Lens: could not store the {METADATA_REPORT_META} metadata: {exc!r}")


def report_meta(bv: Any) -> Optional[Dict[str, Any]]:
    """The :data:`METADATA_REPORT_META` hint, or ``None`` when it is missing, unreadable or of another version."""
    try:
        meta = bv.query_metadata(METADATA_REPORT_META)
    except KeyError:
        return None
    except Exception as exc:
        binaryninja.log_warn(f"Heap Lens: ignoring unreadable {METADATA_REPORT_META} metadata: {exc!r}")
        return None
    if (not isinstance(meta, dict) or _plain_int(meta.get("version")) != STATE_VERSION
            or _plain_int(meta.get("format")) != REPORT_FORMAT or not isinstance(meta.get("heap_wide"), bool)):
        return None
    return meta


def has_heap_wide_report(bv: Any, *, use_hint: bool = False) -> bool:
    """True when the stored report walked a heap (an all-arenas report, or one with chunks).

    The answer always comes from the stored report itself: a hint alone
    cannot prove that the report still exists or what it holds.  With
    ``use_hint`` the :data:`METADATA_REPORT_META` hint is also kept in step
    with the report: written when it is missing or says otherwise, and
    dropped when no report can be read, so it never outlives its report.
    """
    stored = load_report(bv)
    if not use_hint:
        return stored is not None and _is_heap_wide(stored)
    meta = report_meta(bv)
    if stored is None:
        if meta is not None:
            _drop(bv, METADATA_REPORT_META)
        return False
    wide = _is_heap_wide(stored)
    if meta is None or meta["heap_wide"] != wide:
        write_report_meta(bv, stored)
    return wide


def store_report(bv: Any, result: Result) -> bool:
    """Save :func:`~.core.report.report_to_dict` (or the arena-set dictionary) as view metadata.

    A result that walked no heap (:func:`is_partial`) does not replace a
    stored heap-wide report: it is saved as ``heap_lens.inspection`` next to
    it, and ``True`` is returned.  Any other result replaces the report and
    drops an earlier inspection (``False``).  The :data:`METADATA_REPORT_META`
    hint is written with every report.
    """
    data = result_to_dict(result)
    if is_partial(result) and has_heap_wide_report(bv, use_hint=True):
        _store(bv, METADATA_INSPECTION, data)
        return True
    _store(bv, METADATA_REPORT, data)
    write_report_meta(bv, data)
    _remove(bv, METADATA_INSPECTION)
    return False


def _load(bv: Any, key: str) -> Optional[Dict[str, Any]]:
    """A stored report dictionary, or ``None`` when it is missing, unreadable or in another format.

    Reports without a ``format`` key (hand-made, or written before the key
    existed) are accepted; so is a report release 1.0.0 stored under its
    old key (see :func:`_query`).
    """
    found, stored = _query(bv, key)
    if not found or not isinstance(stored, dict):
        return None
    fmt = stored.get("format")
    if fmt is not None and fmt != REPORT_FORMAT:
        if isinstance(fmt, int) and not isinstance(fmt, bool) and fmt > REPORT_FORMAT:
            binaryninja.log_warn(f"Heap Lens: the {key} metadata was written by a newer Heap Lens (format {fmt}); "
                                 f"update Heap Lens to read it")
        return None
    return stored


def load_report(bv: Any) -> Optional[Dict[str, Any]]:
    """The stored report dictionary, or ``None``."""
    return _load(bv, METADATA_REPORT)


def load_inspection(bv: Any) -> Optional[Dict[str, Any]]:
    """The stored dictionary of the last inspection that walked no heap (kept beside the report), or ``None``."""
    return _load(bv, METADATA_INSPECTION)


def write_json(path: str, data: object, *, cancelled: Optional[Callable[[], bool]] = None) -> None:
    """Write ``data`` as JSON to ``path`` (UTF-8).

    The text is built in memory first, asking ``cancelled`` every few
    thousand pieces (a true answer raises
    :class:`~.core.errors.AnalysisCancelled`); the file is opened only when
    the text is complete, so a cancelled export leaves no file behind.
    """
    pieces: List[str] = []
    for count, piece in enumerate(json.JSONEncoder(indent=1, sort_keys=True).iterencode(data), 1):
        pieces.append(piece)
        if cancelled is not None and count % 4096 == 0 and cancelled():
            raise AnalysisCancelled("cancelled while building the JSON text")
    text = "".join(pieces) + "\n"
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)


def show_report(bv: Any, title: str, markdown: str, plaintext: str = "") -> None:
    """Show a Markdown report (plain text in headless sessions)."""
    shower = getattr(bv, "show_markdown_report", None)
    if callable(shower):
        shower(title, markdown, plaintext or markdown)
    else:
        binaryninja.show_markdown_report(title, markdown, plaintext or markdown)
