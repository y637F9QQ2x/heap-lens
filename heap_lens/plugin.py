"""Binary Ninja registration: settings, menu commands and the background task."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any, Callable, Dict, List, Optional, Tuple

import binaryninja

from . import bn_adapter
from .core.analysis import ArenaSet, HeapReport
from .core.errors import AnalysisCancelled, ParseError
from .core.report import format_arena_set, format_chunk_view, format_report, format_stored_report, summary_line

__all__ = ["COMMANDS", "SETTINGS", "TITLE", "HeapTask", "migrate_legacy_settings", "register"]

TITLE = "Heap Lens"
_REGISTERED = False
_LAST: Dict[Any, Any] = {}
"""The last result of each view (this session)."""
_LAST_WIDE: Dict[Any, Any] = {}
"""The last result of each view that walked a heap, kept when a later inspection walked none."""
_LAST_LIMIT = 8
_RUNNING: Dict[Any, Any] = {}
"""The analysis (or Clear Annotations) task of each view while it runs: one view runs one at a time."""


def _setting(name: str, properties: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """``(key, properties)`` of one setting in the ``heap_lens`` group.

    Release 1.0.0 registered the same settings in the group ``heaplens``.
    ``aliases`` (Binary Ninja's property for deprecated keys) names that old
    key, and :func:`migrate_legacy_settings` and :func:`_prepare` copy values
    saved under it, so an upgrade loses no setting.
    """
    key = f"{bn_adapter.SETTINGS_GROUP}.{name}"
    return key, dict(properties, aliases=[bn_adapter.legacy_key(key)])


SETTINGS: List[Tuple[str, Dict[str, Any]]] = [
    _setting("glibcVersion", {
        "title": "glibc version",
        "type": "string",
        "default": "auto",
        "enum": ["auto"] + list(bn_adapter.SUPPORTED_GLIBC),
        "description": "glibc version of the target. auto reads it from the libc banner or a libc-2.NN.so file "
                       "name in the view; without one it starts from 2.35 and lets the malloc_state layout check "
                       "and the tcache chunk size correct it. The version selects the malloc_state, heap_info and "
                       "tcache layouts and the safe-linking default. It describes one target, so set it for "
                       "this view (resource scope) rather than for every view.",
    }),
    _setting("safeLinking", {
        "title": "Safe-linking",
        "type": "string",
        "default": "auto",
        "enum": ["auto", "on", "off"],
        "enumDescriptions": [
            "Infer from the free lists, falling back to the glibc version (2.32+ protects links)",
            "Always demangle tcache next and fastbin fd pointers",
            "Never demangle",
        ],
        "description": "How tcache and fastbin links are decoded.",
    }),
    _setting("mallocAlignment", {
        "title": "MALLOC_ALIGNMENT",
        "type": "number",
        "default": 0,
        "minValue": 0,
        "maxValue": 4096,
        "description": "Chunk alignment in bytes. 0 selects glibc's default for the architecture: 16 on 32-bit "
                       "x86 and 32-bit PowerPC with glibc 2.26 or newer and on RV32, otherwise twice the pointer "
                       "size. A wrong value is also corrected by the malloc_state layout check.",
    }),
    _setting("arenaAddress", {
        "title": "Arena address",
        "type": "string",
        "default": "",
        "ignore": ["SettingsUserScope"],
        "description": "Address of the malloc_state to use (hex or decimal) for this view. Empty: use the "
                       "main_arena symbol, the heap_info of a thread heap, or ask.",
    }),
    _setting("mpAddress", {
        "title": "mp_ address",
        "type": "string",
        "default": "",
        "ignore": ["SettingsUserScope"],
        "description": "Address of mp_ (struct malloc_par) for this view. Empty: use the mp_ symbol when the view "
                       "has one. It gives the main heap start (sbrk_base) and tcache_count.",
    }),
    _setting("pageSize", {
        "title": "Page size",
        "type": "number",
        "default": 4096,
        "minValue": 4096,
        "maxValue": 1073741824,
        "description": "Page size of the target (a power of two; 16384 or 65536 on some aarch64 and ppc64 "
                       "kernels). The top chunk must end on a page boundary.",
    }),
    _setting("heapMaxSize", {
        "title": "HEAP_MAX_SIZE",
        "type": "number",
        "default": 0,
        "minValue": 0,
        "maxValue": 1099511627776,
        "description": "Size and alignment of thread-arena heaps. 0 selects glibc's default: 64 MiB on 64-bit, "
                       "1 MiB on 32-bit targets.",
    }),
    _setting("tcacheBins", {
        "title": "tcache bins",
        "type": "number",
        "default": 0,
        "minValue": 0,
        "maxValue": 1024,
        "description": "Number of bins in tcache_perthread_struct for patched builds. 0 selects glibc's value: "
                       "64 before 2.42, 76 since.",
    }),
    _setting("tcacheCount", {
        "title": "tcache count",
        "type": "number",
        "default": 0,
        "minValue": 0,
        "maxValue": 65535,
        "description": "Most entries one tcache bin holds (the glibc.malloc.tcache_count tunable). 0: read "
                       "mp_.tcache_count, else glibc's default (7, or 16 from 2.43).",
    }),
    _setting("annotate", {
        "title": "Annotate chunks",
        "type": "boolean",
        "default": True,
        "description": "Add comments (marked [heap-lens]) at chunk headers and at addresses with issues. With the "
                       "defaults every walked chunk header gets one, up to the Maximum comments limit.",
    }),
    _setting("maxComments", {
        "title": "Maximum comments",
        "type": "number",
        "default": 10000,
        "minValue": 0,
        "maxValue": 1000000,
        "description": "Upper bound on the number of addresses annotated per analysis: addresses with issues "
                       "first, then chunk headers in address order.",
    }),
    _setting("tagIssues", {
        "title": "Tag issues",
        "type": "boolean",
        "default": True,
        "description": "Add a 'Heap Lens issue' data tag at every annotated address with an issue (within Maximum "
                       "comments), so the Tags sidebar lists them.",
    }),
    _setting("applyTypes", {
        "title": "Apply structure types",
        "type": "boolean",
        "default": False,
        "description": "Define malloc_state, tcache_perthread_struct, heap_info, malloc_par and malloc_chunk "
                       "for the detected glibc layout and apply them at the analysed arena, tcache, heap_info "
                       "headers and mp_. Types the view already has under these names are reused; the types Heap "
                       "Lens defined itself are redefined when the layout changes and removed by Clear Annotations.",
    }),
    _setting("maxChunks", {
        "title": "Maximum chunks",
        "type": "number",
        "default": 100000,
        "minValue": 1,
        "maxValue": 5000000,
        "description": "Stop walking the heap after this many chunks. Analyze All Arenas shares this limit among "
                       "all arenas.",
    }),
    _setting("maxChainLength", {
        "title": "Maximum free-list length",
        "type": "number",
        "default": 100000,
        "minValue": 1,
        "maxValue": 5000000,
        "description": "Stop walking the free lists after this many entries in total (all tcache bins, fastbins "
                       "and bins of one arena together). Analyze All Arenas shares this limit among all arenas.",
    }),
    _setting("maxReadBytes", {
        "title": "Maximum bytes read",
        "type": "number",
        "default": bn_adapter.DEFAULT_MAX_READ,
        "minValue": 4096,
        "maxValue": 4294967296,
        "description": "Upper bound on the memory read from the view for one analysis. Memory is read page by "
                       "page where the analysis needs it; the report says when this limit was reached.",
    }),
]


def migrate_legacy_settings(settings: Any = None) -> List[str]:
    """Copy user-scope values saved under the ``heaplens.*`` keys of release 1.0.0 to the current keys.

    A key that already has a user value keeps it, so running this again
    changes nothing; the old entries are left in place.  Returns the keys
    written.
    """
    return bn_adapter.migrate_settings(SETTINGS, "SettingsUserScope", settings=settings)


def _register_settings() -> None:
    settings = binaryninja.Settings()
    settings.register_group(bn_adapter.SETTINGS_GROUP, TITLE)
    for key, properties in SETTINGS:
        settings.register_setting(key, json.dumps(properties))
    migrate_legacy_settings(settings)


def _prepare(bv: Any) -> None:
    """Carry over what release 1.0.0 saved for this view: its per-view settings and its stored metadata.

    Runs at the start of every command, before any setting is read; each
    view is looked at once per session, and a failure only logs.
    """
    try:
        bn_adapter.migrate_view_settings(bv, SETTINGS)
        bn_adapter.migrate_view_state(bv)
    except Exception as exc:  # carrying old values over must never stop a command
        binaryninja.log_warn(f"{TITLE}: could not carry over the settings or metadata of an older version: {exc!r}")


# ---------------------------------------------------------------------------
# user feedback
# ---------------------------------------------------------------------------


def _ui_enabled() -> bool:
    try:
        return bool(binaryninja.core_ui_enabled())
    except Exception:
        return False


def _message(text: str, *, error: bool = False, title: str = TITLE) -> None:
    """Log ``text`` and, in the UI, show it in a message box (on the main thread)."""
    (binaryninja.log_error if error else binaryninja.log_info)(f"{TITLE}: {text}")
    if not _ui_enabled():
        return
    icon = binaryninja.MessageBoxIcon.ErrorIcon if error else binaryninja.MessageBoxIcon.InformationIcon

    def show() -> None:
        binaryninja.show_message_box(title, text, binaryninja.MessageBoxButtonSet.OKButtonSet, icon)

    try:
        on_main = bool(binaryninja.is_main_thread())
    except Exception:
        on_main = False
    if on_main:
        show()
    else:
        binaryninja.execute_on_main_thread(show)


def _view_key(bv: Any) -> Any:
    """Identifies one view: the views of one file (Raw, ELF, ...) share the session but not the key."""
    session = getattr(getattr(bv, "file", None), "session_id", None)
    if isinstance(session, int):
        return session, str(getattr(bv, "view_type", "") or "")
    return id(bv)


def _bounded_put(store: Dict[Any, Any], key: Any, value: Any) -> None:
    store.pop(key, None)
    store[key] = value
    bn_adapter.trim_oldest(store, _LAST_LIMIT)


def _remember(bv: Any, result: Any) -> None:
    key = _view_key(bv)
    _bounded_put(_LAST, key, result)
    if bn_adapter.is_partial(result):
        return
    if isinstance(result, (HeapReport, ArenaSet)):
        _bounded_put(_LAST_WIDE, key, result)
    else:
        _LAST_WIDE.pop(key, None)


def _remembered(bv: Any) -> Any:
    return _LAST.get(_view_key(bv))


def _remembered_wide(bv: Any) -> Any:
    """The heap-wide result shown with the last one when that walked no heap (else ``None``)."""
    last = _remembered(bv)
    if not bn_adapter.is_partial(last):
        return None
    return _LAST_WIDE.get(_view_key(bv))


# ---------------------------------------------------------------------------
# the background task
# ---------------------------------------------------------------------------


class HeapTask(binaryninja.BackgroundTaskThread):
    """Runs an analysis off the UI thread, then stores, annotates and shows the result.

    Progress text names the current stage; Cancel stops the analysis at the
    next check (every few thousand chunks or list entries) without storing or
    annotating anything.
    """

    def __init__(
        self,
        bv: Any,
        title: str,
        *,
        heap_start: Optional[int] = None,
        arena_addr: Optional[int] = None,
        tcache_addr: Optional[int] = None,
        main_arena: Optional[int] = None,
        discover: bool = False,
        all_arenas: bool = False,
        notes: Tuple[str, ...] = (),
        find_arena: bool = False,
    ) -> None:
        super().__init__(f"{TITLE}: {title}...", True)
        self.bv = bv
        self.key = _view_key(bv)
        self.title = title
        self.heap_start = heap_start
        self.arena_addr = arena_addr
        self.tcache_addr = tcache_addr
        self.main_arena = main_arena
        self.discover = discover
        self.all_arenas = all_arenas
        self.extra_notes = notes
        self.find_arena = find_arena
        self.report: Optional[Any] = None
        self.error: Optional[str] = None
        self.annotated = 0
        self.was_cancelled = False

    def _on_progress(self, stage: str) -> bool:
        self.progress = f"{TITLE}: {self.title}: {stage}..."
        return not self.cancelled

    def _locate_arena(self, options: Any) -> Tuple[str, ...]:
        """Find the arena of ``heap_start`` without symbols (in the task, so the UI stays responsive).

        A thread heap names its arena itself.  Otherwise the arena is looked
        for from the heap's top chunk; only when that fails is the user asked,
        on the main thread.
        """
        bv = self.bv
        self._check_cancel("looking for the arena")
        if self.heap_start is None or bn_adapter.looks_like_thread_heap(bv, self.heap_start, options):
            return ()
        found = bn_adapter.find_arena_for_heap(bv, self.heap_start, options, progress=self._on_progress)
        if found is not None:
            self.arena_addr, how = found
            return (f"no main_arena symbol: the arena was {how}",)
        self._check_cancel("asking for the arena")
        self.arena_addr = _ask_arena(bv, HEAP_PROMPT)
        return ()

    def _check_cancel(self, stage: str) -> None:
        if not self._on_progress(stage):
            raise AnalysisCancelled(f"cancelled during: {stage}")

    def _analyze(self, options: Any, max_bytes: int) -> Any:
        bv = self.bv
        if self.all_arenas:
            if self.main_arena is None:
                raise ParseError("analysing all arenas needs main_arena")
            return bn_adapter.analyze_view_arenas(bv, self.main_arena, options=options, max_bytes=max_bytes,
                                                  progress=self._on_progress)
        return bn_adapter.analyze_view(bv, heap_start=self.heap_start, arena_addr=self.arena_addr,
                                       tcache_addr=self.tcache_addr, options=options, max_bytes=max_bytes,
                                       main_arena=self.main_arena, discover=self.discover, progress=self._on_progress)

    def _check_cancel(self, stage: str) -> None:
        """``check_cancel`` for :func:`~.bn_adapter.annotate`: shows ``stage``, raises on Cancel."""
        if not self._on_progress(stage):
            raise AnalysisCancelled(f"cancelled during: {stage}")

    def run(self) -> None:
        stored = False
        try:
            bv = self.bv
            self._on_progress("reading settings and the glibc version")
            options = bn_adapter.options_from_settings(bv, progress=self._on_progress)
            notes = tuple(self.extra_notes)
            if self.find_arena:
                notes += self._locate_arena(options)
            if notes:
                options = _with_notes(options, notes)
            # Binary Ninja stores number settings outside their registered range: clamp to it.
            max_bytes = min(max(bn_adapter.setting("heap_lens.maxReadBytes", "int", bn_adapter.DEFAULT_MAX_READ, bv),
                                4096), 1 << 32)
            result = self._analyze(options, max_bytes)
            if self.cancelled:
                raise AnalysisCancelled("cancelled after the analysis")
            partial = bn_adapter.is_partial(result)
            if partial and bn_adapter.has_heap_wide_report(bv, use_hint=True):
                result = replace(result, notes=tuple(result.notes) + (KEPT_NOTE,))
            self.report = result
            self.progress = f"{TITLE}: saving results..."
            bn_adapter.store_report(bv, result)
            stored = True
            _remember(bv, result)
            if bn_adapter.setting("heap_lens.annotate", "bool", True, bv):
                limit = min(max(bn_adapter.setting("heap_lens.maxComments", "int", 10_000, bv), 0), 1_000_000)
                tags = bn_adapter.setting("heap_lens.tagIssues", "bool", True, bv)
                self.annotated = bn_adapter.annotate(bv, result, max_comments=limit, tags=tags,
                                                     keep_previous=partial,
                                                     check_cancel=self._check_cancel).annotated
            if bn_adapter.setting("heap_lens.applyTypes", "bool", False, bv):
                bn_adapter.apply_types(bv, result)
            markdown, plain, summary = _render(result)
            bn_adapter.show_report(bv, f"{TITLE}: {self.title}", markdown, plain)
            binaryninja.log_info(f"{TITLE}: {summary}")
        except AnalysisCancelled:
            self.was_cancelled = True
            self.report = None
            self.progress = f"{TITLE}: cancelled"
            if stored:
                binaryninja.log_warn(f"{TITLE}: {self.title}: cancelled while annotating; the report was stored, "
                                     f"the partial annotation was undone")
            else:
                binaryninja.log_warn(f"{TITLE}: {self.title}: cancelled; nothing was stored or annotated")
        except ParseError as exc:
            self.error = str(exc)
            _message(f"{self.title}: {exc}", error=True)
        except Exception as exc:  # keep the worker from dying silently on unexpected API failures
            self.error = f"unexpected error: {exc!r}"
            _message(f"{self.title}: unexpected error: {exc!r}", error=True)
        finally:
            if _RUNNING.get(self.key) is self:
                _RUNNING.pop(self.key, None)
            self.finish()


BUSY = "Heap Lens is already analysing this view; wait for it to finish or cancel it."


def _start(bv: Any, task: Any) -> Optional[Any]:
    """Start ``task`` unless an analysis or clear of the same view is still running (then say so, return ``None``).

    The check runs on the main thread, where the commands run, and dictionary
    operations are atomic, so no lock is needed.
    """
    key = _view_key(bv)
    running = _RUNNING.get(key)
    if running is not None and not getattr(running, "finished", True):
        _message(BUSY)
        return None
    _RUNNING[key] = task
    try:
        task.start()
    except BaseException:
        if _RUNNING.get(key) is task:
            _RUNNING.pop(key, None)
        raise
    return task


class _CommandTask(binaryninja.BackgroundTaskThread):
    """Runs the work of one command off the UI thread (Show Chunk, Show Last Report, Export, Clear Annotations).

    ``work(task)`` returns the command's result, kept in :attr:`result`; it
    calls :meth:`check_cancel` between its phases.  A failure is logged and
    shown with :func:`_message` (which moves the message box to the main
    thread) and its text is kept in :attr:`error`.
    """

    def __init__(self, title: str, work: Callable[["_CommandTask"], Any]) -> None:
        super().__init__(f"{TITLE}: {title}...", True)
        self.title = title
        self._work = work
        self.result: Any = None
        self.error: Optional[str] = None
        self.was_cancelled = False
        self.key: Any = None
        """The view key under which :func:`_start` registered this task in ``_RUNNING`` (else ``None``)."""

    def is_cancelled(self) -> bool:
        return bool(self.cancelled)

    def check_cancel(self, stage: str) -> None:
        """Show ``stage`` as the progress; raises :class:`AnalysisCancelled` when Cancel was pressed."""
        self.progress = f"{TITLE}: {self.title}: {stage}..."
        if self.cancelled:
            raise AnalysisCancelled(f"cancelled during: {stage}")

    def run(self) -> None:
        try:
            self.result = self._work(self)
        except AnalysisCancelled:
            self.was_cancelled = True
            self.result = None
            self.progress = f"{TITLE}: cancelled"
            binaryninja.log_warn(f"{TITLE}: {self.title}: cancelled")
        except ParseError as exc:
            self.error = str(exc)
            _message(f"{self.title}: {exc}", error=True)
        except Exception as exc:  # keep the worker from dying silently on unexpected API failures
            self.error = f"unexpected error: {exc!r}"
            _message(f"{self.title}: unexpected error: {exc!r}", error=True)
        finally:
            if self.key is not None and _RUNNING.get(self.key) is self:
                _RUNNING.pop(self.key, None)
            self.finish()


def _run_command(title: str, work: Callable[[_CommandTask], Any]) -> _CommandTask:
    task = _CommandTask(title, work)
    task.start()
    return task


KEPT_NOTE = ("this inspection walked no heap, so the stored report, comments and issue tags of the earlier "
             "analysis were kept and this one's were added beside them; Show Last Report shows both")


def _ask_arena(bv: Any, prompt_text: str) -> Optional[int]:
    """:func:`~.bn_adapter.resolve_arena_address` with its prompt, run on the main thread when in the UI."""
    answer: List[Optional[int]] = [None]

    def ask() -> None:
        answer[0] = bn_adapter.resolve_arena_address(bv, prompt=True, prompt_text=prompt_text)

    try:
        on_main = bool(binaryninja.is_main_thread())
    except Exception:
        on_main = False
    if on_main or not _ui_enabled():
        ask()
    else:
        binaryninja.execute_on_main_thread_and_wait(ask)
    return answer[0]


def _with_notes(options: Any, notes: Tuple[str, ...]) -> Any:
    return replace(options, setting_notes=tuple(options.setting_notes) + tuple(notes))


def _render(result: Any) -> Tuple[str, str, str]:
    if isinstance(result, ArenaSet):
        summary = (f"{len(result.reports)} arena(s), {result.error_count} error(s), "
                   f"{result.warning_count} warning(s)")
        return format_arena_set(result, links=True), format_arena_set(result), summary
    return format_report(result, links=True), format_report(result), summary_line(result)


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------


def _valid_view(bv: Any) -> bool:
    try:
        return bn_adapter.supported_view(bv)
    except Exception:  # validity callbacks must never raise into the UI
        return False


def _valid_address(bv: Any, addr: Any) -> bool:
    return _valid_view(bv) and isinstance(addr, int) and not isinstance(addr, bool) and addr >= 0


HEAP_PROMPT = ("main_arena was not found in this view. Enter the address of the malloc_state that owns this heap "
               "(for example main_arena), or cancel to analyse without an arena (fastbins and bins are then not "
               "walked)")
MAIN_PROMPT = ("main_arena was not found in this view. Enter the address of main_arena (struct malloc_state), or "
               "cancel and run 'Analyze Heap Starting Here' on the start of the [heap] segment, which finds the arena "
               "from the heap's top chunk")


def analyze_heap_command(bv: Any, addr: int) -> Optional[HeapTask]:
    """Analyse the heap whose first chunk (or thread-heap heap_info) is at ``addr``.

    Only the cheap lookups (the setting and the symbol) run here; looking for
    the arena from the top chunk, which walks the heap and searches the view,
    runs in the background task.
    """
    _prepare(bv)
    arena = bn_adapter.arena_setting(bv)
    main = bn_adapter.find_main_arena(bv)
    return _start(bv, HeapTask(bv, f"heap at {addr:#x}", heap_start=addr, arena_addr=arena, main_arena=main,
                               find_arena=arena is None and main is None))


def _main_arena(bv: Any) -> Optional[int]:
    found = bn_adapter.resolve_arena_address(bv, prompt=True, prompt_text=MAIN_PROMPT)
    if found is None:
        _message("No main_arena: the view has no main_arena symbol and none was entered. Set "
                 "heap_lens.arenaAddress for this view, or select the heap start and run 'Analyze Heap Starting "
                 "Here'.", error=True)
    return found


def analyze_main_heap_command(bv: Any) -> Optional[HeapTask]:
    """Locate main_arena and its heap, then analyse it."""
    _prepare(bv)
    main = _main_arena(bv)
    if main is None:
        return None
    return _start(bv, HeapTask(bv, "main heap", arena_addr=main, main_arena=main, discover=True))


def analyze_all_arenas_command(bv: Any) -> Optional[HeapTask]:
    """Follow main_arena.next and analyse every arena with its heaps."""
    _prepare(bv)
    main = _main_arena(bv)
    if main is None:
        return None
    return _start(bv, HeapTask(bv, "all arenas", main_arena=main, all_arenas=True))


def inspect_arena_command(bv: Any, addr: int) -> Optional[HeapTask]:
    """Decode the malloc_state at ``addr``, walk its bins and the heap(s) it owns."""
    _prepare(bv)
    main = bn_adapter.find_main_arena(bv)
    return _start(bv, HeapTask(bv, f"arena at {addr:#x}", arena_addr=addr, main_arena=main, discover=True))


def inspect_tcache_command(bv: Any, addr: int) -> Optional[HeapTask]:
    """Decode the tcache_perthread_struct at ``addr`` (or the one whose chunk header is at ``addr``)."""
    _prepare(bv)
    tcache, note = bn_adapter.tcache_from_selection(bv, addr)
    return _start(bv, HeapTask(bv, f"tcache at {tcache:#x}", tcache_addr=tcache, notes=(note,) if note else ()))


def _show_chunk(bv: Any, addr: int, *, user_pointer: bool) -> _CommandTask:
    """Decode and show a chunk in a background task; its ``result`` is the Markdown text (``None`` on failure).

    Reading the stored layout and, without one, searching the view for the
    libc version string can take a while on a large view.
    """
    _prepare(bv)

    def work(task: _CommandTask) -> str:
        def progress(stage: str) -> bool:
            task.check_cancel(stage)
            return True

        task.check_cancel("reading the chunk")
        view, params = bn_adapter.inspect_chunk_at(bv, addr, user_pointer=user_pointer, progress=progress)
        text = format_chunk_view(view, params, links=True)
        chunk = view.chunk
        binaryninja.log_info(f"{TITLE}: chunk {chunk.addr:#x} size {chunk.size:#x} flags {chunk.flag_text()}"
                             + (f"; {len(view.warnings)} warning(s)" if view.warnings else ""))
        task.check_cancel("showing the chunk")
        bn_adapter.show_report(bv, f"{TITLE}: chunk at {chunk.addr:#x}", text, format_chunk_view(view, params))
        return text

    return _run_command(f"chunk at {addr:#x}", work)


def show_chunk_command(bv: Any, addr: int) -> _CommandTask:
    """Decode the chunk header at ``addr`` and show it."""
    return _show_chunk(bv, addr, user_pointer=False)


def show_user_chunk_command(bv: Any, addr: int) -> _CommandTask:
    """Decode the chunk whose user pointer (malloc's return value) is ``addr``."""
    return _show_chunk(bv, addr, user_pointer=True)


NO_REPORT = ("No Heap Lens report is stored for this view yet. Run 'Analyze Heap Starting Here', 'Analyze Main "
             "Heap' or 'Analyze All Arenas' first.")


SEPARATOR = "\n\n---\n\n"


def show_last_report_command(bv: Any) -> _CommandTask:
    """Show the last report again (the full one from this session, else the stored summary).

    When the last command walked no heap (a tcache or arena inspection), the
    heap-wide report before it is shown first, then the inspection.  Loading
    and rendering run in a background task; its ``result`` is the Markdown
    text (``None`` when there is no report).
    """
    _prepare(bv)
    result = _remembered(bv)
    wide = _remembered_wide(bv)

    def work(task: _CommandTask) -> Optional[str]:
        if isinstance(result, (HeapReport, ArenaSet)):
            task.check_cancel("rendering the report")
            markdown, plain, _ = _render(result)
            if wide is not None:
                wide_markdown, wide_plain, _ = _render(wide)
                markdown, plain = wide_markdown + SEPARATOR + markdown, wide_plain + SEPARATOR + plain
        else:
            task.check_cancel("loading the stored report")
            stored = bn_adapter.load_report(bv)
            if stored is None:
                _message(NO_REPORT)
                return None
            task.check_cancel("rendering the stored report")
            markdown = format_stored_report(stored, links=True)
            plain = format_stored_report(stored)
            inspection = bn_adapter.load_inspection(bv)
            if inspection is not None:
                markdown += SEPARATOR + format_stored_report(inspection, links=True)
                plain += SEPARATOR + format_stored_report(inspection)
        task.check_cancel("showing the report")
        bn_adapter.show_report(bv, f"{TITLE}: last report", markdown, plain)
        return markdown

    return _run_command("last report", work)


def export_report_command(bv: Any) -> Optional[_CommandTask]:
    """Write the last report as JSON (complete for this session's analysis, else the stored summary).

    After an inspection that walked no heap, the heap-wide report is written
    with the inspection under ``last_inspection``.  The file name is asked
    for here, on the main thread; building and writing the JSON run in a
    background task whose ``result`` is the path written (``None`` on
    failure).  ``None`` is returned when there is nothing to export or the
    dialog was cancelled.

    When the view holds the small report hint (:func:`~.bn_adapter.report_meta`),
    the stored report itself is read in the background task instead of on the
    main thread; a view without the hint (saved by an older Heap Lens) reads
    it here once and gains the hint in the task, after a file was chosen, so
    a cancelled dialog leaves the view unchanged.  A hint that outlived its
    report cannot be noticed before the dialog: the task then shows NO_REPORT,
    returns ``None`` and drops the hint, so the next export stops at once.
    """
    _prepare(bv)
    result = _remembered(bv)
    stored: Optional[Dict[str, Any]] = None
    load_later = False
    if not isinstance(result, (HeapReport, ArenaSet)):
        if bn_adapter.report_meta(bv) is not None:
            load_later = True
        else:
            stored = bn_adapter.load_report(bv)
            if stored is None:
                _message(NO_REPORT)
                return None
    add_hint = stored is not None
    path = binaryninja.get_save_filename_input("Export Heap Lens report as JSON", "json", "heap-lens-report.json")
    if not path:
        return None
    path = path.decode() if isinstance(path, bytes) else str(path)
    wide = _remembered_wide(bv)

    def work(task: _CommandTask) -> Optional[str]:
        nonlocal stored
        task.check_cancel("collecting the report")
        if load_later:
            stored = bn_adapter.load_report(bv)
            if stored is None:  # the hint outlived its report: has_heap_wide_report drops it
                bn_adapter.has_heap_wide_report(bv, use_hint=True)
                _message(NO_REPORT)
                return None
        elif add_hint:
            bn_adapter.write_report_meta(bv, stored)
        if stored is None:
            data: Any = bn_adapter.result_to_dict(result, max_items=10_000_000)
            if wide is not None:
                task.check_cancel("collecting the heap-wide report")
                data = dict(bn_adapter.result_to_dict(wide, max_items=10_000_000), last_inspection=data)
        else:
            data = stored
            inspection = bn_adapter.load_inspection(bv)
            if inspection is not None:
                data = dict(data, last_inspection=inspection)
        task.check_cancel("writing the JSON file")
        try:
            bn_adapter.write_json(path, data, cancelled=task.is_cancelled)
        except OSError as exc:
            task.error = f"could not write {path}: {exc}"
            _message(task.error, error=True)
            return None
        _message(f"Report written to {path}")
        return path

    return _run_command("export", work)


def remove_annotations_command(bv: Any) -> Optional[_CommandTask]:
    """Remove the comments, tags and applied structures Heap Lens added to this view.

    Runs in a background task (one undo action); its ``result`` is the
    number of addresses whose comments were cleaned.  Like an analysis it
    is registered per view, so it never interleaves with an analysis that
    stores and annotates the same view (``None`` when one is running).
    """
    _prepare(bv)

    def work(task: _CommandTask) -> int:
        task.check_cancel("removing the annotations")
        result = bn_adapter.clear_annotations(bv, task.check_cancel)
        parts = [f"comments at {result.comments} address(es)", f"{result.tags} issue tag(s)"]
        if result.types:
            parts.append(f"{result.types} applied structure(s)")
        if result.type_names:
            parts.append(f"{result.type_names} structure type(s)")
        _message("Removed " + ", ".join(parts) + ".")
        return result.comments

    task = _CommandTask("clear annotations", work)
    task.key = _view_key(bv)
    return _start(bv, task)


COMMANDS: List[Tuple[str, str, str, Callable[..., Any], Callable[..., bool]]] = [
    ("address", "Heap Lens\\Analyze Heap Starting Here",
     "Select the first chunk of a heap: the start of the [heap] mapping (main arena), or the start of a thread "
     "heap (its heap_info). Walks the chunks, the arena's free lists and the tcache and reports inconsistencies.",
     analyze_heap_command, _valid_address),
    ("view", "Heap Lens\\Analyze Main Heap",
     "Find main_arena (setting, symbol or prompt), locate its heap from mp_.sbrk_base or the top chunk, and "
     "analyse it.", analyze_main_heap_command, _valid_view),
    ("view", "Heap Lens\\Analyze All Arenas",
     "Follow main_arena.next through every arena and analyse each one with all of its heaps.",
     analyze_all_arenas_command, _valid_view),
    ("address", "Heap Lens\\Inspect Arena (malloc_state) Here",
     "Select a struct malloc_state such as main_arena. Decodes it and walks its free lists and the heap(s) it "
     "owns.", inspect_arena_command, _valid_address),
    ("address", "Heap Lens\\Inspect tcache_perthread_struct Here",
     "Select the tcache struct: the user data of the heap's first chunk (heap start + 2 * pointer size). The "
     "chunk header is accepted too.", inspect_tcache_command, _valid_address),
    ("address", "Heap Lens\\Show Chunk Header Here",
     "Select a chunk header (prev_size, size). Decodes it with its links, state and bins.",
     show_chunk_command, _valid_address),
    ("address", "Heap Lens\\Show Chunk for User Pointer Here",
     "Select a pointer malloc() returned; the chunk header 2 * pointer size below it is decoded.",
     show_user_chunk_command, _valid_address),
    ("view", "Heap Lens\\Show Last Report",
     "Show the last Heap Lens report of this view again.", show_last_report_command, _valid_view),
    ("view", "Heap Lens\\Export Last Report as JSON...",
     "Save the last Heap Lens report of this view as a JSON file.", export_report_command, _valid_view),
    ("view", "Heap Lens\\Clear Annotations",
     "Remove the comments, issue tags and applied structures Heap Lens added to this view.",
     remove_annotations_command, _valid_view),
]


def register() -> bool:
    """Register settings and commands once; later calls do nothing and return ``False``."""
    global _REGISTERED
    if _REGISTERED:
        return False
    _register_settings()
    for kind, name, description, action, is_valid in COMMANDS:
        if kind == "address":
            binaryninja.PluginCommand.register_for_address(name, description, action, is_valid)
        else:
            binaryninja.PluginCommand.register(name, description, action, is_valid)
    _REGISTERED = True
    return True
