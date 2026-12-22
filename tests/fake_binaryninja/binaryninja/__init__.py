"""Minimal stand-in for the Binary Ninja Python API, used only by the tests.

Only what Heap Lens touches exists here.  Signatures and enum values follow
the real ``binaryninja`` package (``tests/test_api_conformance.py`` compares
them with a local installation when one is available).  Everything the tests
inspect (registered commands, settings, log lines, reports, prompts) is
recorded on module level objects; :func:`_reset` clears it between tests.
"""

from __future__ import annotations

import contextlib
import enum
import json
import types
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

__version__ = "5.2.0-fake"

# ---------------------------------------------------------------------------
# logging
# ---------------------------------------------------------------------------

LOG: List[Tuple[str, str]] = []


def log_debug(text: Any, logger: str = "") -> None:
    LOG.append(("debug", str(text)))


def log_info(text: Any, logger: str = "") -> None:
    LOG.append(("info", str(text)))


def log_warn(text: Any, logger: str = "") -> None:
    LOG.append(("warn", str(text)))


def log_error(text: Any, logger: str = "") -> None:
    LOG.append(("error", str(text)))


# ---------------------------------------------------------------------------
# enums (values copied from binaryninja/enums.py)
# ---------------------------------------------------------------------------


class Endianness(enum.IntEnum):
    LittleEndian = 0
    BigEndian = 1


class SymbolType(enum.IntEnum):
    FunctionSymbol = 0
    ImportAddressSymbol = 1
    ImportedFunctionSymbol = 2
    DataSymbol = 3
    ImportedDataSymbol = 4
    ExternalSymbol = 5
    LibraryFunctionSymbol = 6
    SymbolicFunctionSymbol = 7
    LocalLabelSymbol = 8


class HighlightStandardColor(enum.IntEnum):
    NoHighlightColor = 0
    BlueHighlightColor = 1
    GreenHighlightColor = 2
    CyanHighlightColor = 3
    RedHighlightColor = 4
    MagentaHighlightColor = 5
    YellowHighlightColor = 6
    OrangeHighlightColor = 7
    WhiteHighlightColor = 8
    BlackHighlightColor = 9


class SegmentFlag(enum.IntFlag):
    SegmentExecutable = 1
    SegmentWritable = 2
    SegmentReadable = 4
    SegmentContainsData = 8
    SegmentContainsCode = 16
    SegmentDenyWrite = 32
    SegmentDenyExecute = 64


class SectionSemantics(enum.IntEnum):
    DefaultSectionSemantics = 0
    ReadOnlyCodeSectionSemantics = 1
    ReadOnlyDataSectionSemantics = 2
    ReadWriteDataSectionSemantics = 3
    ExternalSectionSemantics = 4


class MessageBoxButtonSet(enum.IntEnum):
    OKButtonSet = 0
    YesNoButtonSet = 1
    YesNoCancelButtonSet = 2


class MessageBoxIcon(enum.IntEnum):
    InformationIcon = 0
    QuestionIcon = 1
    WarningIcon = 2
    ErrorIcon = 3


class MessageBoxButtonResult(enum.IntEnum):
    NoButton = 0
    YesButton = 1
    OKButton = 2
    CancelButton = 3


class SettingsScope(enum.IntFlag):
    SettingsInvalidScope = 0
    SettingsAutoScope = 1
    SettingsDefaultScope = 2
    SettingsUserScope = 4
    SettingsProjectScope = 8
    SettingsResourceScope = 16


# ---------------------------------------------------------------------------
# settings
# ---------------------------------------------------------------------------

_SETTING_TYPES: Dict[str, Any] = {"array": list, "boolean": bool, "number": (int, float), "string": str,
                                  "object": dict}
_ALLOWED_PROPERTIES = {
    "title", "type", "sorted", "isSerialized", "enum", "enumDescriptions", "minValue", "maxValue", "precision",
    "default", "aliases", "description", "ignore", "message", "readOnly", "optional", "hidden",
    "requiresRestart", "uiSelectionAction",
}
_SCOPE_NAMES = {"SettingsDefaultScope", "SettingsUserScope", "SettingsProjectScope", "SettingsResourceScope"}


class Settings:
    """Dictionary backed settings that validate registrations roughly like the core schema.

    ``values`` is the user scope (where calls without a scope and without a
    resource write); ``project_values`` and ``resource_values`` (per view)
    are the project and resource scopes.  A value is read from the view's
    resource scope, then the project scope, then the user scope, then the
    default.  Keys of older plugin versions can be saved with :meth:`_save`.
    """

    groups: Dict[str, str] = {}
    schema: Dict[str, Dict[str, Any]] = {}
    values: Dict[str, Any] = {}
    project_values: Dict[str, Any] = {}
    resource_values: Dict[int, Dict[str, Any]] = {}
    rejected: List[Tuple[str, str]] = []

    def __init__(self, instance_id: str = "default", handle: Any = None) -> None:
        self.instance_id = instance_id

    def register_group(self, group: str, title: str) -> bool:
        Settings.groups[group] = title
        return True

    def register_setting(self, key: str, properties: str) -> bool:
        try:
            props = json.loads(properties)
        except (TypeError, ValueError):
            Settings.rejected.append((key, "invalid JSON"))
            return False
        problem = self._validate(key, props)
        if problem:
            Settings.rejected.append((key, problem))
            return False
        Settings.schema[key] = props
        return True

    @staticmethod
    def _validate(key: str, props: Any) -> Optional[str]:
        if not isinstance(props, dict):
            return "properties must be an object"
        if "." not in key or key.split(".", 1)[0] not in Settings.groups:
            return "unknown group"
        for required in ("title", "type", "description"):
            if not isinstance(props.get(required), str) or not props[required]:
                return f"missing {required}"
        if props["type"] not in _SETTING_TYPES:
            return "bad type"
        unknown = set(props) - _ALLOWED_PROPERTIES
        if unknown:
            return f"unknown properties {sorted(unknown)}"
        default = props.get("default")
        if default is not None:
            if isinstance(default, bool) != (props["type"] == "boolean"):
                return "default has the wrong type"
            if not isinstance(default, _SETTING_TYPES[props["type"]]):
                return "default has the wrong type"
            if props["type"] == "number":
                if "minValue" in props and default < props["minValue"]:
                    return "default below minValue"
                if "maxValue" in props and default > props["maxValue"]:
                    return "default above maxValue"
            if "enum" in props and default not in props["enum"]:
                return "default not in enum"
        if "enumDescriptions" in props and len(props["enumDescriptions"]) != len(props.get("enum", [])):
            return "enumDescriptions length mismatch"
        for scope in props.get("ignore", []):
            if scope not in _SCOPE_NAMES:
                return f"bad ignore scope {scope}"
        return None

    def contains(self, key: str) -> bool:
        return key in Settings.schema

    @staticmethod
    def _store(resource: Any, scope: SettingsScope) -> Optional[Dict[str, Any]]:
        """The dictionary of one scope (``None`` for a scope that needs a resource and has none)."""
        if scope == SettingsScope.SettingsResourceScope or (scope == SettingsScope.SettingsAutoScope
                                                            and resource is not None):
            if resource is None:
                return None
            return Settings.resource_values.setdefault(id(resource), {})
        if scope == SettingsScope.SettingsProjectScope:
            return Settings.project_values
        if scope in (SettingsScope.SettingsUserScope, SettingsScope.SettingsAutoScope):
            return Settings.values
        return None

    def _get(self, key: str, resource: Any = None) -> Any:
        stores = [Settings.values]
        if resource is not None:
            stores = [Settings.resource_values.get(id(resource), {}), Settings.project_values] + stores
        for store in stores:
            if key in store:
                return store[key]
        return Settings.schema.get(key, {}).get("default")

    def get_bool(self, key: str, resource: Any = None) -> bool:
        return bool(self._get(key, resource) or False)

    def get_integer(self, key: str, resource: Any = None) -> int:
        return int(self._get(key, resource) or 0)

    def get_string(self, key: str, resource: Any = None) -> str:
        value = self._get(key, resource)
        return "" if value is None else str(value)

    def get_json(self, key: str, resource: Any = None) -> str:
        return json.dumps(self._get(key, resource))

    def _set(self, key: str, value: Any, resource: Any = None,
             scope: SettingsScope = SettingsScope.SettingsAutoScope) -> bool:
        store = self._store(resource, scope)
        if key not in Settings.schema or store is None:
            return False
        store[key] = value
        return True

    def set_bool(self, key: str, value: bool, resource: Any = None,
                 scope: SettingsScope = SettingsScope.SettingsAutoScope) -> bool:
        return self._set(key, bool(value), resource, scope)

    def set_integer(self, key: str, value: int, resource: Any = None,
                    scope: SettingsScope = SettingsScope.SettingsAutoScope) -> bool:
        return self._set(key, int(value), resource, scope)

    def set_string(self, key: str, value: str, resource: Any = None,
                   scope: SettingsScope = SettingsScope.SettingsAutoScope) -> bool:
        return self._set(key, str(value), resource, scope)

    def serialize_settings(self, resource: Any = None,
                           scope: SettingsScope = SettingsScope.SettingsAutoScope) -> str:
        store = self._store(resource, scope)
        return json.dumps(store if store is not None else {})

    @classmethod
    def _save(cls, key: str, value: Any, scope: SettingsScope = SettingsScope.SettingsUserScope,
              resource: Any = None) -> None:
        """Test helper: a value saved in a scope under any key (for example one an older version used)."""
        store = cls._store(resource, scope)
        assert store is not None, "the resource scope needs a resource"
        store[key] = value

    @classmethod
    def _reset(cls) -> None:
        cls.groups = {}
        cls.schema = {}
        cls.values = {}
        cls.project_values = {}
        cls.resource_values = {}
        cls.rejected = []


# ---------------------------------------------------------------------------
# plugin commands and background tasks
# ---------------------------------------------------------------------------


@dataclass
class RegisteredCommand:
    kind: str
    name: str
    description: str
    action: Callable[..., Any]
    is_valid: Optional[Callable[..., bool]]


class PluginCommand:
    """Records registrations in :attr:`registered` instead of talking to a core."""

    registered: List[RegisteredCommand] = []

    @classmethod
    def _add(cls, kind: str, name: str, description: str, action: Any, is_valid: Any) -> None:
        if not isinstance(name, str) or not name or not callable(action):
            raise TypeError("a command needs a name and a callable action")
        if is_valid is not None and not callable(is_valid):
            raise TypeError("is_valid must be callable")
        cls.registered.append(RegisteredCommand(kind, name, description, action, is_valid))

    @classmethod
    def register(cls, name: str, description: str, action: Callable[..., Any],
                 is_valid: Optional[Callable[..., bool]] = None) -> None:
        cls._add("view", name, description, action, is_valid)

    @classmethod
    def register_for_address(cls, name: str, description: str, action: Callable[..., Any],
                             is_valid: Optional[Callable[..., bool]] = None) -> None:
        cls._add("address", name, description, action, is_valid)

    @classmethod
    def register_for_range(cls, name: str, description: str, action: Callable[..., Any],
                           is_valid: Optional[Callable[..., bool]] = None) -> None:
        cls._add("range", name, description, action, is_valid)

    @classmethod
    def register_for_function(cls, name: str, description: str, action: Callable[..., Any],
                              is_valid: Optional[Callable[..., bool]] = None) -> None:
        cls._add("function", name, description, action, is_valid)

    @classmethod
    def _reset(cls) -> None:
        cls.registered = []


class BackgroundTask:
    def __init__(self, initial_progress_text: str = "", can_cancel: bool = False, handle: Any = None) -> None:
        self._progress = initial_progress_text
        self._can_cancel = can_cancel
        self._cancelled = False
        self._finished = False
        self.progress_history: List[str] = [initial_progress_text]

    @property
    def progress(self) -> str:
        return self._progress

    @progress.setter
    def progress(self, value: str) -> None:
        self._progress = str(value)
        self.progress_history.append(self._progress)

    @property
    def can_cancel(self) -> bool:
        return self._can_cancel

    @property
    def finished(self) -> bool:
        return self._finished

    def finish(self) -> None:
        self._finished = True

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    @cancelled.setter
    def cancelled(self, value: bool) -> None:
        self._cancelled = bool(value)


class BackgroundTaskThread(BackgroundTask):
    """``start()`` runs ``run()`` synchronously so tests stay deterministic."""

    started: List["BackgroundTaskThread"] = []
    cancel_on_start = False

    def __init__(self, initial_progress_text: str = "", can_cancel: bool = False) -> None:
        super().__init__(initial_progress_text, can_cancel)

    def run(self) -> None:
        pass

    def start(self) -> None:
        BackgroundTaskThread.started.append(self)
        if BackgroundTaskThread.cancel_on_start:
            self._cancelled = True
        self.run()

    def join(self, timeout: Optional[float] = None) -> None:
        pass


# ---------------------------------------------------------------------------
# interaction stubs (scripted answers)
# ---------------------------------------------------------------------------

RESPONSES: Dict[str, List[Any]] = {}
PROMPTS: List[Tuple[str, str, str]] = []
REPORTS: List[Tuple[str, str, str]] = []
MESSAGES: List[Tuple[str, str]] = []
MESSAGE_ICONS: List[Any] = []


def _answer(kind: str, prompt: str, title: str) -> Any:
    PROMPTS.append((kind, prompt, title))
    queue = RESPONSES.get(kind) or []
    return queue.pop(0) if queue else None


def get_address_input(prompt: str, title: str) -> Optional[int]:
    return _answer("address", prompt, title)


def get_int_input(prompt: str, title: str) -> Optional[int]:
    return _answer("int", prompt, title)


def get_text_line_input(prompt: str, title: str) -> Optional[bytes]:
    return _answer("text", prompt, title)


def get_choice_input(prompt: str, title: str, choices: List[str]) -> Optional[int]:
    return _answer("choice", prompt, title)


def show_message_box(title: str, text: str, buttons: MessageBoxButtonSet = MessageBoxButtonSet.OKButtonSet,
                     icon: MessageBoxIcon = MessageBoxIcon.InformationIcon) -> MessageBoxButtonResult:
    MESSAGES.append((title, text))
    MESSAGE_ICONS.append(icon)
    return MessageBoxButtonResult.OKButton


def get_save_filename_input(prompt: str, ext: str = "", default_name: str = "") -> Optional[str]:
    return _answer("save", prompt, default_name)


# ---------------------------------------------------------------------------
# UI state and the main thread
# ---------------------------------------------------------------------------

UI_STATE = {"ui": True, "main": False}
MAIN_THREAD_CALLS: List[Any] = []
MAIN_THREAD_WAIT_CALLS: List[Any] = []


def core_ui_enabled() -> bool:
    return bool(UI_STATE["ui"])


def is_main_thread() -> bool:
    return bool(UI_STATE["main"])


def execute_on_main_thread(func: Callable[[], Any]) -> None:
    """Runs ``func`` right away (the tests have no event loop) and records the call."""
    MAIN_THREAD_CALLS.append(func)
    func()


def execute_on_main_thread_and_wait(func: Callable[[], Any]) -> None:
    """Runs ``func`` right away, as the real one does before it returns, and records the call."""
    MAIN_THREAD_WAIT_CALLS.append(func)
    func()


def show_markdown_report(title: str, contents: str, plaintext: str = "") -> None:
    REPORTS.append((title, contents, plaintext))


def show_plain_text_report(title: str, contents: str) -> None:
    REPORTS.append((title, contents, contents))


interaction = types.SimpleNamespace(
    get_address_input=get_address_input,
    get_int_input=get_int_input,
    get_text_line_input=get_text_line_input,
    get_choice_input=get_choice_input,
    show_message_box=show_message_box,
    get_save_filename_input=get_save_filename_input,
    show_markdown_report=show_markdown_report,
    show_plain_text_report=show_plain_text_report,
)


# ---------------------------------------------------------------------------
# binary view model
# ---------------------------------------------------------------------------


class Architecture:
    def __init__(self, name: str = "x86_64", address_size: int = 8,
                 endianness: Endianness = Endianness.LittleEndian) -> None:
        self.name = name
        self.address_size = address_size
        self.default_int_size = min(address_size, 4)
        self.endianness = endianness

    def __repr__(self) -> str:
        return f"<arch: {self.name}>"


class Segment:
    def __init__(self, start: int, length: int,
                 flags: int = SegmentFlag.SegmentReadable | SegmentFlag.SegmentWritable) -> None:
        self._start = start
        self._length = length
        self.flags = int(flags)

    @property
    def start(self) -> int:
        return self._start

    @property
    def end(self) -> int:
        return self._start + self._length

    @property
    def length(self) -> int:
        return self._length

    def __len__(self) -> int:
        return self._length

    @property
    def readable(self) -> bool:
        return bool(self.flags & SegmentFlag.SegmentReadable)

    @property
    def writable(self) -> bool:
        return bool(self.flags & SegmentFlag.SegmentWritable)

    @property
    def executable(self) -> bool:
        return bool(self.flags & SegmentFlag.SegmentExecutable)


class Section:
    def __init__(self, name: str, start: int, length: int,
                 semantics: SectionSemantics = SectionSemantics.DefaultSectionSemantics) -> None:
        self.name = name
        self.start = start
        self.length = length
        self.semantics = semantics

    @property
    def end(self) -> int:
        return self.start + self.length


class Symbol:
    def __init__(self, sym_type: Any, addr: int, short_name: str, full_name: Optional[str] = None,
                 raw_name: Optional[str] = None) -> None:
        self.type = SymbolType(sym_type) if isinstance(sym_type, int) else sym_type
        self.address = addr
        self.short_name = short_name
        self.full_name = full_name or short_name
        self.raw_name = raw_name or short_name

    @property
    def name(self) -> str:
        return self.full_name

    def __repr__(self) -> str:
        return f"<{self.type.name}: {self.full_name} @ {self.address:#x}>"


class Function:
    def __init__(self, view: "BinaryView", start: int, name: str) -> None:
        self.view = view
        self.start = start
        self.name = name


class FileMetadata:
    _next_session = [1]

    def __init__(self, filename: str) -> None:
        self.filename = filename
        self.original_filename = filename
        self._session_id = FileMetadata._next_session[0]
        FileMetadata._next_session[0] += 1

    @property
    def session_id(self) -> int:
        return self._session_id


class TagType:
    def __init__(self, name: str, icon: str) -> None:
        self.name = name
        self.icon = icon


class Tag:
    def __init__(self, tag_type: TagType, data: str) -> None:
        self.type = tag_type
        self.data = data


class Type:
    """A parsed type: only its name is modelled."""

    def __init__(self, text: str) -> None:
        self.text = text

    def __str__(self) -> str:
        return self.text

    def __repr__(self) -> str:
        return f"<type: {self.text}>"


class BasicTypeParserResult:
    def __init__(self, types: Dict[str, Type]) -> None:
        self.types = types
        self.variables: Dict[str, Type] = {}
        self.functions: Dict[str, Type] = {}


class DataVariable:
    def __init__(self, address: int, var_type: Type) -> None:
        self.address = address
        self.type = var_type


def _check_metadata(value: Any) -> None:
    """Reject what binaryninja.metadata.Metadata rejects (notably None)."""
    if isinstance(value, (bool, int, float, str, bytes)):
        if isinstance(value, int) and not isinstance(value, bool) and not 0 <= value < (1 << 64):
            raise ValueError("integer metadata must fit in an unsigned 64-bit value")
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _check_metadata(item)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("metadata keys must be strings")
            _check_metadata(item)
        return
    raise ValueError(f"{type(value)} is not a supported type: int, bool, str, bytes, float, list, tuple, dict")


def _copy_metadata(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return [_copy_metadata(item) for item in value]
    if isinstance(value, dict):
        return {key: _copy_metadata(item) for key, item in value.items()}
    return value


class BinaryView:
    """Sparse, bytearray backed view with segments, symbols, comments and metadata.

    ``BinaryView(data, start=...)`` maps one blob; :meth:`add_segment` adds
    more (far apart) regions, each optionally shorter than its segment to
    model unbacked tails.
    """

    def __init__(
        self,
        data: bytes = b"",
        *,
        start: int = 0,
        arch: Optional[Architecture] = None,
        segments: Optional[List[Segment]] = None,
        sections: Optional[List[Section]] = None,
        filename: str = "fake.bin",
    ) -> None:
        self._regions: List[Tuple[int, bytearray]] = [(start, bytearray(data))] if data else []
        self._origin = start
        self.arch: Optional[Architecture] = arch if arch is not None else Architecture()
        self.segments: List[Segment] = list(segments) if segments is not None else []
        self.sections: Dict[str, Section] = {section.name: section for section in (sections or [])}
        self.functions: List[Function] = []
        self._symbols: Dict[str, List[Symbol]] = {}
        self._metadata: Dict[str, Any] = {}
        self._comments: Dict[int, str] = {}
        self.undo_log: List[str] = []
        self.reports: List[Tuple[str, str, str]] = []
        self.reads: List[Tuple[int, int]] = []
        self.searches: List[Tuple[int, int]] = []
        self.file = FileMetadata(filename)
        self._tag_types: Dict[str, TagType] = {}
        self._tags: Dict[int, List[Tag]] = {}
        self._types: Dict[str, Type] = {}
        self._data_vars: Dict[int, DataVariable] = {}
        self.parse_failure: Optional[Exception] = None
        self.data_var_failures: Dict[int, Exception] = {}

    def add_segment(self, start: int, data: bytes, length: Optional[int] = None,
                    flags: int = SegmentFlag.SegmentReadable | SegmentFlag.SegmentWritable) -> Segment:
        """Map ``data`` at ``start`` inside a segment of ``length`` bytes (default ``len(data)``)."""
        if data:
            self._regions.append((start, bytearray(data)))
            self._regions.sort(key=lambda region: region[0])
        segment = Segment(start, len(data) if length is None else length, flags)
        self.segments.append(segment)
        self.segments.sort(key=lambda item: item.start)
        return segment

    # geometry ---------------------------------------------------------------
    @property
    def start(self) -> int:
        starts = [region[0] for region in self._regions] + [segment.start for segment in self.segments]
        return min(starts) if starts else self._origin

    @property
    def end(self) -> int:
        ends = [start + len(buf) for start, buf in self._regions] + [segment.end for segment in self.segments]
        return max(ends) if ends else self._origin

    def __len__(self) -> int:
        return self.end - self.start

    @property
    def length(self) -> int:
        return self.end - self.start

    @property
    def address_size(self) -> int:
        return self.arch.address_size if self.arch is not None else 8

    @property
    def endianness(self) -> Endianness:
        return self.arch.endianness if self.arch is not None else Endianness.LittleEndian

    def _locate(self, addr: int) -> Optional[Tuple[int, bytearray]]:
        for start, buf in self._regions:
            if start <= addr < start + len(buf):
                return start, buf
        return None

    def is_valid_offset(self, addr: int) -> bool:
        return self._locate(addr) is not None

    def read(self, addr: int, length: int) -> bytes:
        """Like BinaryView.read: at most ``length`` bytes, stopping at the first unbacked byte."""
        if addr < 0 or length < 0:
            raise ValueError("length and address must both be positive")
        self.reads.append((addr, length))
        out = bytearray()
        position = addr
        while len(out) < length:
            hit = self._locate(position)
            if hit is None:
                break
            start, buf = hit
            take = min(length - len(out), start + len(buf) - position)
            out += buf[position - start:position - start + take]
            position += take
        return bytes(out)

    def write(self, addr: int, data: bytes) -> int:
        written = 0
        for position, byte in enumerate(data, addr):
            hit = self._locate(position)
            if hit is None:
                break
            hit[1][position - hit[0]] = byte
            written += 1
        return written

    def find_next_data(self, start: int, data: bytes, flags: Any = None) -> Optional[int]:
        """Lowest address at or above ``start`` where ``data`` occurs in the backed bytes."""
        best: Optional[int] = None
        for region_start, buf in self._regions:
            offset = max(0, start - region_start)
            found = bytes(buf).find(bytes(data), offset)
            if found >= 0 and (best is None or region_start + found < best):
                best = region_start + found
        return best

    def find_all_data(self, start: int, end: int, data: bytes, flags: Any = None, progress_func: Any = None,
                      match_callback: Any = None) -> Any:
        """Every match that lies wholly in ``[start, end)``, lowest first, like Binary Ninja 6.0.

        Built on :meth:`find_next_data`, so a test that replaces that method
        on an instance changes both.  ``match_callback`` returning ``False``
        or ``progress_func`` returning a false value stops the search.
        """
        self.searches.append((start, end))
        matches = []
        position = start
        while position < end:
            if progress_func is not None and not progress_func(position - start, end - start):
                return False
            found = self.find_next_data(position, data)
            if found is None or found < position or found + len(data) > end:
                break
            if match_callback is None:
                matches.append((found, bytes(data)))
            elif match_callback(found, bytes(data)) is False:
                return True
            position = found + 1
        return matches if match_callback is None else True

    def get_segment_at(self, addr: int) -> Optional[Segment]:
        for segment in self.segments:
            if segment.start <= addr < segment.end:
                return segment
        return None

    def get_sections_at(self, addr: int) -> List[Section]:
        return [section for section in self.sections.values() if section.start <= addr < section.end]

    # functions and symbols -------------------------------------------------
    def add_function(self, addr: int, name: Optional[str] = None) -> Function:
        function = Function(self, addr, name or f"sub_{addr:x}")
        self.functions.append(function)
        return function

    def get_function_at(self, addr: int, plat: Any = None) -> Optional[Function]:
        for function in self.functions:
            if function.start == addr:
                return function
        return None

    def define_user_symbol(self, sym: Symbol) -> None:
        self._symbols.setdefault(sym.raw_name, []).append(sym)

    define_auto_symbol = define_user_symbol

    @property
    def symbols(self) -> Dict[str, List[Symbol]]:
        return {name: list(entries) for name, entries in self._symbols.items()}

    def get_symbol_at(self, addr: int, namespace: Any = None) -> Optional[Symbol]:
        for entries in self._symbols.values():
            for sym in entries:
                if sym.address == addr:
                    return sym
        return None

    def get_symbol_by_raw_name(self, name: str, namespace: Any = None) -> Optional[Symbol]:
        entries = self._symbols.get(name)
        return entries[0] if entries else None

    def get_symbols_by_name(self, name: str, namespace: Any = None,
                            ordered_filter: Optional[List[SymbolType]] = None) -> List[Symbol]:
        return [sym for entries in self._symbols.values() for sym in entries
                if name in (sym.short_name, sym.full_name, sym.raw_name)]

    # comments, metadata, undo ----------------------------------------------
    def get_comment_at(self, addr: int) -> str:
        return self._comments.get(addr, "")

    def set_comment_at(self, addr: int, comment: str) -> None:
        if not isinstance(comment, str):
            raise TypeError("comment must be a string")
        if comment:
            self._comments[addr] = comment
        else:
            self._comments.pop(addr, None)

    @property
    def address_comments(self) -> Dict[int, str]:
        return dict(self._comments)

    def store_metadata(self, key: str, md: Any, flags: Any = None, isAuto: Optional[bool] = None) -> None:
        if not isinstance(key, str):
            raise TypeError("metadata key must be a string")
        _check_metadata(md)
        self._metadata[key] = _copy_metadata(md)

    def query_metadata(self, key: str) -> Any:
        if key not in self._metadata:
            raise KeyError(key)
        return _copy_metadata(self._metadata[key])

    def remove_metadata(self, key: str) -> None:
        self._metadata.pop(key, None)

    @property
    def metadata(self) -> Dict[str, Any]:
        return dict(self._metadata)

    @contextlib.contextmanager
    def _transaction(self) -> Iterator[None]:
        self.undo_log.append("begin")
        try:
            yield
        except BaseException:
            self.undo_log.append("revert")
            raise
        self.undo_log.append("commit")

    def undoable_transaction(self) -> Any:
        return self._transaction()

    def begin_undo_actions(self, anonymous_allowed: bool = True) -> str:
        self.undo_log.append("begin")
        return f"undo-{len(self.undo_log)}"

    def commit_undo_actions(self, id: Optional[str] = None) -> None:
        self.undo_log.append("commit")

    # tags ----------------------------------------------------------------------
    def create_tag_type(self, name: str, icon: str) -> TagType:
        tag_type = TagType(name, icon)
        self._tag_types[name] = tag_type
        return tag_type

    def get_tag_type(self, name: str) -> Optional[TagType]:
        return self._tag_types.get(name)

    @property
    def tag_types(self) -> Dict[str, TagType]:
        return dict(self._tag_types)

    def add_tag(self, addr: int, tag_type_name: str, data: str, user: bool = True) -> None:
        tag_type = self.get_tag_type(tag_type_name)
        if tag_type is None:
            return
        self._tags.setdefault(addr, []).append(Tag(tag_type, data))

    def get_tags_at(self, addr: int, auto: Optional[bool] = None) -> List[Tag]:
        return list(self._tags.get(addr, []))

    def remove_user_data_tags_of_type(self, addr: int, tag_type: str) -> None:
        kept = [tag for tag in self._tags.get(addr, []) if tag.type.name != tag_type]
        if kept:
            self._tags[addr] = kept
        else:
            self._tags.pop(addr, None)

    @property
    def tagged_addresses(self) -> List[int]:
        return sorted(self._tags)

    # types and data variables ---------------------------------------------------
    def parse_types_from_string(self, text: str, options: Optional[List[str]] = None,
                                include_dirs: Optional[List[str]] = None,
                                import_dependencies: bool = True) -> BasicTypeParserResult:
        if self.parse_failure is not None:
            raise self.parse_failure
        import re

        names = re.findall(r"^struct (\w+)\n\{", text, re.M)
        return BasicTypeParserResult({name: Type(f"struct {name}") for name in names})

    def define_user_type(self, name: Any, type_obj: Any) -> None:
        self._types[str(name)] = type_obj if isinstance(type_obj, Type) else Type(str(type_obj))

    def get_type_by_name(self, name: Any) -> Optional[Type]:
        return self._types.get(str(name))

    def undefine_user_type(self, name: Any) -> None:
        self._types.pop(str(name), None)

    def define_user_data_var(self, addr: int, var_type: Any, name: Any = None) -> Optional[DataVariable]:
        if addr in self.data_var_failures:
            raise self.data_var_failures[addr]
        var = DataVariable(addr, var_type if isinstance(var_type, Type) else Type(str(var_type)))
        self._data_vars[addr] = var
        return var

    def get_data_var_at(self, addr: int) -> Optional[DataVariable]:
        return self._data_vars.get(addr)

    def undefine_user_data_var(self, addr: int) -> None:
        self._data_vars.pop(addr, None)

    @property
    def data_vars(self) -> Dict[int, DataVariable]:
        return dict(self._data_vars)

    # reports -----------------------------------------------------------------
    def show_markdown_report(self, title: str, contents: str, plaintext: str = "") -> None:
        self.reports.append((title, contents, plaintext))

    def show_plain_text_report(self, title: str, contents: str) -> None:
        self.reports.append((title, contents, contents))

    def update_analysis(self) -> None:
        pass

    def update_analysis_and_wait(self) -> None:
        pass


FakeBinaryView = BinaryView


def _reset() -> None:
    """Forget everything recorded by previous tests."""
    LOG.clear()
    PluginCommand._reset()
    Settings._reset()
    BackgroundTaskThread.started = []
    BackgroundTaskThread.cancel_on_start = False
    RESPONSES.clear()
    PROMPTS.clear()
    REPORTS.clear()
    MESSAGES.clear()
    MESSAGE_ICONS.clear()
    MAIN_THREAD_CALLS.clear()
    MAIN_THREAD_WAIT_CALLS.clear()
    UI_STATE.update({"ui": True, "main": False})
