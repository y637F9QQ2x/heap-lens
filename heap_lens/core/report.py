"""Rendering of analysis results: Markdown reports, metadata dictionaries and annotations.

All output is deterministic for a given input.  :func:`report_to_dict`
produces only ``str``/``int``/``bool``/``list``/``dict`` values (no ``None``,
no tuples) so the result can be stored as Binary Ninja metadata or JSON;
:func:`format_stored_report` renders such a dictionary again.  With
``links=True`` addresses become ``binaryninja://?expr=<address>`` links,
which Binary Ninja's Markdown reports navigate to.

Free-list chains always list *chunk* addresses (the chunk header, as in the
Chunks table), also for tcache bins, whose stored pointers are user pointers
``2 * SIZE_SZ`` higher.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from .analysis import ArenaSet, HeapReport
from .bins import KIND_FASTBIN, KIND_LARGEBIN, KIND_SMALLBIN, KIND_TCACHE, KIND_UNSORTED, BinWalk
from .checks import ARENA_MAIN, ARENA_THREAD, SEVERITY_ERROR
from .chunk import Chunk
from .chunkview import ChunkView
from .errors import ParseError
from .memory import check_int
from .params import HeapParams, format_glibc_version, format_size_range

__all__ = (
    "CHAIN_LEGEND",
    "DEFAULT_MAX_ISSUES",
    "HEAPS_SHOWN",
    "MAX_LINES_PER_ADDRESS",
    "REPORT_FORMAT",
    "STATUS_LEGEND",
    "annotations_for",
    "annotations_for_set",
    "arena_set_to_dict",
    "comment_text",
    "display_state",
    "format_arena_set",
    "format_chain",
    "format_chunk",
    "format_chunk_view",
    "format_report",
    "format_stored_report",
    "report_to_dict",
    "size_class",
    "summary_line",
)

REPORT_FORMAT = 2

CHAIN_LEGEND = (
    "Chains list chunk addresses (the chunk header, as in the Chunks table). tcache bins store user pointers, "
    "which are 2 * SIZE_SZ higher."
)
STATUS_LEGEND = (
    "Status: ok = the whole list was walked; cycle = the list loops back on itself; unmapped = a link points to "
    "memory that could not be read; null_link = a NULL link inside a circular bin; limit = the walk stopped when "
    "the heap_lens.maxChainLength budget (shared by all lists) was used up."
)
DEFAULT_MAX_ISSUES = 2000
"""Issue rows a Markdown report shows by default (errors first); the JSON export has them all."""
HEAPS_SHOWN = 16
"""Heap regions the Heap row of a Markdown report lists before it only says how many more there are."""
MAX_LINES_PER_ADDRESS = 16
"""Comment lines :func:`annotations_for_set` keeps at one address, before a line that counts the others."""
STORED_NOTES_SHOWN = 200
"""Notes a stored report shows (all arena sections together) before it only says how many more there are."""
STORED_LISTS_SHOWN = 2000
"""Free-list rows a stored report shows (all arena sections together) before it only says how many more there are."""
STORED_TEXT_LIMIT = 1024
"""Characters of one stored string (view metadata) that a stored report shows."""
_CAPPED_LISTS = ("heaps", "chunks", "bins", "issues")
"""Lists of :func:`report_to_dict` that hold at most ``max_items`` entries (for an arena set: all arenas together)."""


def _cell(text: object) -> str:
    """Escape a value for a Markdown table cell."""
    return str(text).replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def _md_cell(text: object) -> str:
    """:func:`_cell` that also neutralises links, inline HTML and code spans (for text read back from a view)."""
    out = _cell(text)
    for char in "[]<>`":
        out = out.replace(char, "\\" + char)
    return out


def _shown_issues(issues: Sequence[Any], max_issues: int, is_error: Callable[[Any], bool]) -> Tuple[List[Any], int]:
    """At most ``max_issues`` issues, errors before warnings, kept in their (address) order; and how many were cut."""
    if len(issues) <= max_issues:
        return list(issues), 0
    errors = [position for position, issue in enumerate(issues) if is_error(issue)]
    others = [position for position, issue in enumerate(issues) if not is_error(issue)]
    chosen = set((errors + others)[:max_issues])
    return [issue for position, issue in enumerate(issues) if position in chosen], len(issues) - len(chosen)


def _more_issues_row(hidden: int) -> str:
    return f"| ... | | | {hidden} more issue(s) not shown; export the report as JSON to see all |"


def _addr(value: int, links: bool) -> str:
    text = f"{value:#x}"
    return f"[{text}](binaryninja://?expr={text})" if links else text


def size_class(params: HeapParams, walk: BinWalk) -> str:
    """Chunk sizes a free list holds, e.g. ``"0x20"`` or ``"0x400-0x430"``."""
    index = walk.index
    if index is None:
        return ""
    if walk.kind == KIND_TCACHE:
        return format_size_range(*params.tcache_size_range(index))
    if walk.kind == KIND_FASTBIN:
        size = params.fastbin_size(index)
        return format_size_range(size, size)
    if walk.kind == KIND_UNSORTED:
        return "any"
    if walk.kind in (KIND_SMALLBIN, KIND_LARGEBIN):
        lo, hi = params.bin_size_range(index)
        return format_size_range(lo, hi)
    return ""


def format_chunk(chunk: Chunk) -> str:
    """Markdown description of one chunk header (header fields only; see :func:`format_chunk_view`)."""
    lines = [
        f"# Chunk at {chunk.addr:#x}",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| prev_size | {chunk.prev_size:#x} |",
        f"| size | {chunk.size:#x} (raw {chunk.raw_size:#x}) |",
        f"| flags | {_cell(chunk.flag_text())} |",
        f"| user pointer | {chunk.mem:#x} |",
        f"| user data | {chunk.user_data_size:#x} bytes (usable when allocated: {chunk.usable_size:#x}) |",
        f"| next chunk | {chunk.next_addr:#x} |",
    ]
    return "\n".join(lines) + "\n"


def _maybe(value: Optional[int], links: bool = False) -> str:
    return "unreadable" if value is None else _addr(value, links)


def format_chunk_view(view: ChunkView, params: HeapParams, *, links: bool = False) -> str:
    """Markdown description of :func:`~.chunkview.inspect_chunk` output."""
    chunk = view.chunk
    p = params.ptrsize
    title = f"# Chunk at {chunk.addr:#x}"
    if view.as_user_pointer:
        title += f" (for user pointer {view.requested:#x})"
    lines = [title, ""]
    if view.warnings:
        lines.append("**Warnings:** " + "; ".join(_cell(text) for text in view.warnings) + ".")
        lines.append("")
    if view.suggestion:
        lines.append(f"**Hint:** {_cell(view.suggestion)}.")
        lines.append("")
    layout = params.describe()
    if view.layout_source:
        layout += f" ({view.layout_source})"
    lines += ["| Field | Value |", "|---|---|",
              f"| layout | {_cell(layout)} |",
              f"| safe-linking | {'on' if view.safe_linking else 'off'} |",
              f"| prev_size | {chunk.prev_size:#x} |",
              f"| size | {chunk.size:#x} (raw {chunk.raw_size:#x}) |",
              f"| flags | {_cell(chunk.flag_text())} |",
              f"| user pointer | {_addr(chunk.mem, links)} |",
              f"| user data | {chunk.user_data_size:#x} bytes (usable when allocated: {view.usable_size:#x}) |"]
    if chunk.is_mmapped:
        base = view.mmap_base if view.mmap_base is not None else chunk.addr - params.mmap_base_offset(chunk.prev_size)
        length = view.mmap_size if view.mmap_size is not None else params.mmap_size(chunk.prev_size, chunk.size)
        verdict = "aligned as munmap_chunk() requires" if view.munmap_ok else "NOT aligned: free() would abort"
        if params.mmap_set_chunk:
            how = "chunk - (prev_size & ~MMAP_HP), length (prev_size & ~MMAP_HP) + size + CHUNK_HDR_SZ"
        else:
            how = "chunk - prev_size, length prev_size + size"
        huge = "; MMAP_HP: huge-page mapping" if view.mmap_huge_page else ""
        lines.append(f"| mmapped | mapping start {base:#x}, length {length:#x} ({how}){huge}; "
                     f"{verdict} (page size {view.page_size:#x}) |")
    else:
        lines.append(f"| next chunk | {_addr(chunk.next_addr, links)} |")
        if view.next_chunk is None:
            lines.append("| state | unknown: the next chunk header is not readable |")
        else:
            if view.free:
                meaning = "clear: this chunk is free in the unsorted, a small or a large bin"
            else:
                meaning = "set: this chunk is in use, or cached in a tcache bin or fastbin (those keep it set)"
            lines.append(f"| state | the next chunk's PREV_INUSE is {meaning} |")
    lines.append(f"| fd (offset {2 * p:#x}) | {_maybe(view.fd)} |")
    if view.fd_revealed is not None:
        what = "tcache next / fastbin fd" if params.has_fastbins else "tcache next"
        lines.append(f"| {what}, safe-linking revealed | {view.fd_revealed:#x} |")
    lines.append(f"| bk (offset {3 * p:#x}) | {_maybe(view.bk)} |")
    if view.key_matches is not None:
        verdict = "matches the tcache key seen in the last analysis" if view.key_matches else "differs from the tcache key"
        lines.append(f"| tcache key (same slot as bk) | {_maybe(view.bk)}; {verdict} {view.tcache_key:#x} |")
    if view.fd_nextsize is not None or view.bk_nextsize is not None:
        lines.append(f"| fd_nextsize (large chunks) | {_maybe(view.fd_nextsize)} |")
        lines.append(f"| bk_nextsize (large chunks) | {_maybe(view.bk_nextsize)} |")
    if view.bins:
        lines.append("| bins for this size | " + ", ".join(f"{label} ({sizes})" for label, sizes in view.bins) + " |")
    elif chunk.is_mmapped:
        lines.append("| bins for this size | none: free() returns an mmapped chunk to the system with munmap() |")
    lines += ["", "The link fields are only meaningful while the chunk is free; in an allocated chunk they hold "
              "user data."]
    return "\n".join(lines) + "\n"


def format_chain(walk: BinWalk, *, limit: int = 16, links: bool = False) -> str:
    """``a -> b -> c`` rendering of a free list (chunk addresses), shortened after ``limit`` entries."""
    limit = check_int("limit", limit, 1, 1 << 20)
    addrs = walk.chunk_addrs
    shown = [_addr(entry, links) for entry in addrs[:limit]]
    if len(addrs) > limit:
        shown.append(f"... (+{len(addrs) - limit})")
    if walk.status != "ok" and walk.bad_value is not None:
        bad = walk.chunk_of(walk.bad_value) if walk.status == "cycle" else walk.bad_value
        what = "chunk " if walk.status == "cycle" else ""
        shown.append(f"[{walk.status}: {what}{bad:#x}]")
    return " -> ".join(shown) if shown else "(empty)"


def _count_text(walk: BinWalk) -> str:
    count = str(len(walk.entries))
    if walk.count_field is None:
        return count
    if walk.count_kind == "num_slots":
        expected = "?" if walk.expected_count is None else str(walk.expected_count)
        return f"{count} (num_slots[{walk.index}] = {walk.count_field}, so {expected} expected)"
    return f"{count} (counts[{walk.index}] = {walk.count_field})"


def summary_line(report: HeapReport) -> str:
    """One-line summary used for logs."""
    parts = []
    if report.heap_start is not None:
        parts.append(f"{len(report.chunks)} chunk(s) from {report.heap_start:#x}")
    parts.append(f"{len(report.bins)} non-empty free list(s)")
    parts.append(f"{report.error_count} error(s), {report.warning_count} warning(s)")
    return ", ".join(parts)


def _arena_text(report: HeapReport, links: bool) -> str:
    if report.arena_addr is None:
        return ""
    kind = {ARENA_MAIN: "main arena", ARENA_THREAD: "thread arena"}.get(report.arena_kind or "", "arena")
    source = {"given": "given", "main_arena": "main_arena symbol"}.get(report.arena_source, report.arena_source)
    return f"{_addr(report.arena_addr, links)} ({kind}{'; ' + _cell(source) if source else ''})"


def _target_text(report: HeapReport) -> str:
    params = report.params
    version = f"glibc {format_glibc_version(params.glibc_version)}"
    source = report.version_source or report.options.version_source
    if source:
        version += f" ({_cell(source)})"
    alignment = f"MALLOC_ALIGNMENT {params.malloc_alignment:#x}"
    if report.options.alignment_source and params.malloc_alignment == report.options.malloc_alignment:
        alignment += f" ({_cell(report.options.alignment_source)})"
    return f"{8 * params.ptrsize}-bit {params.endian}-endian, {version}, {alignment}, MINSIZE {params.minsize:#x}"


def _report_body(report: HeapReport, *, max_chunks: int, max_chain: int, links: bool, level: int,
                 max_issues: int) -> List[str]:
    h2 = "#" * (level + 1)
    params = report.params
    out: List[str] = ["| Property | Value |", "|---|---|", f"| Target | {_target_text(report)} |"]
    linking = "on" if report.safe_linking else "off"
    out.append(f"| Safe-linking | {linking} ({_cell(report.safe_linking_source)}) |")
    if report.arena_addr is not None:
        out.append(f"| Arena | {_arena_text(report, links)} |")
    if report.heaps:
        regions = "; ".join(
            f"{_addr(region.start, links)}" + (f"-{region.end:#x}" if region.end is not None else "")
            + (f" ({_cell(region.source)})" if region.source else "") for region in report.heaps[:HEAPS_SHOWN])
        if len(report.heaps) > HEAPS_SHOWN:
            regions += f"; and {len(report.heaps) - HEAPS_SHOWN} more heap region(s)"
        out.append(f"| Heap | {regions} |")
    if report.walk is not None:
        out.append(f"| Chunks walked | {len(report.chunks)} ({_cell(report.walk.detail)}) |")
    if report.tcache_addr is not None:
        text = _addr(report.tcache_addr, links)
        if report.tcache is not None:
            state = report.tcache
            kind = "uint16_t num_slots" if state.slots else ("uint8_t counts" if state.counts_size == 1
                                                              else "uint16_t counts")
            text += f" ({state.nbins} bins, {kind}"
            if report.tcache_count is not None:
                text += f"; tcache_count {report.tcache_count} from {_cell(report.tcache_count_source)}"
            text += ")"
        out.append(f"| tcache | {text} |")
    if report.global_max_fast is not None:
        out.append(f"| global_max_fast | {report.global_max_fast:#x} |")
    out.append(f"| Issues | {report.error_count} error(s), {report.warning_count} warning(s) |")

    if report.notes:
        out += ["", f"{h2} Notes", ""]
        out += [f"- {_cell(note)}" for note in report.notes]

    out += ["", f"{h2} Issues ({len(report.issues)})", ""]
    if report.issues:
        out += ["| Severity | Kind | Address | Detail |", "|---|---|---|---|"]
        shown, hidden = _shown_issues(report.issues, max_issues, lambda issue: issue.severity == SEVERITY_ERROR)
        for issue in shown:
            out.append(f"| {issue.severity} | {_cell(issue.kind)} | {_addr(issue.addr, links)} | {_cell(issue.detail)} |")
        if hidden:
            out.append(_more_issues_row(hidden))
    else:
        out.append("No inconsistencies found.")

    arena = report.arena
    if arena is not None:
        out += ["", f"{h2} Arena at {arena.addr:#x}", "", "| Field | Value |", "|---|---|"]
        out.append(f"| top | {_addr(arena.top, links)} |")
        out.append(f"| last_remainder | {arena.last_remainder:#x} |")
        out.append(f"| flags | {arena.flags:#x} ({'contiguous' if arena.contiguous else 'non-contiguous'}) |")
        if arena.have_fastchunks is not None:
            out.append(f"| have_fastchunks | {arena.have_fastchunks} |")
        out.append(f"| binmap | {' '.join(f'{word:08x}' for word in arena.binmap)} |")
        ring = f" (ring of {len(report.ring)} arena(s): {report.ring_status})" if report.ring_status else ""
        out.append(f"| next | {_addr(arena.next, links)}{ring} |")
        if arena.attached_threads is not None:
            out.append(f"| attached_threads | {arena.attached_threads} |")
        out.append(f"| system_mem | {arena.system_mem:#x} |")
        out.append(f"| max_system_mem | {arena.max_system_mem:#x} |")
    if report.mp is not None:
        out += ["", f"{h2} mp_ at {report.mp.addr:#x}", "", "| Field | Value |", "|---|---|"]
        for name, value in report.mp.values.items():
            out.append(f"| {name} | {value:#x} |")

    out += ["", f"{h2} Free lists ({len(report.bins)})", ""]
    if report.bins:
        out += ["| List | Size class | Entries | Status | Chain (chunk addresses) |", "|---|---|---|---|---|"]
        for walk in report.bins:
            status = walk.status
            if walk.bk_errors:
                status += f", {len(walk.bk_errors)} bad bk"
            if walk.nextsize_errors:
                status += f", {len(walk.nextsize_errors)} bad nextsize link(s)"
            elif walk.kind == KIND_LARGEBIN and walk.nextsize_ring:
                status += f", {len(walk.nextsize_ring)} size group(s)"
            out.append(f"| {_cell(walk.label)} | {_cell(size_class(params, walk))} | {_cell(_count_text(walk))} | "
                       f"{_cell(status)} | {_cell(format_chain(walk, limit=max_chain, links=links))} |")
        out += ["", CHAIN_LEGEND, "", STATUS_LEGEND]
    else:
        out.append("All walked free lists are empty.")

    chunks = report.chunks
    if report.walk is not None:
        out += ["", f"{h2} Chunks ({len(chunks)})", ""]
        if chunks:
            flagged = report.issues_at()
            out += ["| Address | Size | Flags | State | Issues |", "|---|---|---|---|---|"]
            states = report.chunk_states
            for position, chunk in enumerate(chunks[:max_chunks]):
                state = states[position] if position < len(states) else ""
                kinds = ", ".join(flagged.get(chunk.addr, ()))
                out.append(f"| {_addr(chunk.addr, links)} | {chunk.size:#x} | {_cell(chunk.flag_text())} | "
                           f"{_cell(display_state(state))} | {_cell(kinds)} |")
            if len(chunks) > max_chunks:
                out.append(f"| ... | | | {len(chunks) - max_chunks} more chunk(s) not shown; export the report as "
                           f"JSON to see all | |")
    return out


def format_report(report: HeapReport, *, max_chunks: int = 2000, max_chain: int = 16, links: bool = False,
                  max_issues: int = DEFAULT_MAX_ISSUES) -> str:
    """Markdown report of a :class:`~.analysis.HeapReport`.

    At most ``max_issues`` issue rows are shown, errors first (the heading
    keeps the total); ``max_chunks`` caps the chunk rows the same way.
    """
    max_chunks = check_int("max_chunks", max_chunks, 0, 10_000_000)
    max_chain = check_int("max_chain", max_chain, 1, 1 << 20)
    max_issues = check_int("max_issues", max_issues, 0, 10_000_000)
    out = ["# Heap Lens report", ""]
    out += _report_body(report, max_chunks=max_chunks, max_chain=max_chain, links=links, level=1,
                        max_issues=max_issues)
    return "\n".join(out) + "\n"


def format_arena_set(arenas: ArenaSet, *, max_chunks: int = 500, max_chain: int = 16, links: bool = False,
                     max_issues: int = DEFAULT_MAX_ISSUES) -> str:
    """Markdown report of :func:`~.analysis.analyze_arenas`: a summary table, then one section per arena.

    ``max_chunks`` and ``max_issues`` are shared by all arena sections: each
    section shows at most what the sections before it left.
    """
    max_chunks = check_int("max_chunks", max_chunks, 0, 10_000_000)
    max_issues = check_int("max_issues", max_issues, 0, 10_000_000)
    ring = ("the next ring closes at main_arena" if arenas.ring_status == "ok"
            else f"the next ring is broken: {arenas.ring_detail}")
    out = ["# Heap Lens report: all arenas", "",
           f"Arena ring from main_arena {_addr(arenas.main_arena, links)}: {len(arenas.ring)} arena(s); "
           f"{_cell(ring)}.", "",
           "| Arena | Kind | Heaps | Chunks | Free lists | Errors | Warnings |", "|---|---|---|---|---|---|---|"]
    for report in arenas.reports:
        kind = report.arena_kind or "?"
        addr = report.arena_addr if report.arena_addr is not None else 0
        out.append(f"| {_addr(addr, links)} | {kind} | {len(report.heaps)} | {len(report.chunks)} | "
                   f"{len(report.bins)} | {report.error_count} | {report.warning_count} |")
    for report in arenas.reports:
        addr = report.arena_addr if report.arena_addr is not None else 0
        out += ["", f"## Arena {addr:#x} ({report.arena_kind or 'unknown kind'})", ""]
        out += _report_body(report, max_chunks=max_chunks, max_chain=max_chain, links=links, level=2,
                            max_issues=max_issues)
        max_chunks -= min(len(report.chunks), max_chunks)
        max_issues -= min(len(report.issues), max_issues)
    return "\n".join(out) + "\n"


def report_to_dict(report: HeapReport, *, max_items: int = 20_000) -> Dict[str, object]:
    """Metadata-friendly summary (lists capped at ``max_items`` entries each)."""
    max_items = check_int("max_items", max_items, 0, 10_000_000)
    return _report_dict(report, max_items, dict.fromkeys(_CAPPED_LISTS, max_items))


def _report_dict(report: HeapReport, max_items: int, left: Dict[str, int]) -> Dict[str, object]:
    """:func:`report_to_dict` whose :data:`_CAPPED_LISTS` take their entries from the budgets in ``left``."""
    params = report.params
    result: Dict[str, object] = {
        "format": REPORT_FORMAT,
        "ptrsize": params.ptrsize,
        "endian": params.endian,
        "glibc": format_glibc_version(params.glibc_version),
        "glibc_source": report.version_source or report.options.version_source,
        "requested_glibc": format_glibc_version(report.options.glibc_version),
        "requested_glibc_source": report.options.version_source,
        "malloc_alignment": params.malloc_alignment,
        "safe_linking": bool(report.safe_linking),
        "safe_linking_source": report.safe_linking_source,
        "error_count": report.error_count,
        "warning_count": report.warning_count,
        "notes": list(report.notes),
    }
    if report.heap_start is not None:
        result["heap_start"] = report.heap_start
    if report.walk is not None:
        result["walk_status"] = report.walk.status
        result["walk_detail"] = report.walk.detail
    if report.arena_addr is not None:
        result["arena"] = report.arena_addr
        result["arena_kind"] = report.arena_kind or ""
        result["arena_source"] = report.arena_source
    if report.heaps:
        heaps = report.heaps[:left["heaps"]]
        left["heaps"] -= len(heaps)
        result["heaps"] = [[region.start, region.end or 0, region.source] for region in heaps]
        result["heap_count"] = len(report.heaps)
        result["heaps_truncated"] = len(report.heaps) > len(heaps)
    if report.tcache_addr is not None:
        result["tcache"] = report.tcache_addr
    if report.tcache is not None:
        result["tcache_bins"] = report.tcache.nbins
    if report.tcache_count is not None:
        result["tcache_count"] = report.tcache_count
    if report.global_max_fast is not None:
        result["global_max_fast"] = report.global_max_fast
    if report.mp is not None:
        result["mp"] = dict(report.mp.values)
    chunks = report.chunks
    states = report.chunk_states
    shown = chunks[:left["chunks"]]
    left["chunks"] -= len(shown)
    result["chunk_count"] = len(chunks)
    result["chunks"] = [
        [chunk.addr, chunk.size, chunk.flag_bits, states[i] if i < len(states) else ""]
        for i, chunk in enumerate(shown)
    ]
    result["chunks_truncated"] = len(chunks) > len(shown)
    walks = report.bins[:left["bins"]]
    left["bins"] -= len(walks)
    bins: List[Dict[str, object]] = []
    for walk in walks:
        entry: Dict[str, object] = {
            "label": walk.label,
            "size_class": size_class(params, walk),
            "status": walk.status,
            "count": len(walk.entries),
            "entries": list(walk.chunk_addrs[:max_items]),
            "entries_truncated": len(walk.chunk_addrs) > max_items,
        }
        if walk.count_field is not None:
            entry["count_field"] = walk.count_field
            entry["count_kind"] = walk.count_kind
        if walk.expected_count is not None:
            entry["expected_count"] = walk.expected_count
        bins.append(entry)
    result["bins"] = bins
    result["bins_count"] = len(report.bins)
    result["bins_truncated"] = len(report.bins) > len(walks)
    issues = report.issues[:left["issues"]]
    left["issues"] -= len(issues)
    result["issues"] = [issue.to_dict() for issue in issues]
    result["issues_truncated"] = len(report.issues) > len(issues)
    return result


def arena_set_to_dict(arenas: ArenaSet, *, max_items: int = 20_000) -> Dict[str, object]:
    """Metadata-friendly summary of :func:`~.analysis.analyze_arenas`.

    The heap, chunk, free-list and issue lists of all arenas together hold
    at most ``max_items`` entries each, taken in arena order.
    """
    max_items = check_int("max_items", max_items, 0, 10_000_000)
    left = dict.fromkeys(_CAPPED_LISTS, max_items)
    return {
        "format": REPORT_FORMAT,
        "kind": "arenas",
        "main_arena": arenas.main_arena,
        "ring": list(arenas.ring),
        "ring_status": arenas.ring_status,
        "ring_detail": arenas.ring_detail,
        "error_count": arenas.error_count,
        "warning_count": arenas.warning_count,
        "arenas": [_report_dict(report, max_items, left) for report in arenas.reports],
    }


# --- stored reports ----------------------------------------------------------------


def _int(value: Any) -> Optional[int]:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _text(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return value if len(value) <= STORED_TEXT_LIMIT else value[:STORED_TEXT_LIMIT] + "..."


def _stored_notes(data: Mapping[str, Any]) -> List[str]:
    value = data.get("notes")
    return [note for note in value if isinstance(note, str)] if isinstance(value, list) else []


def _stored_list(data: Mapping[str, Any], key: str) -> List[Any]:
    """The well-formed entries of a stored list: 4-item rows for ``chunks``, dictionaries otherwise."""
    value = data.get(key)
    if not isinstance(value, list):
        return []
    if key == "chunks":
        return [row for row in value if isinstance(row, list) and len(row) == 4]
    return [item for item in value if isinstance(item, Mapping)]


def _stored_body(data: Mapping[str, Any], *, max_chunks: int, links: bool, level: int, max_issues: int,
                 max_notes: int = STORED_NOTES_SHOWN, max_lists: int = STORED_LISTS_SHOWN) -> List[str]:
    # Every string here comes from view metadata, which a crafted database can fill with anything: in
    # the Markdown variant it is escaped so that it can add no links or HTML; links come only from
    # _addr() over validated integers.
    cell = _md_cell if links else _cell
    h2 = "#" * (level + 1)
    out = ["| Property | Value |", "|---|---|"]
    glibc = _text(data.get("glibc"))
    if glibc:
        source = _text(data.get("glibc_source"))
        out.append(f"| glibc | {cell(glibc)}{f' ({cell(source)})' if source else ''} |")
    ptrsize = _int(data.get("ptrsize"))
    if ptrsize:
        out.append(f"| Pointer size | {ptrsize} |")
    for key, label in (("heap_start", "Heap start"), ("arena", "Arena"), ("tcache", "tcache")):
        value = _int(data.get(key))
        if value is not None:
            out.append(f"| {label} | {_addr(value, links)} |")
    detail = _text(data.get("walk_detail"))
    count = _int(data.get("chunk_count"))
    if count is not None:
        out.append(f"| Chunks walked | {count}{f' ({cell(detail)})' if detail else ''} |")
    heap_count = _int(data.get("heap_count"))
    if data.get("heaps_truncated") is True and heap_count is not None:
        stored_heaps = data.get("heaps")
        hidden_heaps = max(0, heap_count - (len(stored_heaps) if isinstance(stored_heaps, list) else 0))
        out.append(f"| Heap regions | {heap_count} (at least {hidden_heaps} not stored in this report) |")
    errors, warnings = _int(data.get("error_count")) or 0, _int(data.get("warning_count")) or 0
    out.append(f"| Issues | {errors} error(s), {warnings} warning(s) |")
    notes = _stored_notes(data)
    if notes:
        out += ["", f"{h2} Notes", ""] + [f"- {cell(_text(note))}" for note in notes[:max_notes]]
        if len(notes) > max_notes:
            out.append(f"- ... {len(notes) - max_notes} more note(s) not shown")
    issues = _stored_list(data, "issues")
    out += ["", f"{h2} Issues ({len(issues)})", ""]
    if issues:
        out += ["| Severity | Kind | Address | Detail |", "|---|---|---|---|"]
        shown, hidden = _shown_issues(issues, max_issues, lambda item: _text(item.get("severity")) == SEVERITY_ERROR)
        for item in shown:
            addr = _int(item.get("addr"))
            out.append(f"| {cell(_text(item.get('severity')))} | {cell(_text(item.get('kind')))} | "
                       f"{_addr(addr, links) if addr is not None else '?'} | {cell(_text(item.get('detail')))} |")
        if hidden:
            out.append(_more_issues_row(hidden))
    else:
        out.append("No inconsistencies found.")
    bins = _stored_list(data, "bins")
    bins_count = _int(data.get("bins_count"))
    hidden_bins = max(0, bins_count - len(bins)) if data.get("bins_truncated") is True and bins_count is not None else 0
    out += ["", f"{h2} Free lists ({len(bins) + hidden_bins})", ""]
    if bins or hidden_bins:
        out += ["| List | Size class | Entries | Status | Chain (chunk addresses) |", "|---|---|---|---|---|"]
        for item in bins[:max_lists]:
            entries = [value for value in item.get("entries", []) if _int(value) is not None] if isinstance(
                item.get("entries"), list) else []
            chain = " -> ".join(_addr(value, links) for value in entries[:16])
            more = len(entries) - 16 if len(entries) > 16 else 0
            if item.get("entries_truncated") is True:
                more = max(more, (_int(item.get("count")) or 0) - min(len(entries), 16))
            if more:
                chain += f" -> ... (+{more})"
            out.append(f"| {cell(_text(item.get('label')))} | {cell(_text(item.get('size_class')))} | "
                       f"{_int(item.get('count')) or 0} | {cell(_text(item.get('status')))} | {_cell(chain or '(empty)')} |")
        if len(bins) > max_lists:
            out.append(f"| ... | | | | {len(bins) - max_lists} more free list(s) not shown |")
        if hidden_bins:
            out.append(f"| ... | | | | at least {hidden_bins} more free list(s) not stored in this report |")
        out += ["", CHAIN_LEGEND, "", STATUS_LEGEND]
    else:
        out.append("All walked free lists are empty.")
    chunks = _stored_list(data, "chunks")
    if chunks:
        out += ["", f"{h2} Chunks ({count if count is not None else len(chunks)})", "",
                "| Address | Size | Flags | State |", "|---|---|---|---|"]
        for addr, size, flags, state in chunks[:max_chunks]:
            if _int(addr) is None or _int(size) is None or _int(flags) is None:
                continue
            names = [name for name, bit in (("PREV_INUSE", 1), ("IS_MMAPPED", 2), ("NON_MAIN_ARENA", 4)) if flags & bit]
            out.append(f"| {_addr(addr, links)} | {size:#x} | {_cell('|'.join(names) or 'none')} | "
                       f"{cell(display_state(_text(state)))} |")
        shown = min(len(chunks), max_chunks)
        total = count if count is not None else len(chunks)
        if total > shown:
            out.append(f"| ... | | | {total - shown} more chunk(s) not shown |")
    return out


def format_stored_report(data: object, *, max_chunks: int = 2000, links: bool = False,
                         max_issues: int = DEFAULT_MAX_ISSUES) -> str:
    """Render a dictionary made by :func:`report_to_dict` or :func:`arena_set_to_dict` (e.g. view metadata).

    Unknown or malformed entries are skipped; a value that is not a
    dictionary raises :class:`~.errors.ParseError`.  With ``links`` the
    stored text is escaped so that it renders as plain text.  At most
    ``max_issues`` issue rows are shown per report, errors first.
    """
    if not isinstance(data, Mapping):
        raise ParseError("the stored report is not a dictionary")
    max_chunks = check_int("max_chunks", max_chunks, 0, 10_000_000)
    max_issues = check_int("max_issues", max_issues, 0, 10_000_000)
    if data.get("kind") == "arenas":
        arenas = [item for item in data.get("arenas", []) if isinstance(item, Mapping)] if isinstance(
            data.get("arenas"), list) else []
        out = ["# Heap Lens report: all arenas (stored)", "",
               f"{len(arenas)} arena(s); {_int(data.get('error_count')) or 0} error(s), "
               f"{_int(data.get('warning_count')) or 0} warning(s)."]
        max_notes, max_lists = STORED_NOTES_SHOWN, STORED_LISTS_SHOWN
        for item in arenas:  # like format_arena_set, the arena sections share the row budgets
            addr = _int(item.get("arena"))
            out += ["", f"## Arena {addr:#x}" if addr is not None else "## Arena", ""]
            out += _stored_body(item, max_chunks=max_chunks, links=links, level=2, max_issues=max_issues,
                                max_notes=max_notes, max_lists=max_lists)
            max_chunks -= min(len(_stored_list(item, "chunks")), max_chunks)
            max_issues -= min(len(_stored_list(item, "issues")), max_issues)
            max_notes -= min(len(_stored_notes(item)), max_notes)
            max_lists -= min(len(_stored_list(item, "bins")), max_lists)
        return "\n".join(out) + "\n"
    out = ["# Heap Lens report (stored)", ""]
    out += _stored_body(data, max_chunks=max_chunks, links=links, level=1, max_issues=max_issues)
    return "\n".join(out) + "\n"


# --- annotations ---------------------------------------------------------------------


def display_state(state: str) -> str:
    """How a chunk state is shown: ``"free: tcache[0]"`` becomes ``"free (tcache[0])"``."""
    if state.startswith("free: "):
        return f"free ({state[len('free: '):]})"
    return state


def comment_text(chunk: Chunk, state: str) -> str:
    """``chunk size=0x20 flags=PREV_INUSE state=free (tcache[0])``."""
    text = f"chunk size={chunk.size:#x} flags={chunk.flag_text()}"
    if state:
        text += f" state={display_state(state)}"
    return text


def annotations_for(report: HeapReport, *, max_items: int = 10_000) -> List[Tuple[int, List[str]]]:
    """``(address, lines)`` pairs to attach as comments, sorted by address.

    Issue addresses always come first in priority; chunk descriptions fill
    the remaining budget of ``max_items`` addresses in address order.
    """
    max_items = check_int("max_items", max_items, 0, 10_000_000)
    lines: Dict[int, List[str]] = {}
    for issue in report.issues:
        lines.setdefault(issue.addr, []).append(f"{issue.severity.upper()} {issue.kind}: {issue.detail}")
    chosen = list(lines)[:max_items]
    selected = {addr: lines[addr] for addr in chosen}
    budget = max_items - len(selected)
    states: Sequence[str] = report.chunk_states
    for position, chunk in enumerate(report.chunks):
        text = comment_text(chunk, states[position] if position < len(states) else "")
        if chunk.addr in selected:
            selected[chunk.addr].insert(0, text)
        elif budget > 0:
            selected[chunk.addr] = [text]
            budget -= 1
    if report.tcache is not None and report.tcache.addr not in selected and budget > 0:
        selected[report.tcache.addr] = [f"tcache_perthread_struct ({report.tcache.nbins} bins)"]
        budget -= 1
    if report.arena is not None and report.arena.addr not in selected and budget > 0:
        kind = f"{report.arena_kind} arena" if report.arena_kind else "arena"
        selected[report.arena.addr] = [f"malloc_state ({kind})"]
        budget -= 1
    for region in report.heaps:
        if region.heap_info is not None and region.heap_info.addr not in selected and budget > 0:
            selected[region.heap_info.addr] = [f"heap_info (arena {region.heap_info.ar_ptr:#x}, size "
                                               f"{region.heap_info.size:#x})"]
            budget -= 1
    return [(addr, selected[addr]) for addr in sorted(selected)]


def _capped_lines(lines: List[str]) -> List[str]:
    if len(lines) <= MAX_LINES_PER_ADDRESS:
        return lines
    return lines[:MAX_LINES_PER_ADDRESS] + [f"... {len(lines) - MAX_LINES_PER_ADDRESS} more line(s) not shown here; "
                                            f"see the report"]


def annotations_for_set(arenas: ArenaSet, *, max_items: int = 10_000) -> List[Tuple[int, List[str]]]:
    """Annotations of every arena of an :class:`~.analysis.ArenaSet`, issues first, within one budget.

    The lines several arenas give for one address are merged without
    repeats; at most :data:`MAX_LINES_PER_ADDRESS` of them are kept, then one
    line that says how many more there were.
    """
    max_items = check_int("max_items", max_items, 0, 10_000_000)
    issue_first: Dict[int, List[str]] = {}
    rest: Dict[int, List[str]] = {}
    seen: Dict[Tuple[bool, int], Set[str]] = {}
    for report in arenas.reports:
        issue_addrs = {issue.addr for issue in report.issues}
        for addr, lines in annotations_for(report, max_items=max_items):
            first = addr in issue_addrs
            target = (issue_first if first else rest).setdefault(addr, [])
            known = seen.setdefault((first, addr), set())
            for line in lines:
                if line not in known:  # a set keeps this linear in the lines that arrive at one address
                    known.add(line)
                    target.append(line)
    selected = dict(list(issue_first.items())[:max_items])
    for addr, lines in rest.items():
        if len(selected) >= max_items:
            break
        if addr not in selected:
            selected[addr] = lines
    return [(addr, _capped_lines(selected[addr])) for addr in sorted(selected)]
