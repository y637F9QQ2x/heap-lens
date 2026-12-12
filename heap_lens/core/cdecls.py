"""C declarations of the glibc heap structures for the selected target.

:func:`c_declarations` renders ``struct malloc_chunk``, ``struct
malloc_state``, ``struct tcache_entry``, ``struct tcache_perthread_struct``,
``struct heap_info`` and ``struct malloc_par`` with fixed-width types and
explicit padding, so that the offsets do not depend on the C parser's
packing rules: every field sits where :func:`~.arena.layout_for`,
:func:`~.mallocpar.malloc_par_layout` and the tcache/``heap_info``
arithmetic of :class:`~.params.HeapParams` put it.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from .arena import layout_for
from .errors import ParseError
from .mallocpar import malloc_par_layout
from .memory import check_int
from .params import BINMAPSIZE, NUM_BIN_SLOTS, TCACHE_BINS_LIMIT, HeapParams

__all__ = ("STRUCT_NAMES", "c_declarations", "struct_fields")

STRUCT_NAMES = ("malloc_chunk", "malloc_state", "tcache_entry", "tcache_perthread_struct", "heap_info", "malloc_par")

Field = Tuple[int, str, str, int]  # offset, C type, name, array length (0: scalar)

# malloc_par fields declared as int (or an enum) in glibc; the others are INTERNAL_SIZE_T / size_t
# or unsigned long, so they are unsigned and pointer sized.
_INT_FIELDS = frozenset({"thp_mode", "hp_flags", "n_mmaps", "n_mmaps_max", "max_n_mmaps", "no_dyn_threshold"})


def _uint(width: int) -> str:
    return f"uint{8 * width}_t"


def _struct(name: str, fields: Sequence[Field], size: int, ptrsize: int) -> str:
    lines = [f"struct {name}", "{"]
    position = 0
    pad = 0
    for offset, ctype, field, count in sorted(fields):
        if offset < position:
            raise ParseError(f"overlapping fields in struct {name} at {offset:#x}")
        if offset > position:
            lines.append(f"    uint8_t __pad{pad}[{offset - position}];")
            pad += 1
        width = _width(ctype, ptrsize)
        lines.append(f"    {ctype} {field}[{count}];" if count else f"    {ctype} {field};")
        position = offset + width * max(count, 1)
    if size > position:
        lines.append(f"    uint8_t __pad{pad}[{size - position}];")
    lines.append("};")
    return "\n".join(lines)


def _width(ctype: str, ptrsize: int) -> int:
    if ctype.endswith("*"):
        return ptrsize
    return {"uint8_t": 1, "uint16_t": 2, "uint32_t": 4, "uint64_t": 8, "int32_t": 4}[ctype]


def struct_fields(params: HeapParams, *, tcache_bins: Optional[int] = None, counts_size: Optional[int] = None,
                  slots: Optional[bool] = None) -> Dict[str, Tuple[List[Field], int]]:
    """``{struct name: (fields, size)}`` for ``params``.

    ``slots`` says whether the tcache's first array is ``num_slots[]``
    (glibc 2.42+) or ``counts[]``; ``None`` decides from the glibc version
    unless ``tcache_bins`` overrides the bin count (a patched build).
    """
    p = params.ptrsize
    size_t = _uint(p)
    chunk = "struct malloc_chunk*"
    out: Dict[str, Tuple[List[Field], int]] = {}
    out["malloc_chunk"] = ([(0, size_t, "mchunk_prev_size", 0), (p, size_t, "mchunk_size", 0), (2 * p, chunk, "fd", 0),
                            (3 * p, chunk, "bk", 0), (4 * p, chunk, "fd_nextsize", 0),
                            (5 * p, chunk, "bk_nextsize", 0)], 6 * p)
    layout = layout_for(params)
    state: List[Field] = [(layout.mutex, "int32_t", "mutex", 0), (layout.flags, "int32_t", "flags", 0)]
    if layout.have_fastchunks is not None:
        state.append((layout.have_fastchunks, "int32_t", "have_fastchunks", 0))
    if layout.nfastbins:
        state.append((layout.fastbins, chunk, "fastbinsY", layout.nfastbins))
    state += [(layout.top, chunk, "top", 0), (layout.last_remainder, chunk, "last_remainder", 0),
              (layout.bins, chunk, "bins", NUM_BIN_SLOTS), (layout.binmap, "uint32_t", "binmap", BINMAPSIZE),
              (layout.next, "struct malloc_state*", "next", 0), (layout.next_free, "struct malloc_state*", "next_free", 0)]
    if layout.attached_threads is not None:
        state.append((layout.attached_threads, size_t, "attached_threads", 0))
    state += [(layout.system_mem, size_t, "system_mem", 0), (layout.max_system_mem, size_t, "max_system_mem", 0)]
    out["malloc_state"] = (state, layout.size)
    out["tcache_entry"] = ([(0, "struct tcache_entry*", "next", 0), (p, size_t, "key", 0)], 2 * p)
    nbins = check_int("tcache_bins", params.tcache_nbins if tcache_bins is None else tcache_bins, 1, TCACHE_BINS_LIMIT)
    width = params.tcache_counts_size if counts_size is None else check_int("counts_size", counts_size, 1, 2)
    entries = params.tcache_entries_offset(nbins, width)
    use_slots = (params.tcache_uses_slots and tcache_bins is None) if slots is None else bool(slots)
    counts_name = "num_slots" if use_slots else "counts"
    out["tcache_perthread_struct"] = ([(0, _uint(width), counts_name, nbins),
                                       (entries, "struct tcache_entry*", "entries", nbins)],
                                      params.tcache_struct_size(nbins, width))
    info: List[Field] = [(0, "struct malloc_state*", "ar_ptr", 0), (p, "struct heap_info*", "prev", 0),
                         (2 * p, size_t, "size", 0), (3 * p, size_t, "mprotect_size", 0)]
    if params.heap_info_has_pagesize:
        info.append((4 * p, size_t, "pagesize", 0))
    out["heap_info"] = (info, params.heap_info_size)
    par_fields, par_size = malloc_par_layout(params)
    par: List[Field] = []
    for name, (offset, _) in par_fields.items():
        ctype = "uint8_t*" if name == "sbrk_base" else ("int32_t" if name in _INT_FIELDS else size_t)
        par.append((offset, ctype, name, 0))
    out["malloc_par"] = (par, par_size)
    return out


def c_declarations(params: HeapParams, *, tcache_bins: Optional[int] = None, counts_size: Optional[int] = None,
                   names: Sequence[str] = STRUCT_NAMES, slots: Optional[bool] = None) -> str:
    """C source declaring the structures in ``names`` (forward declarations first).

    ``slots`` names the tcache's first array, see :func:`struct_fields`.
    """
    unknown = set(names) - set(STRUCT_NAMES)
    if unknown:
        raise ParseError(f"unknown structure name(s): {sorted(unknown)}")
    fields = struct_fields(params, tcache_bins=tcache_bins, counts_size=counts_size, slots=slots)
    parts = [f"struct {name};" for name in STRUCT_NAMES]
    for name in STRUCT_NAMES:
        if name in names:
            members, size = fields[name]
            parts.append(_struct(name, members, size, params.ptrsize))
    return "\n".join(parts) + "\n"
