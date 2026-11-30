"""Binary Ninja independent core of Heap Lens (Python standard library only).

The most common entry points are re-exported here; every module can also be
imported on its own.
"""

from .analysis import AnalysisOptions, ArenaSet, HeapReport, analyze_arenas, analyze_heap, main_heap_start
from .arena import (
    Arena,
    ArenaLayout,
    LayoutCheck,
    arena_layout,
    arena_ring,
    check_layout,
    encode_malloc_state,
    initial_arena,
    parse_malloc_state,
)
from .bins import (
    BinWalk,
    TcacheState,
    TcacheWalk,
    encode_tcache,
    parse_tcache,
    trace_bin,
    trace_fastbin,
    trace_tcache,
    walk_bin,
    walk_fastbin,
    walk_tcache,
)
from .cdecls import c_declarations
from .checks import Issue, check_consistency
from .chunk import Chunk, HeapWalk, encode_chunk_header, parse_chunk, walk_chunks
from .chunkview import ChunkView, inspect_chunk
from .errors import AnalysisCancelled, HeapLensError, ParseError
from .heaps import HeapInfo, HeapRegion, heap_for_ptr, read_heap_info
from .mallocpar import MallocPar, read_malloc_par
from .memory import ByteReader, Memory, PagedMemory
from .params import HeapParams
from .safe_linking import deobfuscate_ptr, demangle_ptr, detect_safe_linking, protect_ptr, reveal_ptr

__all__ = (
    "AnalysisCancelled",
    "AnalysisOptions",
    "Arena",
    "ArenaLayout",
    "ArenaSet",
    "BinWalk",
    "ByteReader",
    "Chunk",
    "ChunkView",
    "HeapInfo",
    "HeapLensError",
    "HeapParams",
    "HeapRegion",
    "HeapReport",
    "HeapWalk",
    "Issue",
    "LayoutCheck",
    "MallocPar",
    "Memory",
    "PagedMemory",
    "ParseError",
    "TcacheState",
    "TcacheWalk",
    "analyze_arenas",
    "analyze_heap",
    "arena_layout",
    "arena_ring",
    "c_declarations",
    "check_consistency",
    "check_layout",
    "deobfuscate_ptr",
    "demangle_ptr",
    "detect_safe_linking",
    "encode_chunk_header",
    "encode_malloc_state",
    "encode_tcache",
    "heap_for_ptr",
    "initial_arena",
    "inspect_chunk",
    "main_heap_start",
    "parse_chunk",
    "parse_malloc_state",
    "parse_tcache",
    "protect_ptr",
    "read_heap_info",
    "read_malloc_par",
    "reveal_ptr",
    "trace_bin",
    "trace_fastbin",
    "trace_tcache",
    "walk_bin",
    "walk_chunks",
    "walk_fastbin",
    "walk_tcache",
)
