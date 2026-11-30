# Heap Lens

Heap Lens is a glibc ptmalloc heap analyzer for Binary Ninja. It decodes the
heap from memory a view can read (a core dump, a debugger view or a raw memory
dump): chunk headers, arenas (`struct malloc_state`), thread heaps
(`heap_info`), `mp_` (`struct malloc_par`), the fastbins, the unsorted, small
and large bins and the per-thread cache. It reports where these structures
disagree with each other, in the spirit of glibc's own integrity checks.

A static executable or library on disk has no heap: the commands need a view
of a running or dumped process.

## Which address do I select?

Each command that works on an address expects a particular one:

| Command | Select | Example (x86-64, glibc 2.35) |
|---|---|---|
| Analyze Heap Starting Here | The first chunk of a heap: the start of the `[heap]` mapping, or the start of a thread heap (its `heap_info`, a mapping aligned to 64 MiB). | `0x555555559000`, `0x7ffff0000000` |
| Inspect Arena (malloc_state) Here | A `struct malloc_state`, such as `main_arena`. | `0x7ffff7e19c80` |
| Inspect tcache_perthread_struct Here | The tcache struct: the user data of its chunk, 2 * pointer size after the chunk header. Selecting the chunk header works too. | `0x555555559010` |
| Show Chunk Header Here | A chunk header (`prev_size`, then `size`). | `0x5555555592a0` |
| Show Chunk for User Pointer Here | A pointer `malloc()` returned (header + 2 * pointer size). | `0x5555555592b0` |

Worked example with a core dump: open the core in Binary Ninja, find the
`[heap]` segment in the segment list (its start is the first chunk), select
that address and run **Analyze Heap Starting Here**. If the view has a
`main_arena` symbol (debug symbols for libc), it is used. Without one, Heap
Lens walks the heap to its top chunk, searches the view for the pointer to it
and checks whether the place it is stored is the `top` field of a
`malloc_state` (core dumps contain libc's writable data, which holds
`main_arena`; this search walks at most 50 000 chunks and runs in the
background task, so it shows its progress and can be cancelled); only when
that fails are you asked for the arena address.
Thread heaps need no arena at all: their `heap_info` names it.

## Commands

All commands are under **Plugins > Heap Lens**:

| Command | What it does |
|---|---|
| Analyze Heap Starting Here | Walks the heap whose first chunk (or thread-heap `heap_info`) is selected, with its arena, tcache and every free list, and reports every issue. The arena is the `heaplens.arenaAddress` setting, else the `heap_info.ar_ptr` of a thread heap, else the `main_arena` symbol, else the `malloc_state` whose `top` points at this heap's top chunk, else you are asked (cancel to analyse without an arena; the report then says which lists were not walked). For a thread arena every heap of the arena is walked, following `heap_info.prev`. |
| Analyze Main Heap | Finds `main_arena` (setting, symbol or prompt), locates its heap from `mp_.sbrk_base`, from the top chunk end minus `system_mem`, or from the segment that holds the top chunk, and analyses it. The report says which method found the start. |
| Analyze All Arenas | Follows `main_arena.next` through every arena (with a cycle guard) and analyses each one with all of its heaps, in one report with a summary table. |
| Inspect Arena (malloc_state) Here | Decodes the selected `malloc_state`, walks its fastbins and bins and the heap(s) it owns. |
| Inspect tcache_perthread_struct Here | Decodes the selected tcache struct and walks its bins. |
| Show Chunk Header Here | Shows one chunk: header and flags, `fd`/`bk` (and the safe-linking revealed `next`), `fd_nextsize`/`bk_nextsize` for large sizes, the tcache `key`, the next chunk's `PREV_INUSE` (free or in use), the tcache, fastbin and bin the size maps to, and warnings for implausible headers. If the address looks like a user pointer, it says so. For an `IS_MMAPPED` chunk it shows the mapping `munmap_chunk()` would release and checks that it is page aligned (from glibc 2.43 the chunk size leaves out a trailing header and bit 0 of `prev_size` marks a huge-page mapping). The glibc version, `MALLOC_ALIGNMENT` and safe-linking mode are those of the last analysis of the view (including its corrections), unless `heaplens.glibcVersion` was set to another version after it; without one, the `heaplens.glibcVersion` setting or the libc banner in the view decides (searched once per session, again when the view's segments change). The view names the layout it used. |
| Show Chunk for User Pointer Here | The same for the chunk whose user pointer is selected. |
| Show Last Report | Shows the last report of this view again (the full report from this session, else the summary stored in the view's metadata). After an inspection that walked no heap, the heap-wide report before it is shown first, then the inspection. |
| Export Last Report as JSON... | Saves the last report as JSON, without the item limits of the stored metadata when the analysis ran in this session. After an inspection that walked no heap, the heap-wide report is saved with the inspection under `last_inspection`. |
| Clear Annotations | Removes every comment line, issue tag and applied structure Heap Lens added, in one undo action, and says how many it removed. |

Analyses run as background tasks. The task shows the current stage and can be
cancelled; a cancelled analysis stores and annotates nothing. Errors are shown
in a message box as well as in the log.

## The report

- **Target** names the glibc version and `MALLOC_ALIGNMENT` and where they came
  from: the setting, a version string found in the view, the malloc_state
  layout check, the tcache chunk size, or the default.
- **Free lists** has one row per non-empty list with its size class (for
  example `tcache[3]` holds `0x50`, `largebin[64]` holds `0x400-0x430`), the
  entry count with `counts[i]` (or `num_slots[i]` from glibc 2.42), the walk
  status and the chain. Chains always list chunk addresses, also for tcache
  bins, whose stored pointers are user pointers 2 * pointer size higher.
- **Chunks** lists every walked chunk with its state (`top`, `free (<lists>)`,
  `in use`, `fencepost`, `mmapped`, `free (in no walked bin)`, `unknown (next
  header unreadable)`, or `in use, or in a fastbin` when no arena was walked)
  and the kinds of the issues at its address.
- Addresses are links: clicking one navigates the view there.
- The report is stored as view metadata (`heaplens.report`). Comments start
  with `[heap-lens]` (for example `chunk size=0x20 flags=PREV_INUSE
  state=free (tcache[0])`), existing comments are kept, comments from an
  earlier run at addresses the new result no longer describes are removed,
  and every address with an issue gets a **Heap Lens issue** tag, so the Tags
  sidebar lists them. All changes form one undo action.
- An inspection that walks no heap (Inspect tcache_perthread_struct Here, or
  Inspect Arena when the arena's heap is not found) does not replace an
  earlier heap-wide analysis: its stored report, comments and tags are kept,
  the inspection's own are added beside them (stored as
  `heaplens.inspection`), and its report says so. The next heap-wide
  analysis replaces both.

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `heaplens.glibcVersion` | `auto` | glibc version of the target (`2.17` to `2.44`). `auto` reads it from the libc banner or a `libc-2.NN.so` file name in the view; without one it starts from 2.35 and lets the malloc_state layout check and the tcache chunk size correct it. Set it per view (resource scope). An invalid stored value is reported in the report's notes. |
| `heaplens.safeLinking` | `auto` | `auto` infers from the free lists (falling back to the version), `on` always demangles, `off` never does. |
| `heaplens.mallocAlignment` | `0` | `MALLOC_ALIGNMENT` in bytes; 0 means glibc's default: 16 on 32-bit x86 and 32-bit PowerPC with glibc 2.26 or newer and on RV32, otherwise twice the pointer size. |
| `heaplens.arenaAddress` | empty | Address of the arena to use (hex or decimal). Resource or project scope only, so it never leaks into other views. |
| `heaplens.mpAddress` | empty | Address of `mp_` when the view has no `mp_` symbol (resource or project scope). |
| `heaplens.pageSize` | `4096` | Page size of the target (16 KiB or 64 KiB on some aarch64 and ppc64 kernels); the top chunk must end on a page boundary. |
| `heaplens.heapMaxSize` | `0` | `HEAP_MAX_SIZE` of thread heaps; 0 means 64 MiB on 64-bit and 1 MiB on 32-bit targets. |
| `heaplens.tcacheBins` | `0` | Bins of `tcache_perthread_struct` for patched builds; 0 means 64 before glibc 2.42 and 76 since. |
| `heaplens.tcacheCount` | `0` | Most entries per tcache bin (the `glibc.malloc.tcache_count` tunable); 0 reads `mp_.tcache_count`, else uses glibc's default (7, or 16 from 2.43). |
| `heaplens.annotate` | on | Add `[heap-lens]` comments for chunks and issues. With the defaults every walked chunk header gets one, up to `heaplens.maxComments`. |
| `heaplens.maxComments` | `10000` | Maximum number of addresses annotated per analysis: issue addresses first, then chunk headers in address order. |
| `heaplens.tagIssues` | on | Add a **Heap Lens issue** tag at every address with an issue. |
| `heaplens.applyTypes` | off | Define `malloc_state`, `tcache_perthread_struct`, `heap_info`, `malloc_par`, `malloc_chunk` and `tcache_entry` for the detected layout and apply them at the arena, tcache, `heap_info` headers and `mp_`. Types the view already has under these names (for example from libc debug information) are reused. Clear Annotations removes the applied data variables but keeps the types. |
| `heaplens.maxChunks` | `100000` | Stop the chunk walk after this many chunks. |
| `heaplens.maxChainLength` | `100000` | Stop walking one free list after this many entries. |
| `heaplens.maxReadBytes` | `268435456` | Maximum bytes read from the view for one analysis. Memory is read page by page where the analysis needs it (an unreadable page is a hole, not the end of the heap); the report notes when this limit was reached. |

## Supported glibc versions

The layouts follow glibc's `malloc/malloc.c` and `malloc/arena.c` of each
release:

| glibc | Change |
|---|---|
| 2.23 | `malloc_state.attached_threads` |
| 2.24 | `mp_.max_total_mem` removed |
| 2.26 | tcache (64 bins, `uint8_t counts[]`); `MALLOC_ALIGNMENT` 16 on i386 and 32-bit PowerPC |
| 2.27 | `malloc_state.have_fastchunks` |
| 2.29 | `tcache_entry.key` (the owning tcache struct) |
| 2.30 | `uint16_t counts[]` |
| 2.32 | safe-linking of tcache `next` and fastbin `fd` |
| 2.34 | random `tcache_key` |
| 2.35 | `heap_info.pagesize`; huge-page fields in `mp_` |
| 2.42 | 76 tcache bins (12 sorted large bins); `num_slots[]` counts the free slots left, from `mp_.tcache_count` down |
| 2.43 | fastbins removed (no `fastbinsY`, no `have_fastchunks`); `TCACHE_FILL_COUNT` 16; the tcache struct is allocated at the first `free()`, so it is found by searching the heap; mmapped chunks come from `mmap_set_chunk` (the size leaves out a trailing `CHUNK_HDR_SZ`, bit 0 of `prev_size` is `MMAP_HP`) |
| 2.44 | `mp_.tcache_unsorted_limit` removed |

When the configured or default version does not fit the data, Heap Lens
corrects it and says so in the report's notes: the **malloc_state layout
check** tries every layout (and, on 32-bit targets, both `MALLOC_ALIGNMENT`
values) and keeps the one in which the empty bins link to themselves; the
position of a thread arena after its `heap_info` tells the `heap_info`
layouts apart; and the size of the tcache chunk tells the `counts[]` width and
bin count.

The test suite runs against heaps of real processes (Ubuntu builds of glibc;
see `tests/fixtures/real/README.md`): glibc 2.23, 2.27, 2.31, 2.35, 2.39,
2.42, 2.43 and 2.44 on x86-64, 2.23, 2.27, 2.35 and 2.43 on i386, and, under
qemu-user, 2.35 and 2.43 on aarch64 and on big-endian s390x and 2.27, 2.35 and
2.43 on 32-bit ARM. It compares the results with glibc's own `malloc_info()`.

## Issue kinds

| Kind | Meaning |
|---|---|
| `invalid_size` | Chunk size below `MINSIZE` (0x20 on 64-bit, 0x10 on 32-bit), or not below the arena's `system_mem` (glibc: "free(): invalid next size", "malloc(): invalid size (unsorted)"). |
| `misaligned_size` | Chunk size not a multiple of `MALLOC_ALIGNMENT`. The top chunk is exempt, as in glibc. |
| `misaligned_chunk` | The user pointer of a chunk or a free-list entry is not `MALLOC_ALIGNMENT` aligned. |
| `prev_inuse_mismatch` | `PREV_INUSE` disagrees with the state of the previous chunk: clear after a tcache/fastbin chunk, set after a chunk in a regular bin, clear after a chunk found in no bin (warning), or clear on the top chunk. |
| `prev_size_mismatch` | `PREV_INUSE` is clear but `prev_size` differs from the size of the previous chunk. |
| `adjacent_free_chunks` | A chunk in an unsorted, small or large bin borders another such chunk or the top chunk; glibc always merges these. |
| `double_free` | A chunk is linked into more than one free list, or a list loops back on itself. |
| `corrupted_fd` | A forward link (`fd`, or tcache `next`) points to memory that could not be read, or a circular bin contains a NULL link. |
| `corrupted_bk` | A `bk` link does not point to the previous node of its bin. |
| `corrupted_fd_nextsize` | A large-bin skip-list link is wrong: a size-group leader's `fd_nextsize` does not lead to the next smaller group (wrapping from the smallest to the largest), `fd_nextsize->bk_nextsize` does not point back (glibc: "corrupted double-linked list (not small)"), or a later chunk of a group has non-NULL links. The large-bin attack overwrites these. |
| `corrupted_bk_nextsize` | The same for `bk_nextsize`. |
| `bin_size_mismatch` | A chunk's size does not belong in the bin that holds it (fastbin, tcache, small or large bin index, or below `MINSIZE`), or a fastbin chunk is larger than `global_max_fast` (warning). |
| `largebin_order` | A large bin is not sorted by non-increasing size along `fd`. |
| `tcache_order` | A large tcache bin (glibc 2.42+) is not sorted by increasing size. |
| `tcache_count_mismatch` | `counts[i]` (or, from glibc 2.42, `tcache_count - num_slots[i]`) differs from the length of tcache bin `i`; the detail names the pattern (count without entries, entries without count). |
| `tcache_count_exceeded` | A tcache bin holds more entries than `mp_.tcache_count` allows (warning). |
| `tcache_key_mismatch` | A tcache entry's `key` is not what `tcache_put` stores (glibc 2.29-2.33: the tcache struct address; 2.34+: the random key shared by all entries, never 0) (warning). |
| `non_main_arena_mismatch` | `NON_MAIN_ARENA` disagrees with the owning arena: set on a main-arena chunk or bin entry (free() would look up a fake `heap_info`, House of Mind), or clear on an in-use or tcache/fastbin chunk of a thread arena. |
| `mmapped_in_arena` | `IS_MMAPPED` is set on a chunk inside an arena heap or on a free-list entry (free() would call `munmap_chunk()`, calloc() would skip zeroing). |
| `chain_limit` | A free list was longer than `heaplens.maxChainLength` (warning). |
| `orphan_bin_entry` | A free-list entry lies inside the walked heap but does not start a chunk (overlapping or fake chunk). |
| `corrupted_region` | The chunk walk met a corrupted header and resumed at the next chunk it could trust (a free-list entry, the top chunk, `last_remainder`, or a run of valid headers found by scanning); the skipped range is reported. |
| `arena_unreadable` | The arena could not be read. |
| `tcache_unreadable` | The tcache struct could not be read. |
| `heap_unmapped` | The heap start is not readable. |
| `heap_truncated` | The readable memory ends inside a chunk header, or a page is unreadable (warning). |
| `chunk_overflow` | A chunk runs past the readable heap or over the top chunk. |
| `chunk_limit` | The chunk walk hit `heaplens.maxChunks` (warning). |
| `top_not_reached` | The walk ended inside the heap region without meeting the arena's top chunk (warning). |
| `top_outside_heap` | The arena's top chunk lies outside every walked heap region. |
| `corrupted_top_size` | The top chunk is larger than the arena's `system_mem` (House of Force) or below `MINSIZE` (error), or extends past the end of the readable heap (warning). |
| `top_end_misaligned` | The top chunk does not end on a page boundary (`heaplens.pageSize`); sysmalloc() asserts it does, so the top size was overwritten (House of Orange). |
| `arena_inconsistent` | The arena disagrees with itself (warnings unless noted): a `binmap` bit is clear for a non-empty bin, `have_fastchunks` (or `FASTCHUNKS_BIT`) says there are no fast chunks although a fastbin holds some, `system_mem` exceeds `max_system_mem`, `last_remainder` lies outside the heap, the `next` ring does not close, or `global_max_fast` is above the largest value `mallopt()` can set (error). |
| `heap_info_unreadable` | A thread heap's `heap_info` could not be read. |
| `heap_info_mismatch` | A `heap_info` names another arena or has an implausible size, `mprotect_size`, `pagesize` or `prev`. |
| `heap_info_cycle` | The `heap_info.prev` chain loops (warning). |

Fenceposts are exempt from the size and alignment checks, including the lone
size-0 fencepost that ends a thread heap whose old top was too small to free.

## Using the core without Binary Ninja

`heap_lens/core` uses only the Python standard library (3.10 or newer). With
the repository root on `sys.path`:

```python
from heap_lens.core import AnalysisOptions, Memory, analyze_heap
from heap_lens.core.report import format_report

heap = open("heap.bin", "rb").read()         # bytes of the [heap] mapping
arena = open("main_arena.bin", "rb").read()  # bytes starting at main_arena
memory = Memory([(0x555555559000, heap), (0x7FFFF7E19C80, arena)])
report = analyze_heap(memory, 0x555555559000, arena_addr=0x7FFFF7E19C80,
                      options=AnalysisOptions(glibc_version=(2, 35)))
print(format_report(report))
```

`analyze_arenas(memory, main_arena)` analyses every arena of the ring, and
`PagedMemory(spans, fetch)` reads memory on demand through a callback.
Lower-level functions take a bytes snapshot plus an optional `base` address
(or a `Memory`): `parse_chunk`, `walk_chunks`, `parse_malloc_state`,
`walk_fastbin`, `walk_bin` (whose head is the bin header returned by
`Arena.bin_header`), `walk_tcache`, `detect_safe_linking`, `demangle_ptr`
and `check_consistency`; `heaps.read_heap_info`, `mallocpar.read_malloc_par`,
`chunkview.inspect_chunk` and `cdecls.c_declarations` work on a `ByteReader`
or `HeapParams`. `demangle_ptr(ptr, base)` returns `(base >> 12) ^ ptr`,
glibc's `REVEAL_PTR` with `base` being the address the value was read from.
Malformed input raises `heap_lens.core.errors.ParseError`; a progress callback
that returns a false value raises `AnalysisCancelled`.

## Limitations

- Only glibc ptmalloc2 is understood; other allocators (jemalloc, musl, tcmalloc)
  are not.
- The real-process fixtures cover x86-64, i386, aarch64, 32-bit ARM and
  s390x. Other architectures (PowerPC, MIPS, RISC-V) use the same arithmetic
  with their pointer size, byte order and `MALLOC_ALIGNMENT`, but are only
  covered by synthetic tests.
- Mmapped chunks are not enumerated, because no list references them; Show
  Chunk decodes one when selected.
- When several threads share an arena, only one `tcache_perthread_struct` is
  walked (the arena's first chunk, or the first one found); the report lists
  the other candidates so they can be inspected one by one.
- Safe-linking inference and the layout and tcache checks are heuristics; set
  `heaplens.safeLinking`, `heaplens.glibcVersion` or `heaplens.mallocAlignment`
  when they guess wrong.
- The Binary Ninja glue is tested against a stub of the Binary Ninja API whose
  signatures are checked against the Python sources of a local installation.

## Development

```
python -m pytest tests/
python -m coverage run -m pytest tests/ && python -m coverage report
```

## License

MIT, Copyright (c) 2026 Kazuma Matsumoto. See [LICENSE](LICENSE).
