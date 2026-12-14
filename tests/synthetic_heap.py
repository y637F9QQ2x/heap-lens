"""Synthetic glibc heap snapshots for the tests.

Chunks, free lists and arenas are laid out the way glibc ``malloc/malloc.c``
lays them out: chunk headers are ``prev_size``/``size|flags``, free regular
chunks clear their successor's ``PREV_INUSE`` and set its ``prev_size``,
fastbin/tcache chunks keep it set, bins are circular through the arena's
``bin_at`` headers, and fastbin ``fd``/tcache ``next`` links are protected with
``PROTECT_PTR`` when the selected glibc version uses safe-linking.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence

from heap_lens.core.arena import FASTCHUNKS_BIT, Arena, encode_malloc_state, initial_arena
from heap_lens.core.memory import Memory
from heap_lens.core.params import NON_MAIN_ARENA, PREV_INUSE, HeapParams
from heap_lens.core.safe_linking import protect_ptr

HEAP_BASE_64 = 0x555555559000
MAIN_ARENA_64 = 0x7FFFF7E19C80  # a typical x86-64 main_arena address (libc data near the top of user space)
HEAP_BASE_32 = 0x5655A000
MAIN_ARENA_32 = 0xF7FA9780
HEAP_SIZE = 0x21000
TCACHE_KEY = 0x6B2F1D0C4A3E5F71


class HeapImage:
    """A bytearray mapped at ``base`` with pointer-sized accessors."""

    def __init__(self, base: int, size: int, ptrsize: int = 8, endian: str = "little") -> None:
        self.base = base
        self.buf = bytearray(size)
        self.ptrsize = ptrsize
        self.endian = endian

    @property
    def end(self) -> int:
        return self.base + len(self.buf)

    def put(self, addr: int, value: int, size: Optional[int] = None) -> None:
        width = size or self.ptrsize
        offset = addr - self.base
        assert 0 <= offset and offset + width <= len(self.buf), hex(addr)
        self.buf[offset:offset + width] = (value & ((1 << (8 * width)) - 1)).to_bytes(width, self.endian)

    def get(self, addr: int, size: Optional[int] = None) -> int:
        width = size or self.ptrsize
        offset = addr - self.base
        return int.from_bytes(self.buf[offset:offset + width], self.endian)

    def chunk(self, addr: int, size: int, *, prev_inuse: bool = True, prev_size: int = 0, flags: int = 0) -> None:
        self.put(addr, prev_size)
        self.put(addr + self.ptrsize, size | (PREV_INUSE if prev_inuse else 0) | flags)

    def to_bytes(self) -> bytes:
        return bytes(self.buf)


class HeapBuilder:
    """Places chunks sequentially and links free lists like glibc would."""

    def __init__(self, params: HeapParams, base: int, size: int, arena_addr: int) -> None:
        self.params = params
        self.heap = HeapImage(base, size, params.ptrsize, params.endian)
        self.arena: Arena = initial_arena(arena_addr, params.ptrsize, glibc_version=params.glibc_version,
                                          malloc_alignment=params.malloc_alignment, system_mem=size)
        # glibc aligns the first chunk so that its user pointer is MALLOC_ALIGNMENT aligned
        # (8 bytes into the page on i386, where MALLOC_ALIGNMENT is 16 but the header is 8 bytes).
        self.cursor = base + (-(base + 2 * params.ptrsize)) % params.malloc_alignment
        self.first_chunk = self.cursor
        self.last_size = 0
        self.sizes: Dict[int, int] = {}
        self.tcache_addr: Optional[int] = None
        self.chunk_flags = 0  # NON_MAIN_ARENA for the in-use chunks of a thread arena

    @property
    def p(self) -> int:
        return self.params.ptrsize

    def protect(self, pos: int, ptr: int) -> int:
        if self.params.safe_linking:
            return protect_ptr(pos, ptr, ptrsize=self.p)
        return ptr

    def alloc(self, size: int, *, prev_free: bool = False, flags: int = 0) -> int:
        addr = self.cursor
        self.heap.chunk(addr, size, prev_inuse=not prev_free, prev_size=self.last_size if prev_free else 0,
                        flags=flags | self.chunk_flags)
        self.sizes[addr] = size
        self.cursor += size
        self.last_size = size
        return addr

    def tcache_struct(self) -> int:
        addr = self.alloc(self.params.tcache_chunk_size())
        self.tcache_addr = addr + 2 * self.p
        if self.params.tcache_uses_slots:  # tcache_init() sets every num_slots[] to mp_.tcache_count
            for index in range(self.params.tcache_nbins):
                self.heap.put(self.tcache_addr + 2 * index, self.params.tcache_fill_count, 2)
        return addr

    def top(self) -> int:
        addr = self.cursor
        size = self.heap.end - addr
        self.heap.chunk(addr, size)
        self.arena = replace(self.arena, top=addr)
        return addr

    def link_fastbin(self, index: int, chunks: Sequence[int]) -> None:
        self.arena = self.arena.with_fastbin(index, chunks[0] if chunks else 0)
        if chunks:  # free() marks the arena as holding fast chunks
            if self.arena.have_fastchunks is not None:
                self.arena = replace(self.arena, have_fastchunks=1)
            else:
                self.arena = replace(self.arena, flags=self.arena.flags & ~FASTCHUNKS_BIT)
        for position, chunk in enumerate(chunks):
            nxt = chunks[position + 1] if position + 1 < len(chunks) else 0
            fd = chunk + 2 * self.p
            self.heap.put(fd, self.protect(fd, nxt))

    def link_tcache(self, index: int, chunks: Sequence[int]) -> None:
        assert self.tcache_addr is not None
        width = self.params.tcache_counts_size
        count = self.params.tcache_fill_count - len(chunks) if self.params.tcache_uses_slots else len(chunks)
        self.heap.put(self.tcache_addr + index * width, count, width)
        slot = self.tcache_addr + self.params.tcache_entries_offset() + index * self.p
        self.heap.put(slot, chunks[0] + 2 * self.p if chunks else 0)
        for position, chunk in enumerate(chunks):
            mem = chunk + 2 * self.p
            nxt = chunks[position + 1] + 2 * self.p if position + 1 < len(chunks) else 0
            self.heap.put(mem, self.protect(mem, nxt))
            key = self.tcache_key()
            if key is not None:
                self.heap.put(mem + self.p, key)

    def tcache_key(self) -> Optional[int]:
        """What ``tcache_put`` stores in ``tcache_entry.key`` for this glibc version."""
        if self.params.glibc_version >= (2, 34):
            return TCACHE_KEY & self.params.ptr_mask
        if self.params.glibc_version >= (2, 29):
            return self.tcache_addr
        return None

    def link_bin(self, index: int, chunks: Sequence[int]) -> None:
        header = self.arena.bin_header(index)
        nodes = [header] + list(chunks)
        for position, node in enumerate(nodes):
            fd = nodes[(position + 1) % len(nodes)]
            bk = nodes[position - 1]
            if node == header:
                self.arena = self.arena.with_bin(index, fd, bk)
                if chunks and index >= 2:  # mark_bin() when a chunk is sorted into its bin
                    binmap = list(self.arena.binmap)
                    binmap[index >> 5] |= 1 << (index & 31)
                    self.arena = replace(self.arena, binmap=binmap)
            else:
                self.heap.put(node + 2 * self.p, fd)
                self.heap.put(node + 3 * self.p, bk)
        if index >= 64:
            self.link_nextsize(chunks)

    def link_nextsize(self, chunks: Sequence[int]) -> None:
        """Large-bin skip list: leaders of each size group form a ring, later chunks keep NULL links."""
        leaders = [chunk for position, chunk in enumerate(chunks)
                   if position == 0 or self.sizes[chunk] != self.sizes[chunks[position - 1]]]
        for chunk in chunks:
            if chunk in leaders:
                position = leaders.index(chunk)
                self.heap.put(chunk + 4 * self.p, leaders[(position + 1) % len(leaders)])
                self.heap.put(chunk + 5 * self.p, leaders[position - 1])
            else:
                self.heap.put(chunk + 4 * self.p, 0)
                self.heap.put(chunk + 5 * self.p, 0)

    def arena_bytes(self) -> bytes:
        return encode_malloc_state(self.arena, endian=self.params.endian)

    def memory(self) -> Memory:
        return Memory([(self.heap.base, self.heap.to_bytes()), (self.arena.addr, self.arena_bytes())])


@dataclass
class Scenario:
    builder: HeapBuilder
    names: Dict[str, int]
    large_bins: Dict[int, List[int]]

    @property
    def params(self) -> HeapParams:
        return self.builder.params

    @property
    def heap(self) -> HeapImage:
        return self.builder.heap

    @property
    def arena(self) -> Arena:
        return self.builder.arena

    @property
    def base(self) -> int:
        """Address of the first chunk (the mapping start, except on i386)."""
        return self.builder.first_chunk

    @property
    def mapping(self) -> int:
        """Start of the heap mapping."""
        return self.builder.heap.base

    @property
    def tcache_addr(self) -> Optional[int]:
        return self.builder.tcache_addr

    def __getitem__(self, name: str) -> int:
        return self.names[name]

    def memory(self) -> Memory:
        return self.builder.memory()


def standard_heap(
    params: Optional[HeapParams] = None,
    *,
    base: Optional[int] = None,
    arena_addr: Optional[int] = None,
    size: int = HEAP_SIZE,
) -> Scenario:
    """A consistent heap with a chunk in every kind of free list.

    Layout: tcache struct (glibc 2.26+), two minimum-size chunks in tcache[0]
    (fastbin[0] before 2.26), an allocated chunk, an unsorted chunk, a
    fastbin[0] chunk, a small-bin chunk, two large-bin chunks, guards and top.
    """
    params = params or HeapParams()
    if base is None:
        base = HEAP_BASE_64 if params.ptrsize == 8 else HEAP_BASE_32
    if arena_addr is None:
        arena_addr = MAIN_ARENA_64 if params.ptrsize == 8 else MAIN_ARENA_32
    b = HeapBuilder(params, base, size, arena_addr)
    align, minsize = params.malloc_alignment, params.minsize
    names: Dict[str, int] = {}
    if params.has_tcache:
        names["tcache"] = b.tcache_struct()
    names["t1"] = b.alloc(minsize)
    names["t2"] = b.alloc(minsize)
    names["used1"] = b.alloc(minsize + align)
    names["unsorted"] = b.alloc(9 * align)
    names["after_unsorted"] = b.alloc(minsize, prev_free=True)
    names["fast"] = b.alloc(minsize)
    names["small"] = b.alloc(16 * align)
    names["after_small"] = b.alloc(minsize, prev_free=True)
    names["large1"] = b.alloc(params.min_large_size + align)
    names["guard1"] = b.alloc(minsize, prev_free=True)
    names["large2"] = b.alloc(params.min_large_size)
    names["guard2"] = b.alloc(minsize, prev_free=True)
    names["used2"] = b.alloc(4 * align)
    names["top"] = b.top()
    if params.has_tcache and not params.has_fastbins:  # glibc 2.43+: no fastbins, 16 tcache slots
        b.link_tcache(0, [names["t1"], names["t2"], names["fast"]])
    elif params.has_tcache:
        b.link_tcache(0, [names["t1"], names["t2"]])
        b.link_fastbin(0, [names["fast"]])
    else:
        b.link_fastbin(0, [names["fast"], names["t1"], names["t2"]])
    b.link_bin(1, [names["unsorted"]])
    b.link_bin(params.smallbin_index(16 * align), [names["small"]])
    large_bins: Dict[int, List[int]] = {}
    for name in ("large1", "large2"):
        large_bins.setdefault(params.largebin_index(b.sizes[names[name]]), []).append(names[name])
    for index, chunks in large_bins.items():
        b.link_bin(index, chunks)
    return Scenario(builder=b, names=names, large_bins=large_bins)


HEAP_64 = 0x7FFFF0000000
HEAP_32 = 0xF7000000


@dataclass
class ThreadScenario:
    """A thread arena with one or more heaps, plus the main heap of :func:`standard_heap`."""

    main: Scenario
    builders: List["HeapBuilder"]
    arena: Arena
    names: Dict[str, int]
    heap_infos: List[int]

    @property
    def params(self) -> HeapParams:
        return self.main.params

    def __getitem__(self, name: str) -> int:
        return self.names[name]

    def regions(self) -> List:
        out = [(self.main.mapping, self.main.heap.to_bytes()), (self.main.arena.addr, self.main.builder.arena_bytes())]
        for builder in self.builders:
            out.append((builder.heap.base, builder.heap.to_bytes()))
        return out

    def memory(self) -> Memory:
        return Memory(self.regions())


def thread_heaps(params: Optional[HeapParams] = None, *, heaps: int = 1, size: int = HEAP_SIZE) -> ThreadScenario:
    """A thread arena (heap_info, malloc_state, chunks like glibc writes them) linked into the main arena ring.

    The first heap holds the arena right after its heap_info, then a tcache
    struct, two tcache chunks, an in-use chunk, an unsorted chunk (whose
    NON_MAIN_ARENA bit glibc clears) and, before glibc 2.43, a fastbin
    chunk.  With ``heaps`` > 1 every earlier heap ends with its old top freed
    into the unsorted bin and a fencepost pair, and the newest heap holds the
    top chunk.
    """
    params = params or HeapParams()
    main = standard_heap(params)
    base = HEAP_64 if params.ptrsize == 8 else HEAP_32
    heap_max = params.default_heap_max_size
    arena_addr = base + params.heap_info_size
    builders: List[HeapBuilder] = []
    names: Dict[str, int] = {}
    infos: List[int] = []
    first = HeapBuilder(params, base, size, arena_addr)
    first.arena = initial_arena(arena_addr, params.ptrsize, glibc_version=params.glibc_version,
                                malloc_alignment=params.malloc_alignment, main=False, system_mem=size * heaps)
    from heap_lens.core.heaps import thread_first_chunk
    first.cursor = first.first_chunk = thread_first_chunk(params, arena_addr)
    first.chunk_flags = NON_MAIN_ARENA
    builders.append(first)
    b = first
    if params.has_tcache:
        names["tcache"] = b.tcache_struct()
    names["t1"] = b.alloc(params.minsize)
    names["used"] = b.alloc(params.minsize + params.malloc_alignment)
    names["unsorted"] = b.alloc(9 * params.malloc_alignment)
    b.chunk_flags = NON_MAIN_ARENA
    names["after_unsorted"] = b.alloc(params.minsize, prev_free=True)
    if params.has_fastbins:
        names["fast"] = b.alloc(params.minsize)
    names["guard"] = b.alloc(params.minsize)
    # glibc clears NON_MAIN_ARENA of chunks it puts in regular bins (set_head(p, size | PREV_INUSE))
    b.heap.put(names["unsorted"] + params.ptrsize, 9 * params.malloc_alignment | PREV_INUSE)
    unsorted = [names["unsorted"]]
    for number in range(1, heaps):
        # close this heap: old top freed (into unsorted) and a fencepost pair at its end
        old_top = b.cursor
        end = b.heap.end
        freed = (end - old_top - params.minsize) & ~params.align_mask  # sysmalloc's old_size
        fence = old_top + freed
        b.heap.chunk(old_top, freed)
        b.heap.chunk(fence, params.chunk_hdr_sz, prev_inuse=False, prev_size=freed)
        b.heap.chunk(fence + params.chunk_hdr_sz, 0)
        b.sizes[old_top] = freed
        unsorted.append(old_top)
        names[f"heap{number - 1}_old_top"] = old_top
        nxt = HeapBuilder(params, base - number * heap_max, size, arena_addr)
        nxt.arena = b.arena
        nxt.cursor = nxt.first_chunk = nxt.heap.base + params.heap_info_size
        nxt.chunk_flags = NON_MAIN_ARENA
        nxt.tcache_addr = b.tcache_addr
        names[f"heap{number}_used"] = nxt.alloc(params.minsize)
        builders.append(nxt)
        b = nxt
    names["top"] = b.top()
    first.arena = b.arena
    for builder in builders:
        builder.arena = b.arena
    if params.has_tcache:
        first.link_tcache(0, [names["t1"]])
    if params.has_fastbins:
        first.link_fastbin(0, [names["fast"]])
    def put_any(addr: int, value: int) -> None:
        for builder in builders:
            if builder.heap.base <= addr < builder.heap.end:
                builder.heap.put(addr, value)
                return
        raise AssertionError(hex(addr))

    header = first.arena.bin_header(1)
    nodes = [header] + unsorted
    for position, node in enumerate(nodes):
        fd, bk = nodes[(position + 1) % len(nodes)], nodes[position - 1]
        if node == header:
            first.arena = first.arena.with_bin(1, fd, bk)
        else:
            put_any(node + 2 * params.ptrsize, fd)
            put_any(node + 3 * params.ptrsize, bk)
    for builder in builders:  # link_bin and link_* wrote into first's arena; share it
        builder.arena = first.arena
    arena = first.arena
    # thread.next = main_arena and main_arena.next = thread: a ring of two
    arena = replace(arena, next=main.arena.addr)
    main.builder.arena = replace(main.builder.arena, next=arena_addr)
    for position, builder in enumerate(builders):
        heap = builder.heap.base
        prev = builders[position - 1].heap.base if position else 0
        values = [arena_addr, prev, size, size] + ([4096] if params.heap_info_has_pagesize else [])
        for index, value in enumerate(values):
            builder.heap.put(heap + index * params.ptrsize, value)
        infos.append(heap)
    blob = encode_malloc_state(arena, endian=params.endian)
    offset = arena_addr - first.heap.base
    first.heap.buf[offset:offset + len(blob)] = blob
    for builder in builders:
        builder.arena = arena
    return ThreadScenario(main=main, builders=builders, arena=arena, names=names, heap_infos=infos)


ARENAS_64 = 0x7FFFF7000000  # thread arenas of heap_info_chain(): below main_arena, above its heaps
ARENAS_32 = 0xF7800000


@dataclass
class ChainScene:
    """Thread arenas whose top chunks all lie in the newest heap of one long ``heap_info`` chain.

    ``heap_fields[k]`` are the ``heap_info`` fields of the heap at
    ``heap_infos[k]`` (newest first; ``prev`` leads to the next one) and
    ``arena_fields[i]`` the ``top`` and ``next`` of the thread arena at
    ``arenas[i]``; tests may change them before calling :meth:`memory`.
    Each heap is one readable page holding its ``heap_info`` and, with
    ``chunks``, a top chunk (newest heap) or an in-use chunk and a fencepost
    pair (older heaps) after it.
    """

    main: Scenario
    arenas: List[int]
    heap_infos: List[int]
    heap_fields: List[Dict[str, int]]
    arena_fields: List[Dict[str, int]]
    page: int = 0x1000
    chunks: bool = False

    def _heap_page(self, position: int, info: bytes) -> bytes:
        params = self.params
        if not self.chunks:
            return info
        page = HeapImage(self.heap_infos[position], self.page, params.ptrsize, params.endian)
        page.buf[:len(info)] = info
        first = page.base + params.heap_info_size
        if position == 0:  # the newest heap holds the top chunk
            page.chunk(first, page.end - first)
            return page.to_bytes()
        hdr = params.chunk_hdr_sz
        used = (page.end - first - 2 * hdr) & ~params.align_mask
        page.chunk(first, used, flags=NON_MAIN_ARENA)
        page.chunk(first + used, hdr)
        page.chunk(first + used + hdr, 0)
        return page.to_bytes()

    @property
    def params(self) -> HeapParams:
        return self.main.params

    @property
    def main_arena(self) -> int:
        return self.main.arena.addr

    def blobs(self) -> List[tuple]:
        params = self.params
        from heap_lens.core.heaps import HeapInfo, encode_heap_info

        main_arena = replace(self.main.arena, next=self.arenas[0] if self.arenas else self.main.arena.addr)
        out = [(self.main.mapping, self.main.heap.to_bytes()),
               (main_arena.addr, encode_malloc_state(main_arena, endian=params.endian))]
        block = bytearray(self.page * len(self.arenas))
        for position, (addr, fields) in enumerate(zip(self.arenas, self.arena_fields)):
            arena = replace(initial_arena(addr, params.ptrsize, glibc_version=params.glibc_version,
                                          malloc_alignment=params.malloc_alignment, main=False,
                                          system_mem=self.page),
                            top=fields["top"], next=fields["next"])
            blob = encode_malloc_state(arena, endian=params.endian)
            block[position * self.page:position * self.page + len(blob)] = blob
        if self.arenas:
            out.append((self.arenas[0], bytes(block)))
        for position, (addr, fields) in enumerate(zip(self.heap_infos, self.heap_fields)):
            info = HeapInfo(addr=addr, ar_ptr=fields["ar_ptr"], prev=fields["prev"], size=fields["size"],
                            mprotect_size=fields["mprotect_size"], pagesize=fields.get("pagesize"),
                            struct_size=params.heap_info_size)
            out.append((addr, self._heap_page(position, encode_heap_info(info, params))))
        return out

    def memory(self, *, max_bytes: int = 1 << 28) -> "PagedMemory":
        """Demand-paged memory over :meth:`blobs` (each heap page reads as zeros after its heap_info)."""
        from bisect import bisect_right

        from heap_lens.core.memory import PagedMemory

        blobs = sorted(self.blobs())
        heap_pages = set(self.heap_infos)
        sizes = {start: max(len(data), self.page) if start in heap_pages else len(data) for start, data in blobs}
        starts = [start for start, _ in blobs]
        spans = [(start, start + sizes[start]) for start in starts]

        def fetch(addr: int, size: int) -> bytes:
            index = bisect_right(starts, addr) - 1
            if index < 0:
                return b""
            start, data = blobs[index]
            offset = addr - start
            if offset >= sizes[start]:
                return b""
            chunk = data[offset:offset + size]
            return chunk + bytes(min(size, sizes[start] - offset) - len(chunk))

        return PagedMemory(spans, fetch, max_bytes=max_bytes)


def heap_info_chain(params: Optional[HeapParams] = None, *, arenas: int = 255, heaps: int = 4096,
                    chunks: bool = False) -> ChainScene:
    """The all-arenas worst case: ``arenas`` thread arenas in the ``main_arena.next`` ring, one chain of ``heaps``.

    Every thread arena's ``top`` lies in the newest heap and every heap has
    ``size = sizeof(heap_info) + 1``, so its region ends before its first
    chunk header: each arena walks every heap, finds no chunk and reports a
    ``heap_truncated`` and a ``heap_info_mismatch`` (``ar_ptr`` names the
    first thread arena) for each, plus a ``top_outside_heap`` that lists
    the walked spans.  With ``chunks`` the heaps hold chunks instead (see
    :class:`ChainScene`), their ``size`` is the page and the tops point at
    the top chunk.
    """
    params = params or HeapParams()
    main = standard_heap(params)
    heap_max = params.default_heap_max_size
    newest = HEAP_64 if params.ptrsize == 8 else HEAP_32
    base = ARENAS_64 if params.ptrsize == 8 else ARENAS_32
    page = 0x1000
    infos = [newest - index * heap_max for index in range(heaps)]
    addrs = [base + index * page for index in range(arenas)]
    size = page if chunks else params.heap_info_size + 1
    top = (infos[0] + (params.heap_info_size if chunks else 0x100)) if infos else 0
    heap_fields = [{"ar_ptr": addrs[0] if addrs else 0, "prev": infos[index + 1] if index + 1 < heaps else 0,
                    "size": size, "mprotect_size": size, "pagesize": 4096 if params.heap_info_has_pagesize else 0}
                   for index in range(heaps)]
    arena_fields = [{"top": top, "next": addrs[index + 1] if index + 1 < arenas else main.arena.addr}
                    for index in range(arenas)]
    return ChainScene(main=main, arenas=addrs, heap_infos=infos, heap_fields=heap_fields, arena_fields=arena_fields,
                      page=page, chunks=chunks)
