from __future__ import annotations

import pytest

from heap_lens.core.bins import (
    KIND_BIN,
    KIND_FASTBIN,
    KIND_LARGEBIN,
    KIND_SMALLBIN,
    KIND_TCACHE,
    KIND_UNSORTED,
    STATUS_CYCLE,
    STATUS_LIMIT,
    STATUS_NULL,
    STATUS_OK,
    STATUS_UNMAPPED,
    BinWalk,
    TcacheState,
    bin_kind,
    bin_label,
    encode_tcache,
    infer_safe_linking,
    parse_tcache,
    trace_bin,
    trace_fastbin,
    trace_tcache,
    walk_bin,
    walk_fastbin,
    walk_tcache,
)
from heap_lens.core.analysis import AnalysisOptions, analyze_heap
from heap_lens.core.errors import ParseError
from heap_lens.core.memory import ByteReader, Memory
from heap_lens.core.params import HeapParams
from heap_lens.core.safe_linking import protect_ptr

from synthetic_heap import HeapImage, standard_heap

BASE = 0x555555559000


def image(size=0x1000, ptrsize=8, endian="little", base=BASE):
    return HeapImage(base, size, ptrsize, endian)


def fastbin_list(img, chunks, *, protect, size=0x20):
    for position, chunk in enumerate(chunks):
        img.chunk(chunk, size)
        nxt = chunks[position + 1] if position + 1 < len(chunks) else 0
        fd = chunk + 2 * img.ptrsize
        img.put(fd, protect_ptr(fd, nxt, ptrsize=img.ptrsize) if protect else nxt)


A, B, C = BASE + 0x290, BASE + 0x2B0, BASE + 0x2D0


@pytest.mark.parametrize("protect", [False, True])
def test_walk_fastbin_known_chain(protect):
    img = image()
    fastbin_list(img, [A, B, C], protect=protect)
    assert walk_fastbin(img.to_bytes(), A, 8, base=BASE) == [A, B, C]
    walk = trace_fastbin(img.to_bytes(), A, 8, base=BASE, index=0)
    assert walk.status == STATUS_OK and walk.ok and walk.safe_linking is protect
    assert walk.sizes == (0x20, 0x20, 0x20) and walk.kind == KIND_FASTBIN and walk.label == "fastbin[0]"
    assert walk.bad_from is None and walk.bad_value is None
    forced = trace_fastbin(img.to_bytes(), A, 8, base=BASE, safe_linking=protect)
    assert forced.entries == (A, B, C)


def test_wrong_mode_stops_on_first_bad_link():
    img = image()
    fastbin_list(img, [A, B], protect=True)
    walk = trace_fastbin(img.to_bytes(), A, 8, base=BASE, safe_linking=False)
    assert walk.entries == (A,) and walk.status == STATUS_UNMAPPED
    assert walk.bad_from == A and walk.bad_value == protect_ptr(A + 16, B)


def test_fastbin_cycle_from_double_free():
    img = image()
    fastbin_list(img, [A, B], protect=True)
    img.put(B + 16, protect_ptr(B + 16, A))  # classic fastbin dup: A -> B -> A
    walk = trace_fastbin(img.to_bytes(), A, 8, base=BASE)
    assert walk.entries == (A, B) and walk.status == STATUS_CYCLE
    assert walk.bad_from == B and walk.bad_value == A and not walk.ok


def test_fastbin_unmapped_head_and_empty_list():
    img = image()
    walk = trace_fastbin(img.to_bytes(), 0x4141414141414141, 8, base=BASE)
    assert walk.entries == () and walk.status == STATUS_UNMAPPED and walk.bad_from is None
    assert walk.bad_value == 0x4141414141414141
    empty = trace_fastbin(img.to_bytes(), 0, 8, base=BASE)
    assert empty.entries == () and empty.status == STATUS_OK and empty.safe_linking is False


def test_fastbin_limit():
    img = image()
    chunks = [BASE + 0x100 + 0x20 * i for i in range(10)]
    fastbin_list(img, chunks, protect=False)
    walk = trace_fastbin(img.to_bytes(), chunks[0], 8, base=BASE, max_entries=3)
    assert walk.entries == tuple(chunks[:3]) and walk.status == STATUS_LIMIT
    assert walk.bad_from == chunks[2] and walk.bad_value == chunks[3]
    assert walk_fastbin(img.to_bytes(), chunks[0], 8, base=BASE, max_entries=3) == chunks[:3]


def test_fastbin_follows_misaligned_fake_chunk():
    # before glibc 2.32 nothing checks fastbin alignment, so attacks use misaligned fake chunks
    img = image()
    fake = BASE + 0x40D
    img.chunk(A, 0x70)
    img.put(A + 16, fake)
    img.put(fake + 8, 0x7F)
    img.put(fake + 16, 0)
    walk = trace_fastbin(img.to_bytes(), A, 8, base=BASE)
    assert walk.entries == (A, fake) and walk.safe_linking is False and walk.sizes == (0x70, 0x78)


def test_fastbin_32bit_big_endian():
    img = image(ptrsize=4, endian="big", base=0x5655A000)
    chunks = [0x5655A100, 0x5655A110]
    fastbin_list(img, chunks, protect=True, size=0x10)
    walk = trace_fastbin(img.to_bytes(), chunks[0], 4, base=0x5655A000, endian="big")
    assert walk.entries == tuple(chunks) and walk.safe_linking and walk.ptrsize == 4


def circular(img, header, nodes, p=8):
    ring = [header] + nodes
    for position, node in enumerate(ring):
        img.put(node + 2 * p, ring[(position + 1) % len(ring)])
        img.put(node + 3 * p, ring[position - 1])


def test_walk_bin_known_chain():
    img = image()
    header = BASE + 0x60
    nodes = [BASE + 0x300, BASE + 0x400, BASE + 0x500]
    for node in nodes:
        img.chunk(node, 0x90)
    circular(img, header, nodes)
    assert walk_bin(img.to_bytes(), header, 8, base=BASE) == nodes
    walk = trace_bin(img.to_bytes(), header, 8, base=BASE, index=1)
    assert walk.ok and walk.kind == KIND_UNSORTED and walk.label == "unsorted" and walk.sizes == (0x90,) * 3
    assert walk.slot_addr == header + 16


def test_walk_bin_empty_and_header_unreadable():
    img = image()
    header = BASE + 0x60
    circular(img, header, [])
    walk = trace_bin(img.to_bytes(), header, 8, base=BASE)
    assert walk.entries == () and walk.ok and walk.kind == KIND_BIN and walk.label == "bin"
    missing = trace_bin(img.to_bytes(), BASE + 0x2000, 8, base=BASE)
    assert missing.status == STATUS_UNMAPPED and missing.bad_from is None and missing.bad_value == BASE + 0x2000


def test_walk_bin_detects_bk_corruption():
    img = image()
    header = BASE + 0x60
    nodes = [BASE + 0x300, BASE + 0x400]
    circular(img, header, nodes)
    img.put(nodes[1] + 24, 0x4141414141414141)
    walk = trace_bin(img.to_bytes(), header, 8, base=BASE)
    assert walk.entries == tuple(nodes) and walk.status == STATUS_OK and not walk.ok
    assert walk.bk_errors == ((nodes[1], nodes[0], 0x4141414141414141),)
    img.put(nodes[1] + 24, nodes[0])
    img.put(header + 24, nodes[0])  # header bk should point at the last node
    walk = trace_bin(img.to_bytes(), header, 8, base=BASE)
    assert walk.bk_errors == ((header, nodes[1], nodes[0]),)


def test_walk_bin_null_unmapped_cycle_and_limit():
    img = image()
    header = BASE + 0x60
    nodes = [BASE + 0x300, BASE + 0x400]
    circular(img, header, nodes)
    img.put(nodes[1] + 16, 0)
    walk = trace_bin(img.to_bytes(), header, 8, base=BASE)
    assert walk.status == STATUS_NULL and walk.bad_from == nodes[1] and walk.entries == tuple(nodes)
    img.put(nodes[1] + 16, 0xDEAD0000)
    walk = trace_bin(img.to_bytes(), header, 8, base=BASE)
    assert walk.status == STATUS_UNMAPPED and walk.bad_value == 0xDEAD0000
    img.put(nodes[1] + 16, nodes[0])
    walk = trace_bin(img.to_bytes(), header, 8, base=BASE)
    assert walk.status == STATUS_CYCLE and walk.bad_value == nodes[0]
    circular(img, header, nodes)
    walk = trace_bin(img.to_bytes(), header, 8, base=BASE, max_entries=1)
    assert walk.status == STATUS_LIMIT and walk.entries == (nodes[0],)


def test_bin_kind_and_label():
    assert bin_kind(1) == KIND_UNSORTED and bin_kind(2) == KIND_SMALLBIN and bin_kind(63) == KIND_SMALLBIN
    assert bin_kind(64) == KIND_LARGEBIN and bin_kind(127) == KIND_LARGEBIN
    for bad in (0, 128):
        with pytest.raises(ParseError):
            bin_kind(bad)
    assert bin_label(KIND_TCACHE, 3) == "tcache[3]" and bin_label(KIND_UNSORTED, 1) == "unsorted"
    assert bin_label(KIND_BIN, None) == "bin"


def tcache_image(version=(2, 35), ptrsize=8, endian="little", protect=True, base=BASE):
    params = HeapParams(ptrsize=ptrsize, endian=endian, glibc_version=version)
    img = image(0x2000, ptrsize, endian, base)
    p = ptrsize
    tcache = base + 2 * p
    img.chunk(base, params.tcache_chunk_size())
    width = params.tcache_counts_size
    entries_offset = params.tcache_entries_offset()
    lists = {0: [base + 0x400, base + 0x400 + params.minsize, base + 0x400 + 2 * params.minsize],
             5: [base + 0x800], 63: []}
    for index, chunks in lists.items():
        img.put(tcache + index * width, len(chunks), width)
        mems = [chunk + 2 * p for chunk in chunks]
        img.put(tcache + entries_offset + index * p, mems[0] if mems else 0)
        for position, mem in enumerate(mems):
            img.chunk(mem - 2 * p, params.tidx2csize(index))
            nxt = mems[position + 1] if position + 1 < len(mems) else 0
            img.put(mem, protect_ptr(mem, nxt, ptrsize=p) if protect else nxt)
    return img, tcache, lists, params


@pytest.mark.parametrize("version, protect", [((2, 35), True), ((2, 31), False), ((2, 27), False)])
def test_walk_tcache_known_chains(version, protect):
    img, tcache, lists, params = tcache_image(version, protect=protect)
    result = walk_tcache(img.to_bytes(), tcache, 8, base=BASE, glibc_version=version)
    assert len(result) == 64
    assert result[0] == [chunk + 16 for chunk in lists[0]] and result[5] == [lists[5][0] + 16]
    assert all(entries == [] for index, entries in enumerate(result) if index not in (0, 5))
    traced = trace_tcache(img.to_bytes(), tcache, 8, base=BASE, glibc_version=version)
    assert traced.safe_linking is protect
    assert traced.state.counts[0] == 3 and traced.state.counts_size == params.tcache_counts_size
    first = traced.bins[0]
    assert first.kind == KIND_TCACHE and first.expected_count == 3 and first.ok
    assert first.chunk_addrs == tuple(lists[0]) and first.chunk_of(first.entries[0]) == lists[0][0]
    assert first.sizes == (0x20, 0x20, 0x20) and traced.bins[5].sizes == (0x70,)
    assert first.slot_addr == tcache + params.tcache_entries_offset()


def test_walk_tcache_32bit_big_endian():
    base32 = 0x5655A000
    img, tcache, lists, params = tcache_image((2, 35), ptrsize=4, endian="big", base=base32)
    result = walk_tcache(img.to_bytes(), tcache, 4, base=base32, endian="big")
    assert result[0] == [chunk + 8 for chunk in lists[0]]
    traced = trace_tcache(img.to_bytes(), tcache, 4, base=base32, endian="big")
    assert traced.safe_linking and traced.bins[0].sizes == (0x10, 0x10, 0x10)


def test_tcache_mode_falls_back_to_version_when_empty():
    img = image(0x1000)
    img.chunk(BASE, 0x290)
    assert trace_tcache(img.to_bytes(), BASE + 16, 8, base=BASE).safe_linking is True
    assert trace_tcache(img.to_bytes(), BASE + 16, 8, base=BASE, glibc_version=(2, 31)).safe_linking is False
    assert trace_tcache(img.to_bytes(), BASE + 16, 8, base=BASE, safe_linking=False).safe_linking is False


def test_tcache_parse_encode_round_trip():
    for version, ptrsize, endian in (((2, 35), 8, "little"), ((2, 29), 8, "big"), ((2, 30), 4, "little"),
                                     ((2, 26), 4, "big")):
        params = HeapParams(ptrsize=ptrsize, glibc_version=version)
        width = params.tcache_counts_size
        state = TcacheState(addr=0x1000, counts=[(i * 7) % (1 << (8 * width)) for i in range(64)],
                            entries=[0x1000 + 0x40 * i for i in range(64)], counts_size=width, ptrsize=ptrsize)
        blob = encode_tcache(state, endian=endian)
        assert len(blob) == params.tcache_struct_size() == state.size
        parsed = parse_tcache(blob, 0x1000, ptrsize, base=0x1000, endian=endian, glibc_version=version)
        assert parsed == state
        assert encode_tcache(parsed, endian=endian) == blob
        assert parsed.slot_addr(1) == 0x1000 + state.entries_offset + ptrsize


def test_tcache_custom_layout_and_errors():
    state = TcacheState(addr=0, counts=[1, 2, 3], entries=[0x10, 0x20, 0x30], counts_size=2, ptrsize=8)
    blob = encode_tcache(state)
    assert parse_tcache(blob, 0, 8, tcache_bins=3) == state
    assert parse_tcache(blob[:len(blob)], 0, 8, tcache_bins=3, counts_size=2).entries == [0x10, 0x20, 0x30]
    with pytest.raises(ParseError, match="truncated tcache"):
        parse_tcache(blob[:-1], 0, 8, tcache_bins=3)
    for kwargs in ({"tcache_bins": 0}, {"tcache_bins": 1025}, {"counts_size": 3}, {"glibc_version": "x"}):
        with pytest.raises(ParseError):
            parse_tcache(blob, 0, 8, **kwargs)
    with pytest.raises(ParseError):
        parse_tcache(blob, 1 << 32, 4)
    for bad in (
        TcacheState(addr=0, counts=[1 << 16], entries=[0], counts_size=2, ptrsize=8),
        TcacheState(addr=0, counts=[1, 2], entries=[0], counts_size=2, ptrsize=8),
        TcacheState(addr=0, counts=[], entries=[], counts_size=2, ptrsize=8),
        TcacheState(addr=0, counts=[0], entries=[1 << 32], counts_size=2, ptrsize=4),
        TcacheState(addr=0, counts=[0], entries=[0], counts_size=3, ptrsize=8),
        TcacheState(addr=0, counts=[0], entries=[0], counts_size=2, ptrsize=6),
    ):
        with pytest.raises(ParseError):
            encode_tcache(bad)
    with pytest.raises(ParseError):
        encode_tcache(state, endian="x")
    with pytest.raises(ParseError):
        encode_tcache("state")  # type: ignore[arg-type]
    with pytest.raises(ParseError):
        state.slot_addr(3)


def test_tcache_count_and_cycle_reporting():
    img, tcache, lists, params = tcache_image()
    first, second = (chunk + 16 for chunk in lists[0][:2])
    img.put(second, protect_ptr(second, first))  # tcache dup: second -> first again
    traced = trace_tcache(img.to_bytes(), tcache, 8, base=BASE)
    assert traced.bins[0].status == STATUS_CYCLE and traced.bins[0].entries == (first, second)


def test_infer_safe_linking_votes():
    img = image()
    fastbin_list(img, [A, B], protect=True)
    fastbin_list(img, [C], protect=False)
    reader = ByteReader(Memory.from_bytes(img.to_bytes(), BASE), 8)
    params = HeapParams()
    assert infer_safe_linking(reader, params, [(A, 16, 0)]) is True
    assert infer_safe_linking(reader, params, [(C, 16, 0)]) is False  # NULL fd: unprotected
    assert infer_safe_linking(reader, params, [(A, 16, 0), (C, 16, 0)]) is None  # tie
    assert infer_safe_linking(reader, params, []) is None
    assert infer_safe_linking(reader, params, [(0, 16, 0), (0x9999000, 16, 0)]) is None
    img.put(A + 16, 0x4141414141414141)  # neither raw nor protected plausible
    reader = ByteReader(Memory.from_bytes(img.to_bytes(), BASE), 8)
    assert infer_safe_linking(reader, params, [(A, 16, 0)]) is None


def test_trace_argument_validation():
    data = b"\x00" * 64
    with pytest.raises(ParseError):
        trace_fastbin(data, 1 << 32, 4)
    with pytest.raises(ParseError):
        trace_fastbin(data, 0, 8, max_entries=0)
    with pytest.raises(ParseError):
        trace_fastbin(data, 0, 8, index=64)
    with pytest.raises(ParseError):
        trace_fastbin(data, 0, 8, safe_linking="yes")  # type: ignore[arg-type]
    with pytest.raises(ParseError):
        trace_bin(data, 0, 8, index=0)
    with pytest.raises(ParseError):
        trace_bin(data, -1, 8)
    with pytest.raises(ParseError):
        trace_tcache(data, 0, 8, max_entries=-5)
    with pytest.raises(ParseError):
        trace_tcache(data, 0, 8, safe_linking=1)  # type: ignore[arg-type]
    with pytest.raises(ParseError):
        walk_fastbin(data, 0, 8, malloc_alignment=7)


def test_binwalk_defaults():
    walk = BinWalk(kind=KIND_FASTBIN, label="fastbin[1]", index=1, head=0, entries=(), sizes=(), status=STATUS_OK)
    assert walk.ok and walk.chunk_addrs == () and walk.chunk_of(0x40) == 0x40


def test_tcache_entries_near_address_zero_never_give_negative_chunks():
    entry = BinWalk(kind=KIND_TCACHE, label="tcache[0]", index=0, head=8, entries=(8, 0x30), sizes=(None, None),
                    status=STATUS_OK, entry_offset=16)
    assert entry.chunk_addrs == (8, 0x20) and entry.chunk_of(8) == 8
    # a base-0 snapshot whose one-bin tcache at 0x100 points at offset 8, 8 bytes before any chunk could start
    data = bytearray(0x200)
    data[0x108:0x110] = (8).to_bytes(8, "little")
    report = analyze_heap(bytes(data), tcache_addr=0x100, options=AnalysisOptions(tcache_bins=1))
    assert report.bins[0].entries == (8,) and report.bins[0].chunk_addrs == (8,)
    assert report.issues and all(issue.addr >= 0 for issue in report.issues)


def test_standard_heap_lists_via_public_walkers():
    scenario = standard_heap()
    memory = scenario.memory()
    arena = scenario.arena
    assert walk_fastbin(memory, arena.fastbins[0], 8) == [scenario["fast"]]
    assert walk_bin(memory, arena.unsorted_header, 8) == [scenario["unsorted"]]
    large_index = next(iter(scenario.large_bins))
    assert walk_bin(memory, arena.bin_header(large_index), 8) == scenario.large_bins[large_index]
    tcache = walk_tcache(memory, scenario.tcache_addr, 8)
    assert tcache[0] == [scenario["t1"] + 16, scenario["t2"] + 16]
