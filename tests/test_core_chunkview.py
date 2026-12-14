from __future__ import annotations

import re

import pytest

from heap_lens.core.cdecls import STRUCT_NAMES, c_declarations, struct_fields
from heap_lens.core.chunk import encode_chunk_header
from heap_lens.core.chunkview import header_problems, inspect_chunk
from heap_lens.core.errors import ParseError
from heap_lens.core.memory import ByteReader, Memory
from heap_lens.core.params import HeapParams
from heap_lens.core.report import format_chunk_view

from synthetic_heap import standard_heap

X64 = HeapParams()


def reader_for(scenario):
    return ByteReader(scenario.memory(), scenario.params.ptrsize, scenario.params.endian)


def test_inspect_free_and_used_chunks():
    scenario = standard_heap()
    reader = reader_for(scenario)
    unsorted = inspect_chunk(reader, X64, scenario["unsorted"])
    assert unsorted.free is True and unsorted.fd == scenario.arena.unsorted_header
    assert unsorted.bk == scenario.arena.unsorted_header and unsorted.warnings == () and unsorted.suggestion is None
    assert ("smallbin[9]", "0x90") in unsorted.bins and ("tcache[7]", "0x90") in unsorted.bins
    used = inspect_chunk(reader, X64, scenario["used1"])
    assert used.free is False and used.next_chunk.addr == scenario["unsorted"]
    assert used.fd_nextsize is None and used.munmap_ok is None
    tcache = inspect_chunk(reader, X64, scenario["t1"])
    assert tcache.fd_revealed == scenario["t2"] + 16  # the safe-linked next pointer, revealed
    assert ("fastbin[0]", "0x20") in tcache.bins
    large = inspect_chunk(reader, X64, scenario["large1"])
    assert large.fd_nextsize is not None and large.bk_nextsize is not None
    assert any(label.startswith("largebin[") and "-" in sizes for label, sizes in large.bins)


def test_user_pointer_mode_and_suggestion():
    scenario = standard_heap()
    reader = reader_for(scenario)
    mem = scenario["used1"] + 16
    view = inspect_chunk(reader, X64, mem, user_pointer=True)
    assert view.chunk.addr == scenario["used1"] and view.as_user_pointer and view.requested == mem
    wrong = inspect_chunk(reader, X64, mem)  # the user pointer taken as a header: implausible
    assert wrong.warnings and wrong.suggestion and f"{scenario['used1']:#x}" in wrong.suggestion
    text = format_chunk_view(wrong, X64)
    assert "**Warnings:**" in text and "**Hint:**" in text and "Show Chunk for User Pointer Here" in text
    with pytest.raises(ParseError, match="below address 0"):
        inspect_chunk(reader, X64, 8, user_pointer=True)
    with pytest.raises(ParseError, match="truncated chunk header"):
        inspect_chunk(reader, X64, 0x10)


def test_header_problems():
    params = HeapParams()
    blob = (encode_chunk_header(0, 0x10, 1) + encode_chunk_header(0, 0x28, 1) + bytes(0x30)
            + encode_chunk_header(0, 0x40, 1) + bytes(0x30))
    reader = ByteReader(Memory.from_bytes(blob, 0x1000))
    assert "below MINSIZE" in header_problems(reader, params, 0x1000)[0]
    assert "not a multiple" in header_problems(reader, params, 0x1010)[0]
    assert "next chunk header" in header_problems(reader, params, 0x1050)[0]
    assert "not readable" in header_problems(reader, params, 0x9000)[0]
    assert "aligned" in header_problems(reader, params, 0x1018)[-1]


def test_mmapped_chunks_and_munmap_alignment():
    page = 0x7FFFF7000000
    good = encode_chunk_header(0, 0x2000, ("IS_MMAPPED",)) + bytes(0x10)
    view = inspect_chunk(ByteReader(Memory.from_bytes(good, page)), X64, page + 16, user_pointer=True)
    assert view.chunk.is_mmapped and view.munmap_ok and view.warnings == () and view.free is None
    text = format_chunk_view(view, X64, links=True)
    assert "aligned as munmap_chunk() requires" in text and "binaryninja://?expr=" in text
    bad = encode_chunk_header(0x10, 0x2000, ("IS_MMAPPED",)) + bytes(0x10)
    view = inspect_chunk(ByteReader(Memory.from_bytes(bad, page)), X64, page, page_size=0x1000)
    assert view.munmap_ok is False and "munmap_chunk(): invalid pointer" in view.warnings[-1]
    assert "NOT aligned" in format_chunk_view(view, X64)


def test_munmap_requires_a_power_of_two_user_pointer_page_offset():
    # Mapping page aligned (base page + 0, length 0x2000) but mem & 0xfff = 0x30: glibc aborts.
    page = 0x7FFFF7000000
    fake = bytes(0x20) + encode_chunk_header(0x20, 0x1FE0, ("IS_MMAPPED",)) + bytes(0x10)
    view = inspect_chunk(ByteReader(Memory.from_bytes(fake, page)), X64, page + 0x20, page_size=0x1000)
    assert view.mmap_base == page and view.mmap_size == 0x2000
    assert view.munmap_ok is False and "power of two" in view.warnings[-1]
    assert "NOT aligned" in format_chunk_view(view, X64)


def test_key_comparison_and_rendering():
    scenario = standard_heap(HeapParams(glibc_version=(2, 31)))
    reader = reader_for(scenario)
    params = scenario.params
    match = inspect_chunk(reader, params, scenario["t1"], tcache_key=scenario.tcache_addr)
    assert match.key_matches is True and match.fd_revealed is None  # 2.31: no safe-linking
    other = inspect_chunk(reader, params, scenario["t1"], tcache_key=0x1234)
    assert other.key_matches is False
    text = format_chunk_view(other, params)
    assert "differs from the tcache key" in text and "| state |" in text
    assert "bins for this size" in text
    unknown_next = Memory.from_bytes(encode_chunk_header(0, 0x40, 1) + bytes(0x10), 0x1000)
    lonely = inspect_chunk(ByteReader(unknown_next), X64, 0x1000)
    assert lonely.free is None and "next chunk header is not readable" in format_chunk_view(lonely, X64)
    pre_tcache = inspect_chunk(reader, HeapParams(glibc_version=(2, 23)), scenario["t1"])
    assert not any(label.startswith("tcache") for label, _ in pre_tcache.bins)
    tiny = Memory.from_bytes(encode_chunk_header(0, 0x0, 1) + bytes(0x20), 0x1000)
    assert inspect_chunk(ByteReader(tiny), X64, 0x1000).bins == ()


# --- C declarations ----------------------------------------------------------------


def _offsets(source, struct):
    """Offsets of the fields of ``struct`` in generated C source (pads included)."""
    body = source.split(f"struct {struct}\n{{\n", 1)[1].split("};", 1)[0]
    widths = {"uint8_t": 1, "uint16_t": 2, "uint32_t": 4, "uint64_t": 8, "int32_t": 4}
    offset, found = 0, {}
    for line in body.strip().splitlines():
        match = re.fullmatch(r"\s*(.+?)\s*(\w+)(?:\[(\d+)\])?;", line)
        ctype, name, count = match.group(1), match.group(2), int(match.group(3) or 1)
        width = 8 if ctype.endswith("*") else widths[ctype]
        found[name] = offset
        offset += width * count
    return found, offset


@pytest.mark.parametrize("params", [HeapParams(), HeapParams(glibc_version=(2, 23)), HeapParams(glibc_version=(2, 43)),
                                    HeapParams(glibc_version=(2, 42)), HeapParams(glibc_version=(2, 27))])
def test_generated_structs_have_glibc_offsets(params):
    source = c_declarations(params)
    for name in STRUCT_NAMES:
        assert f"struct {name};" in source and f"struct {name}\n{{" in source
    state, size = _offsets(source, "malloc_state")
    fields = struct_fields(params)
    assert size == fields["malloc_state"][1]
    unsorted = state["bins"] - 2 * params.ptrsize
    known = {(2, 23): 0x58, (2, 27): 0x60, (2, 35): 0x60, (2, 42): 0x60, (2, 43): 0x08}
    assert unsorted == known[params.glibc_version]  # the well-known main_arena+0x58 / +0x60 / +0x8
    assert ("fastbinsY" in state) == params.has_fastbins
    assert ("have_fastchunks" in state) == params.has_have_fastchunks
    tcache, tsize = _offsets(source, "tcache_perthread_struct")
    if params.has_tcache:
        counts = "num_slots" if params.tcache_uses_slots else "counts"
        assert tcache[counts] == 0 and tcache["entries"] == params.tcache_entries_offset()
        assert params.request2size(tsize) == params.tcache_chunk_size()
    info, isize = _offsets(source, "heap_info")
    assert isize == params.heap_info_size and ("pagesize" in info) == params.heap_info_has_pagesize
    par, _ = _offsets(source, "malloc_par")
    from heap_lens.core.mallocpar import malloc_par_layout
    assert par["sbrk_base"] == malloc_par_layout(params)[0]["sbrk_base"][0]


def test_cdecls_options_and_errors():
    source = c_declarations(HeapParams(glibc_version=(2, 42)), tcache_bins=64, counts_size=2,
                            names=("tcache_perthread_struct",))
    assert "uint16_t counts[64];" in source and "struct malloc_state\n{" not in source
    i386 = c_declarations(HeapParams(ptrsize=4, malloc_alignment=16), names=("malloc_chunk",))
    assert "uint32_t mchunk_size;" in i386
    with pytest.raises(ParseError, match="unknown structure"):
        c_declarations(X64, names=("struct_x",))
    from heap_lens.core import cdecls
    with pytest.raises(ParseError, match="overlapping"):
        cdecls._struct("x", [(0, "uint64_t", "a", 0), (4, "uint32_t", "b", 0)], 8, 8)


def test_inspect_chunk_validates_the_page_size():
    scenario = standard_heap()
    with pytest.raises(ParseError):
        inspect_chunk(reader_for(scenario), X64, scenario["used1"], page_size=1000)


# --- mmapped chunks of glibc 2.43+ (mmap_set_chunk) and the layout row --------------------------

G243 = HeapParams(glibc_version=(2, 43))


def _mmapped(prev_size, size, base=0x7FFFF7000000):
    """An mmapped chunk header at ``base + offset`` (offset = prev_size without MMAP_HP)."""
    offset = prev_size & ~1
    blob = bytes(offset) + encode_chunk_header(prev_size, size, ("IS_MMAPPED",)) + bytes(0x20)
    return ByteReader(Memory.from_bytes(blob, base)), base + offset


def test_mmapped_chunk_of_glibc_2_43_is_valid():
    reader, chunk = _mmapped(0, 0x2000 - 0x10)  # what mmap_set_chunk builds for a two-page mapping
    view = inspect_chunk(reader, G243, chunk + 16, user_pointer=True)
    assert view.munmap_ok is True and view.warnings == () and view.mmap_huge_page is False
    assert (view.mmap_base, view.mmap_size) == (chunk, 0x2000)
    assert view.usable_size == 0x2000 - 0x10 - 8  # memsize(): the trailing header's prev_size is borrowed
    assert view.bins == ()  # free() unmaps mmapped chunks; no bin ever holds one
    text = format_chunk_view(view, G243)
    assert "aligned as munmap_chunk() requires" in text and "+ size + CHUNK_HDR_SZ" in text
    assert "none: free() returns an mmapped chunk" in text and "glibc 2.43" in text
    # the same bytes read with the pre-2.43 formula look broken: that was the false error
    stale = inspect_chunk(reader, HeapParams(glibc_version=(2, 35)), chunk + 16, user_pointer=True)
    assert stale.munmap_ok is False and "munmap_chunk(): invalid pointer" in stale.warnings[-1]
    assert "length prev_size + size" in format_chunk_view(stale, HeapParams(glibc_version=(2, 35)))


def test_mmapped_chunk_of_glibc_2_43_with_huge_pages_and_an_offset():
    reader, chunk = _mmapped(0x10 | 1, 0x2000 - 0x10 - 0x10)  # memalign offset 0x10, MMAP_HP set
    view = inspect_chunk(reader, G243, chunk)
    assert view.munmap_ok is True and view.mmap_huge_page is True and view.mmap_base == chunk - 0x10
    assert "MMAP_HP: huge-page mapping" in format_chunk_view(view, G243)
    old = inspect_chunk(reader, HeapParams(glibc_version=(2, 42)), chunk)
    assert old.mmap_huge_page is False and old.munmap_ok is False  # no MMAP_HP before 2.43: offset 0x11


def test_mmapped_chunk_of_glibc_2_43_that_free_rejects():
    reader, chunk = _mmapped(0, 0x2000)  # a size that already covers the trailing header: not page aligned
    view = inspect_chunk(reader, G243, chunk)
    assert view.munmap_ok is False and f"length {0x2010:#x}" in view.warnings[-1]
    assert "NOT aligned" in format_chunk_view(view, G243)
    below = Memory.from_bytes(encode_chunk_header(0x100000, 0x1000, ("IS_MMAPPED",)) + bytes(0x10), 0x1000)
    view = inspect_chunk(ByteReader(below), G243, 0x1000)  # prev_size points below address 0
    assert view.munmap_ok is False and view.mmap_base < 0 and "start -0x" in view.warnings[-1]


def test_chunk_view_names_its_layout():
    scenario = standard_heap()
    reader = reader_for(scenario)
    view = inspect_chunk(reader, X64, scenario["used1"], layout_source="libc banner at 0x1000")
    text = format_chunk_view(view, X64)
    assert view.layout_source == "libc banner at 0x1000" and view.safe_linking is True
    assert f"| layout | {X64.describe()} (libc banner at 0x1000) |" in text and "| safe-linking | on |" in text
    plain = inspect_chunk(reader, X64, scenario["used1"], safe_linking=False, layout_source=None)
    assert plain.layout_source == "" and "| safe-linking | off |" in format_chunk_view(plain, X64)
    assert f"| layout | {X64.describe()} |" in format_chunk_view(plain, X64)
    tcache = inspect_chunk(reader, G243, scenario["t1"])
    assert "| tcache next, safe-linking revealed |" in format_chunk_view(tcache, G243)  # 2.43: no fastbins
    assert not any(label.startswith("fastbin") for label, _ in tcache.bins)


def test_chunk_view_built_by_hand_still_renders_mmapped_rows():
    from dataclasses import replace

    reader, chunk = _mmapped(0, 0x2000 - 0x10)
    view = replace(inspect_chunk(reader, G243, chunk), mmap_base=None, mmap_size=None)
    assert f"mapping start {chunk:#x}, length 0x2000" in format_chunk_view(view, G243)
