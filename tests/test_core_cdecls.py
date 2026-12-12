"""C declarations of the glibc heap structures: tcache array names, malloc_par field types and offsets."""

from __future__ import annotations

import pytest

from heap_lens.core.cdecls import STRUCT_NAMES, c_declarations, struct_fields
from heap_lens.core.errors import ParseError
from heap_lens.core.mallocpar import malloc_par_layout
from heap_lens.core.params import HeapParams

INT_FIELDS = {"thp_mode", "hp_flags", "n_mmaps", "n_mmaps_max", "max_n_mmaps", "no_dyn_threshold"}


def test_num_slots_of_a_glibc_2_42_tcache():
    params = HeapParams(glibc_version=(2, 42))
    source = c_declarations(params, tcache_bins=76, slots=True, names=("tcache_perthread_struct",))
    assert "uint16_t num_slots[76];" in source and "struct tcache_entry* entries[76];" in source
    assert "uint16_t num_slots[76];" in c_declarations(params)  # the version's default
    patched = c_declarations(params, tcache_bins=64, counts_size=2, names=("tcache_perthread_struct",))
    assert "uint16_t counts[64];" in patched  # a patched build: no num_slots semantics assumed
    assert "uint16_t counts[76];" in c_declarations(params, tcache_bins=76, slots=False)
    assert "uint8_t counts[64];" in c_declarations(HeapParams(glibc_version=(2, 27)))


def test_malloc_par_size_fields_are_unsigned_on_32_bit_targets():
    source = c_declarations(HeapParams(ptrsize=4, glibc_version=(2, 35)), names=("malloc_par",))
    assert "uint32_t trim_threshold;" in source and "uint32_t mmap_threshold;" in source
    assert "uint32_t mmapped_mem;" in source and "int32_t n_mmaps;" in source and "int32_t hp_flags;" in source
    wide = c_declarations(HeapParams(glibc_version=(2, 43)), names=("malloc_par",))
    assert "uint64_t trim_threshold;" in wide and "int32_t thp_mode;" in wide and "uint8_t* sbrk_base;" in wide


@pytest.mark.parametrize("params", [HeapParams(ptrsize=4, glibc_version=(2, 35)), HeapParams(glibc_version=(2, 43)),
                                    HeapParams(glibc_version=(2, 23)), HeapParams(ptrsize=4, glibc_version=(2, 44))])
def test_malloc_par_fields_follow_the_layout(params):
    fields, size = struct_fields(params)["malloc_par"]
    layout, expected_size = malloc_par_layout(params)
    assert size == expected_size
    assert {name: offset for offset, _, name, _ in fields} == {name: offset for name, (offset, _) in layout.items()}
    for _, ctype, name, _ in fields:
        if name == "sbrk_base":
            assert ctype == "uint8_t*"
        elif name in INT_FIELDS:
            assert ctype == "int32_t" and layout[name][1] == 4
        else:
            assert ctype == f"uint{8 * params.ptrsize}_t" and layout[name][1] == params.ptrsize


def test_every_structure_is_declared_once():
    source = c_declarations(HeapParams())
    for name in STRUCT_NAMES:
        assert source.count(f"struct {name};") == 1 and source.count(f"struct {name}\n{{") == 1


def test_invalid_options():
    for kwargs in ({"tcache_bins": 0}, {"tcache_bins": 5000}, {"counts_size": 3}):
        with pytest.raises(ParseError):
            struct_fields(HeapParams(), **kwargs)
    with pytest.raises(ParseError, match="unknown structure"):
        c_declarations(HeapParams(), names=("malloc_chunk", "struct_x"))
