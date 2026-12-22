"""Opt-in: analyse real heap dumps from a local directory (``HEAP_LENS_SAMPLES``; skipped by default).

No dump is distributed with Heap Lens.  Each sample is ``<name>.bin`` (the
raw bytes of the heap memory, optionally with the arena and ``mp_``) beside
``<name>.json``::

    {"heap_start": 1431655766016, "ptrsize": 8, "base": 1431655766016, "endian": "little",
     "glibc": "2.35", "main_arena": 140737352146048, "mp_": 140737352142848, "healthy": true}

``heap_start`` and ``ptrsize`` are required; ``base`` (where the bytes are
mapped) defaults to ``heap_start``.  Only what can be decided without labels
is asserted: the analysis ends without an exception other than
``ParseError`` or ``AnalysisCancelled``, and its output is bounded.  A dump
whose sidecar says ``"healthy": true`` must also report no error-severity
issue.
"""

from __future__ import annotations

import json
import os

import pytest

from heap_lens.core.analysis import AnalysisOptions, analyze_heap
from heap_lens.core.errors import AnalysisCancelled, ParseError
from heap_lens.core.memory import Memory
from heap_lens.core.params import parse_glibc_version
from heap_lens.core.report import format_report, report_to_dict

SAMPLES = os.environ.get("HEAP_LENS_SAMPLES", "")
MARKDOWN_LIMIT = 64 << 20
"""Characters a rendered report may have (format_report shows at most 2000 chunks and 16 entries per list)."""


def _samples():
    if not SAMPLES:
        return [pytest.param(None, marks=pytest.mark.skip(reason="set HEAP_LENS_SAMPLES to a directory of dumps"))]
    names = sorted(name[:-5] for name in os.listdir(SAMPLES)
                   if name.endswith(".json") and os.path.isfile(os.path.join(SAMPLES, name[:-5] + ".bin")))
    if not names:
        return [pytest.param(None, marks=pytest.mark.skip(reason=f"no <name>.json + <name>.bin pairs in {SAMPLES}"))]
    return names


def _optional(sidecar, key):
    value = sidecar.get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


@pytest.mark.parametrize("name", _samples())
def test_real_sample(name):
    with open(os.path.join(SAMPLES, name + ".json"), encoding="utf-8") as handle:
        sidecar = json.load(handle)
    with open(os.path.join(SAMPLES, name + ".bin"), "rb") as handle:
        data = handle.read()
    heap_start = sidecar["heap_start"]
    base = _optional(sidecar, "base")
    glibc = sidecar.get("glibc")
    options = AnalysisOptions(ptrsize=sidecar["ptrsize"], endian=sidecar.get("endian", "little"),
                              **({"glibc_version": parse_glibc_version(glibc), "trust_version": True}
                                 if glibc else {}))
    memory = Memory([(heap_start if base is None else base, data)])
    try:
        report = analyze_heap(memory, heap_start, options=options, main_arena=_optional(sidecar, "main_arena"),
                              arena_addr=_optional(sidecar, "main_arena"), mp_addr=_optional(sidecar, "mp_"))
    except (ParseError, AnalysisCancelled) as exc:
        if sidecar.get("healthy") is True:
            pytest.fail(f"{name}: a healthy dump was rejected: {exc}")
        return
    assert len(report.chunks) <= options.max_chunks
    assert len(format_report(report)) <= MARKDOWN_LIMIT
    json.dumps(report_to_dict(report))
    if sidecar.get("healthy") is True:
        errors = [issue for issue in report.issues if issue.severity == "error"]
        assert errors == [], f"{name}: {len(errors)} error-severity issue(s), first: {errors[0]}"
