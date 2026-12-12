"""The exception types of the core."""

from __future__ import annotations

import pytest

from heap_lens.core import errors
from heap_lens.core.errors import AnalysisCancelled, HeapLensError, ParseError


def test_exception_hierarchy():
    assert issubclass(HeapLensError, Exception)
    assert issubclass(ParseError, HeapLensError) and issubclass(ParseError, ValueError)
    assert issubclass(AnalysisCancelled, HeapLensError)
    assert not issubclass(AnalysisCancelled, ParseError) and not issubclass(AnalysisCancelled, ValueError)
    assert set(errors.__all__) == {"AnalysisCancelled", "HeapLensError", "ParseError"}


def test_callers_can_catch_them_by_their_bases():
    with pytest.raises(ValueError, match="truncated"):
        raise ParseError("truncated chunk header")
    with pytest.raises(HeapLensError):
        raise AnalysisCancelled("cancelled during: walking the chunks")
