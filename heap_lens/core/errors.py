"""Exception types raised by the Heap Lens core."""

from __future__ import annotations

__all__ = ("AnalysisCancelled", "HeapLensError", "ParseError")


class HeapLensError(Exception):
    """Base class of every exception Heap Lens raises on purpose."""


class ParseError(HeapLensError, ValueError):
    """Input bytes or parameters cannot be interpreted.

    Raised for truncated or malformed heap images and for out-of-range
    arguments.  The core never lets ``IndexError``, ``struct.error``,
    ``RecursionError`` or ``MemoryError`` escape because of malformed input;
    such conditions are reported with this exception instead.
    """


class AnalysisCancelled(HeapLensError):
    """The progress callback asked to stop (for example the user pressed Cancel)."""
