"""Finding the glibc version in raw bytes.

libc's read-only data carries a banner line that starts with ``GNU C
Library``, names the distribution's build in parentheses and ends with
``release version 2.NN.``, and before glibc 2.34 the library file was called ``libc-2.NN.so``, a name
that often appears in core dumps and process listings.  The functions here
only look at bytes; the Binary Ninja adapter finds candidate locations.
"""

from __future__ import annotations

import re
from typing import Optional, Tuple

from .errors import ParseError
from .params import parse_glibc_version

__all__ = ("BANNER_MARKER", "LIBC_PATH_MARKER", "version_from_banner", "version_from_path")

BANNER_MARKER = b"GNU C Library"
LIBC_PATH_MARKER = b"libc-2."

_BANNER_RE = re.compile(rb"GNU C Library[^\n\x00]{0,160}?release version (\d{1,2})\.(\d{1,3})")
_PATH_RE = re.compile(rb"libc-(\d{1,2})\.(\d{1,3})(?:\.\d{1,3})?\.so")


def _version(match: Optional["re.Match[bytes]"]) -> Optional[Tuple[int, int]]:
    if match is None:
        return None
    try:
        return parse_glibc_version((int(match.group(1)), int(match.group(2))))
    except ParseError:
        return None


def version_from_banner(data: bytes) -> Optional[Tuple[int, int]]:
    """Version announced by a ``GNU C Library ... release version 2.NN`` banner in ``data``."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise ParseError(f"expected bytes, not {type(data).__name__}")
    return _version(_BANNER_RE.search(bytes(data)))


def version_from_path(data: bytes) -> Optional[Tuple[int, int]]:
    """Version in a ``libc-2.NN.so`` file name in ``data`` (glibc before 2.34)."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise ParseError(f"expected bytes, not {type(data).__name__}")
    return _version(_PATH_RE.search(bytes(data)))
