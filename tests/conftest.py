"""Test bootstrap.

The fake ``binaryninja`` package must be importable before anything imports
the plugin, so any already imported real ``binaryninja`` modules are dropped
and the fake's directory is put at the front of ``sys.path`` here, at
conftest import time.  The repository root (which holds the plugin package)
and this directory (for helper modules) follow.
"""

from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FAKE_BN = os.path.join(HERE, "fake_binaryninja")

for _name in [module for module in sys.modules if module == "binaryninja" or module.startswith("binaryninja.")]:
    del sys.modules[_name]
for _path in (HERE, ROOT, FAKE_BN):
    if _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)

import binaryninja  # noqa: E402  (must resolve to the fake package)
import pytest  # noqa: E402

assert os.path.dirname(os.path.dirname(os.path.abspath(binaryninja.__file__))) == FAKE_BN, (
    "tests must run against the fake binaryninja package"
)


@pytest.fixture(autouse=True)
def _fresh_fake_binaryninja():
    """Reset everything the fake Binary Ninja records around every test."""
    binaryninja._reset()
    yield
    binaryninja._reset()


@pytest.fixture
def bn():
    return binaryninja


@pytest.fixture
def settings_registered():
    """Register the plugin's settings in the fake settings store."""
    from heap_lens import plugin

    plugin._register_settings()
    return binaryninja.Settings()
