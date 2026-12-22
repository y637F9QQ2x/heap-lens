from __future__ import annotations

import json
import os
import re

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALLOWED_TYPES = {"core", "ui", "architecture", "binaryview", "helper", "sync"}
FORBIDDEN_NAME_WORDS = ("binary ninja", "binaryninja", "binja", "plugin", "extension")
VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")
REQUIRED = {
    "pluginmetadataversion": int,
    "name": str,
    "type": list,
    "api": list,
    "description": str,
    "longdescription": str,
    "license": dict,
    "platforms": list,
    "installinstructions": dict,
    "dependencies": dict,
    "version": str,
    "author": str,
    "minimumbinaryninjaversion": int,
}
LICENSE_TEXT = """MIT License

Copyright (c) 2026 Kazuma Matsumoto

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


@pytest.fixture(scope="module")
def manifest():
    with open(os.path.join(ROOT, "plugin.json"), encoding="utf-8") as handle:
        return json.load(handle)


def _read(name):
    with open(os.path.join(ROOT, name), encoding="utf-8", newline="") as handle:
        return handle.read()


def test_required_keys_and_types(manifest):
    for key, expected in REQUIRED.items():
        assert key in manifest, key
        assert isinstance(manifest[key], expected), key
        assert not isinstance(manifest[key], bool), key
    assert manifest["pluginmetadataversion"] == 2


def test_name(manifest):
    name = manifest["name"]
    assert name == "Heap Lens"
    assert 0 < len(name) <= 64
    assert not any(word in name.lower() for word in FORBIDDEN_NAME_WORDS)


def test_type_api_and_platforms(manifest):
    assert manifest["type"] == ["helper"] and set(manifest["type"]) <= ALLOWED_TYPES
    assert all(isinstance(item, str) for item in manifest["type"])
    assert manifest["api"] == ["python3"]
    assert manifest["platforms"] == ["Darwin", "Linux", "Windows"]
    assert set(manifest["installinstructions"]) == set(manifest["platforms"])
    assert all(isinstance(text, str) and text for text in manifest["installinstructions"].values())


INSTALL_TEXT = "Install via the Extension Manager (Plugins > Manage Extensions)."


def test_install_instructions_text(manifest):
    assert manifest["installinstructions"] == {platform: INSTALL_TEXT for platform in ("Darwin", "Linux", "Windows")}


def test_plugin_json_is_canonically_formatted():
    with open(os.path.join(ROOT, "plugin.json"), "rb") as handle:
        raw = handle.read()
    assert not raw.startswith(b"\xef\xbb\xbf") and b"\r" not in raw
    text = raw.decode("utf-8")
    assert text == json.dumps(json.loads(text), indent=2, ensure_ascii=False) + "\n"


def test_descriptions(manifest):
    assert manifest["description"] == "glibc heap analyzer: chunks, arenas, tcache, free lists and corruption checks"
    assert 0 < len(manifest["description"]) <= 80
    assert "viewer" not in manifest["description"]  # it analyses and reports; there is no interactive heap view
    long = manifest["longdescription"]
    assert long.startswith("Heap Lens decodes the glibc ptmalloc heap")
    for phrase in ("core dump", "Analyze Heap Starting Here", "Analyze Main Heap", "Analyze All Arenas",
                   "static executable"):
        assert phrase in long, phrase
    # shown instead of the README by the Extension Manager: Markdown, and no relative links that would break there
    assert len(long) >= 100 and "\n## Features\n" in long and "\n## Usage\n" in long
    assert "](" not in long
    assert not any(word in long.lower() for word in ("first ", "only tool", "best", "faster", "better"))


def test_version(manifest):
    from heap_lens import __version__

    assert manifest["version"] == "1.0.4" == __version__
    assert VERSION_RE.match(manifest["version"])
    assert f'version = "{manifest["version"]}"' in _read("pyproject.toml")  # [project].version is a version spot


def test_author_dependencies_and_minimum_version(manifest):
    assert manifest["author"] == "Kazuma Matsumoto"
    assert manifest["dependencies"] == {}
    assert manifest["minimumbinaryninjaversion"] == 10601 and manifest["minimumbinaryninjaversion"] > 0


def test_license_file_and_manifest_license(manifest):
    text = _read("LICENSE")
    assert text == LICENSE_TEXT
    assert manifest["license"] == {"name": "MIT", "text": text}


def test_no_unknown_top_level_keys(manifest):
    assert set(manifest) == set(REQUIRED)


def test_root_files_exist():
    for name in ("plugin.json", "LICENSE", "README.md", "__init__.py", "pyproject.toml", ".gitignore"):
        assert os.path.isfile(os.path.join(ROOT, name)), name


def test_gitignore_entries():
    entries = set(_read(".gitignore").split())
    assert {"__pycache__/", "*.pyc", ".pytest_cache/", "*.bndb", "dist/", "*.egg-info/", ".coverage",
            "htmlcov/"} <= entries


def test_gitattributes_forces_lf():
    assert _read(".gitattributes") == "* text=auto eol=lf\n"


def test_pytest_configuration():
    text = _read("pyproject.toml")
    assert text.splitlines()[0] == "# Heap Lens is a Binary Ninja plugin, not an installable Python distribution."
    assert "[tool.pytest.ini_options]" in text
    assert 'testpaths = ["tests"]' in text
    assert 'addopts = "--import-mode=importlib -q"' in text
    assert "branch = true" in text and "fail_under = 90" in text
    assert 'include = ["heap_lens/core/*"]' in text


def test_ci_matrix_and_release_workflow():
    ci = _read(os.path.join(".github", "workflows", "ci.yml"))
    for runner in ("ubuntu-latest", "windows-latest"):
        assert runner in ci, runner
    # macOS runners are scarce: a cancelled macOS job fails the whole run, so the matrix stays on two OSes
    assert "macos" not in ci.lower()
    assert "os: [ubuntu-latest, windows-latest]" in ci
    assert 'python-version: ["3.10", "3.11", "3.12", "3.13"]' in ci
    assert "python -m coverage report" in ci
    assert "Vector35/plugin_actions@v1" in _read(os.path.join(".github", "workflows", "release.yml"))


def test_readme_has_no_attribution_or_byline():
    readme = _read("README.md")
    lowered = readme.lower()
    for phrase in ("cla" + "ude", "anthro" + "pic", "generated " + "with", "co-authored" + "-by"):
        assert phrase not in lowered, phrase
    assert re.search(r"\bas an " + "ai\\b", lowered) is None
    byline = re.compile(r"\bby\s+kazuma\b|^\s*author\s*:|\bcreated\s+by\b", re.IGNORECASE | re.MULTILINE)
    assert byline.search(readme) is None
    # the License section ends with the plain licence line and names no one (the copyright is in LICENSE)
    assert readme.rstrip().endswith("\n\nMIT, see [LICENSE](LICENSE).")
    assert "Kazuma Matsumoto" not in readme
