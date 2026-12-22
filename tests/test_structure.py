"""Static checks of the repository layout and of the engineering rules (AST based)."""

from __future__ import annotations

import ast
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKAGE_DIR = next(
    entry.name for entry in os.scandir(ROOT) if entry.is_dir() and os.path.isfile(os.path.join(entry.path, "plugin.py"))
)
PACKAGE = os.path.join(ROOT, PACKAGE_DIR)
CORE = os.path.join(PACKAGE, "core")
BN_MODULES = {"bn_adapter.py", "plugin.py"}
FORBIDDEN_MODULES = {
    "subprocess", "socket", "ssl", "urllib", "http", "ftplib", "smtplib", "telnetlib", "xmlrpc", "requests",
    "ctypes", "pickle", "marshal", "shelve", "multiprocessing", "webbrowser", "asyncio", "threading",
}
FORBIDDEN_CALLS = {"eval", "exec", "compile", "__import__", "breakpoint", "input"}
FORBIDDEN_OS_CALLS = {"system", "popen", "startfile", "fork", "forkpty", "remove", "unlink"}
FORBIDDEN_OS_PREFIXES = ("spawn", "exec")


def _forbidden_os_name(name):
    """``os`` functions plugin code must not use: process control and file removal."""
    return name in FORBIDDEN_OS_CALLS or name.startswith(FORBIDDEN_OS_PREFIXES)


def _python_files(base):
    for directory, subdirectories, files in os.walk(base):
        subdirectories[:] = [name for name in subdirectories if name != "__pycache__"]
        for name in sorted(files):
            if name.endswith(".py"):
                yield os.path.join(directory, name)


def _parse(path):
    with open(path, encoding="utf-8") as handle:
        return ast.parse(handle.read(), filename=path)


def _imports(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node, alias.name, 0
        elif isinstance(node, ast.ImportFrom):
            yield node, node.module or "", node.level


PACKAGE_FILES = list(_python_files(PACKAGE))
CORE_FILES = list(_python_files(CORE))
SPEC_MODULES = ("chunk", "arena", "bins", "safe_linking", "checks")


def test_layout():
    for relative in (
        "__init__.py", "plugin.json", "LICENSE", "README.md", "pyproject.toml", ".gitignore",
        f"{PACKAGE_DIR}/__init__.py", f"{PACKAGE_DIR}/core/__init__.py", f"{PACKAGE_DIR}/bn_adapter.py",
        f"{PACKAGE_DIR}/plugin.py", "tests/conftest.py", "tests/fake_binaryninja/binaryninja/__init__.py",
        "tests/test_adapter.py", "tests/test_manifest.py", "tests/test_registration.py",
    ):
        assert os.path.isfile(os.path.join(ROOT, relative)), relative
    for module in SPEC_MODULES + ("memory", "params", "analysis", "report", "errors"):
        assert os.path.isfile(os.path.join(CORE, f"{module}.py")), module
    for module in SPEC_MODULES + ("memory", "params", "analysis", "report", "fuzz"):
        assert os.path.isfile(os.path.join(ROOT, "tests", f"test_core_{module}.py")), module
    core_modules = sorted(os.path.splitext(os.path.basename(path))[0] for path in CORE_FILES)
    for module in core_modules:  # every core module has its own test module
        if module != "__init__":
            assert os.path.isfile(os.path.join(ROOT, "tests", f"test_core_{module}.py")), module


def test_entry_point_contract():
    with open(os.path.join(ROOT, "__init__.py"), encoding="utf-8") as handle:
        text = handle.read()
    tree = ast.parse(text)
    body = [node for node in tree.body if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant))]
    assert len(body) == 1 and isinstance(body[0], ast.Try)
    attempt = body[0]
    imported = attempt.body[0]
    assert isinstance(imported, ast.ImportFrom) and imported.level == 1
    assert imported.module == f"{PACKAGE_DIR}.plugin" and [alias.name for alias in imported.names] == ["register"]
    assert len(attempt.handlers) == 1 and getattr(attempt.handlers[0].type, "id", None) == "ImportError"
    handler = ast.unparse(attempt.handlers[0])
    # silent only when Binary Ninja itself is missing; any other failure is logged and re-raised
    assert "binaryninja" in handler and "log_error" in handler and "raise" in handler


@pytest.mark.parametrize("path", CORE_FILES, ids=os.path.basename)
def test_core_imports_only_the_standard_library(path):
    for _, module, level in _imports(_parse(path)):
        if level:
            continue
        top = module.split(".")[0]
        assert top != "binaryninja", path
        assert top == "__future__" or top in sys.stdlib_module_names, (path, module)


@pytest.mark.parametrize("path", PACKAGE_FILES, ids=os.path.basename)
def test_only_glue_modules_import_binaryninja(path):
    uses_bn = any(module.split(".")[0] == "binaryninja" and not level for _, module, level in _imports(_parse(path)))
    if uses_bn:
        assert os.path.basename(path) in BN_MODULES and os.path.dirname(path) == PACKAGE


@pytest.mark.parametrize("path", PACKAGE_FILES, ids=os.path.basename)
def test_package_imports_are_relative(path):
    for node, module, level in _imports(_parse(path)):
        if level:
            continue
        top = module.split(".")[0]
        assert top != PACKAGE_DIR, f"{path}:{node.lineno} imports the package by name"
        assert top in sys.stdlib_module_names or top in ("__future__", "binaryninja"), (path, module)


@pytest.mark.parametrize("path", PACKAGE_FILES + [os.path.join(ROOT, "__init__.py")], ids=os.path.basename)
def test_no_dynamic_code_execution_network_or_processes(path):
    tree = _parse(path)
    for _, module, level in _imports(tree):
        if not level:
            assert module.split(".")[0] not in FORBIDDEN_MODULES, (path, module)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and not node.level and node.module == "os":
            for alias in node.names:  # "from os import system" would dodge the attribute check below
                assert not _forbidden_os_name(alias.name), (path, node.lineno, alias.name)
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                assert node.func.id not in FORBIDDEN_CALLS, (path, node.lineno)
            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                if node.func.value.id == "os":
                    assert not _forbidden_os_name(node.func.attr), (path, node.lineno)
                if node.func.value.id == "importlib":
                    assert node.func.attr != "import_module", (path, node.lineno)


def test_forbidden_os_names():
    for name in ("system", "popen", "startfile", "fork", "forkpty", "remove", "unlink", "spawnl", "spawnvpe",
                 "execv", "execlpe"):
        assert _forbidden_os_name(name), name
    for name in ("path", "fspath", "getcwd", "environ"):
        assert not _forbidden_os_name(name), name


@pytest.mark.parametrize("path", PACKAGE_FILES, ids=os.path.basename)
def test_future_annotations(path):
    tree = _parse(path)
    body = [node for node in tree.body if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant))]
    if os.path.basename(path) == "__init__.py":
        return
    assert body and isinstance(body[0], ast.ImportFrom) and body[0].module == "__future__", path
    assert any(alias.name == "annotations" for alias in body[0].names), path


@pytest.mark.parametrize("path", PACKAGE_FILES + list(_python_files(os.path.join(ROOT, "tests"))),
                         ids=os.path.basename)
def test_python_310_compatible_constructs(path):
    tree = _parse(path)
    for _, module, level in _imports(tree):
        assert module not in ("tomllib",), path
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in ("typing", "typing_extensions"):
            assert not {alias.name for alias in node.names} & {"Self", "override", "TypeAlias", "LiteralString"}, path
        if isinstance(node, ast.Name):
            assert node.id not in ("ExceptionGroup", "BaseExceptionGroup"), path
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            assert (node.value.id, node.attr) not in {("datetime", "UTC"), ("itertools", "batched"),
                                                      ("typing", "Self"), ("typing", "override")}, path
        for newer in ("TryStar", "TypeAlias", "TypeVar", "ParamSpec", "TypeVarTuple"):
            node_type = getattr(ast, newer, None)
            assert node_type is None or not isinstance(node, node_type), (path, newer)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            assert not getattr(node, "type_params", None), path


_IMMUTABLE_CALLS = {"frozenset", "tuple", "re.compile"}


def _immutable(node):
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.Tuple):
        return all(_immutable(element) for element in node.elts)
    if isinstance(node, (ast.Name, ast.Attribute, ast.Subscript)):
        return True  # aliases of other constants and typing aliases such as Union[...]
    if isinstance(node, (ast.BinOp, ast.UnaryOp)):
        return True  # arithmetic on constants
    if isinstance(node, ast.Call):
        func = node.func
        name = func.id if isinstance(func, ast.Name) else (
            f"{func.value.id}.{func.attr}" if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name)
            else "")
        return name in _IMMUTABLE_CALLS
    return False


@pytest.mark.parametrize("path", CORE_FILES, ids=os.path.basename)
def test_core_has_no_mutable_module_state(path):
    tree = _parse(path)
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            assert _immutable(node.value), f"{path}:{node.lineno} binds a mutable module-level value"
        assert not isinstance(node, ast.Global), path
    for node in ast.walk(tree):
        assert not isinstance(node, ast.Global), f"{path}:{node.lineno} uses global"


def test_core_does_not_recurse():
    """Walkers must be iterative: no function in the core calls itself."""
    for path in CORE_FILES:
        for node in ast.walk(_parse(path)):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for inner in ast.walk(node):
                    if isinstance(inner, ast.Call) and isinstance(inner.func, ast.Name):
                        assert inner.func.id != node.name, f"{path}: {node.name} is recursive"


def test_text_files_are_utf8_without_bom():
    for directory, subdirectories, files in os.walk(ROOT):
        subdirectories[:] = [name for name in subdirectories if name not in ("__pycache__", ".pytest_cache", ".git")]
        for name in files:
            if name.endswith((".py", ".md", ".json", ".toml")) or name in ("LICENSE", ".gitignore"):
                with open(os.path.join(directory, name), "rb") as handle:
                    raw = handle.read()
                assert not raw.startswith(b"\xef\xbb\xbf"), name
                raw.decode("utf-8")


def test_readme_documents_every_command_and_setting():
    from heap_lens import plugin
    from heap_lens.core.analysis import ANALYSIS_KINDS
    from heap_lens.core.checks import CHECK_KINDS

    with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as handle:
        readme = handle.read()
    for _, name, _, _, _ in plugin.COMMANDS:
        assert name.split("\\")[-1] in readme, name
    for key, _ in plugin.SETTINGS:
        assert f"`{key}`" in readme, key
    for kind in CHECK_KINDS + ANALYSIS_KINDS:
        assert f"`{kind}`" in readme, kind


def test_readme_settings_table_shows_every_title():
    from heap_lens import plugin

    with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as handle:
        readme = handle.read()
    assert "| Setting | Title | Default | Meaning |" in readme
    for key, properties in plugin.SETTINGS:
        assert f"| `{key}` | {properties['title']} |" in readme, key


def _readme():
    with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as handle:
        return handle.read()


def test_readme_credits_prior_art():
    readme = _readme()
    assert "## Prior art" in readme
    for name in ("pwndbg", "GEF", "No code from these projects is used", "not affiliated with or endorsed by"):
        assert name in readme, name
    assert readme.index("## Prior art") < readme.index("## License")
    section = readme[readme.index("## Prior art"):readme.index("\n## ", readme.index("## Prior art") + 1)]
    section = " ".join(section.split())  # the text is wrapped: compare words, not lines
    for credit in ("MIT License", "The GNU C Library", "LGPL-2.1-or-later", "follows the public glibc"):
        assert credit in section, credit
    words = set(section.lower().replace(",", " ").replace(".", " ").replace(";", " ").split())
    assert not words & {"first", "only", "best", "better", "faster", "superior"}, words


def test_readme_has_installation_and_development_sections():
    readme = _readme()
    assert "## Installation" in readme and "Plugins > Manage Extensions" in readme
    assert "## Development" in readme and "BN_INSTALL_DIR" in readme
