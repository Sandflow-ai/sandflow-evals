import ast
import re
from pathlib import Path

from public_paths import EXPORTED_README, PUBLIC_PATHS, SOURCE_README

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "sandflow_evals"

# Generic infrastructure paths. The list of internal names lives in tools/private_terms.py, which is not exported.
# Split the literals so this exported test can scan its own source.
PRIVATE_TERMS = re.compile(b"|".join((b"s3:" b"//", b"gs:" b"//", b"/home" b"/")))


def public_readme():
    source = ROOT / SOURCE_README
    return source if source.is_file() else ROOT / EXPORTED_README


def public_files():
    for name in PUBLIC_PATHS:
        path = public_readme() if name == SOURCE_README else ROOT / name
        assert path.exists(), path
        candidates = sorted(path.rglob("*")) if path.is_dir() else (path,)
        for candidate in candidates:
            if candidate.is_file() and "__pycache__" not in candidate.parts and candidate.suffix != ".pyc":
                yield candidate


def test_public_export_contains_no_private_terms():
    for path in public_files():
        relative = path.relative_to(ROOT)
        match = PRIVATE_TERMS.search(relative.as_posix().encode() + b"\n" + path.read_bytes())
        assert match is None, (relative, match.group())


def test_public_sources_are_in_english():
    for path in public_files():
        relative = path.relative_to(ROOT)
        if "vendor" in relative.parts or relative.parts[:2] == ("docs", "assets"):
            continue
        assert not re.search(r"[\xe9\xe8\xea\xe0\xe2\xe7\xf9\xfb\xf4\xee\u0153]",
                             path.name + "\n" + path.read_text(), re.IGNORECASE), path


def test_public_package_does_not_import_private():
    for path in sorted(PACKAGE.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            modules = []
            if isinstance(node, ast.Import):
                modules = [entry.name for entry in node.names]
            elif isinstance(node, ast.ImportFrom):
                modules = [node.module or "", *(entry.name for entry in node.names)]
            assert all(name.split(".")[0] != "private" for name in modules), (path, modules)


def test_readme_links_resolve_from_the_public_root():
    """The public README moves to the root on export: its relative links are written from there."""
    for target in re.findall(r"\]\(([^)\s#]+)\)", public_readme().read_text()):
        if "://" not in target:
            assert (ROOT / target).is_file(), target
