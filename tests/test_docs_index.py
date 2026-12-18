"""Tests for the documentation index: every document is listed and the saved index matches the generator."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("build_docs_index", ROOT / "docs" / "build_docs_index.py")
bdi = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bdi)


def test_every_document_is_listed():
    index = (ROOT / "docs" / "README.md").read_text(encoding="utf-8")
    missing = [p.name for p in (ROOT / "docs").glob("*.md") if p.name != "README.md" and "(%s)" % p.name not in index]
    assert not missing, "not in docs/README.md: %s (re-run python docs/build_docs_index.py)" % ", ".join(missing)


def test_the_saved_index_matches_the_generator():
    saved = (ROOT / "docs" / "README.md").read_text(encoding="utf-8").replace("\r\n", "\n")
    assert saved == bdi.render(ROOT), "re-run: python docs/build_docs_index.py"


def test_every_listed_link_resolves():
    index = (ROOT / "docs" / "README.md").read_text(encoding="utf-8")
    import re

    for target in re.findall(r"\]\(([^)\s]+)\)", index):
        assert (ROOT / "docs" / target).resolve().exists(), target
