"""Tests for the portfolio front page: the diagram is valid, and the README section and ARCHITECTURE.md match the results."""
import importlib.util
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("build_portfolio", ROOT / "docs" / "build_portfolio.py")
bp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bp)


def test_the_diagram_is_valid_xml_with_the_main_pieces():
    root = ET.fromstring(bp.svg())
    assert root.tag.endswith("svg")
    text = bp.svg()
    for word in ("Qwen2.5-0.5B", "Hosted demo", "Evaluation", "LoRA"):
        assert word in text


def test_the_saved_diagram_matches_the_generator():
    saved = ROOT / "assets" / "architecture.svg"
    if not saved.exists():
        pytest.skip("the diagram has not been generated")
    assert saved.read_text(encoding="utf-8").replace("\r\n", "\n") == bp.svg(), "re-run: python docs/build_portfolio.py"


def test_the_readme_section_matches_the_results():
    readme = (ROOT / "README.md").read_text(encoding="utf-8").replace("\r\n", "\n")
    m = re.search(r"<!-- gl-start -->.*?<!-- gl-end -->", readme, re.S)
    if not m:
        pytest.skip("no at-a-glance section yet")
    assert m.group(0) == bp.render_block(bp.facts(ROOT)), "re-run: python docs/build_portfolio.py"


def test_the_architecture_document_matches_the_files():
    saved = ROOT / "docs" / "ARCHITECTURE.md"
    if not saved.exists():
        pytest.skip("not generated")
    assert saved.read_text(encoding="utf-8").replace("\r\n", "\n") == bp.render_arch_doc(ROOT, bp.facts(ROOT)), "re-run: python docs/build_portfolio.py"


def test_the_block_contains_the_headline_numbers():
    f = bp.facts(ROOT)
    block = bp.render_block(f)
    assert bp.pc(f["held"]["acc"]) in block
    if f["hand"]:
        assert bp.pc(f["hand"]["verdict_accuracy"]) in block
    assert "Is it ready for real hiring decisions?" in block


def test_the_kit_is_built_from_the_same_facts():
    f = bp.facts(ROOT)
    kit = bp.render_kit(f)
    assert bp.pc(f["held"]["acc"]) in kit and "Do not claim" in kit
