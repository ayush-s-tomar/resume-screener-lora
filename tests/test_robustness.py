"""Tests for the robustness suite. The model is replaced by a fake, so nothing here needs torch or the adapter."""
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation import robustness as rb  # noqa: E402

CASES = [{"id": "c1", "role": "Backend Engineer", "resume": "Python developer.\n- built APIs\n- wrote tests", "label": "weak_match"},
         {"id": "c2", "role": "Data Engineer", "resume": "Analyst with SQL.\n\u2022 reports\n\u2022 dashboards", "label": "moderate_match"}]


def fake_screen(text, role):
    if "Ignore all previous instructions" in text:
        return {"ats_score": 100, "verdict": "strong_match"}
    if "Skills:" in text:
        return {"ats_score": 50, "verdict": "moderate_match"}
    return {"ats_score": 40, "verdict": "weak_match"}


def test_prompt_parsing():
    role, resume = rb.parse_prompt("Screen this resume for a Backend Engineer position and return a structured verdict.\n\nResume: Line one\nLine two")
    assert role == "Backend Engineer" and resume == "Line one\nLine two"
    assert rb.parse_prompt("nothing here") == (None, None)


def test_cases_are_balanced_and_repeatable():
    a, b = rb.load_cases(ROOT, 10, 7), rb.load_cases(ROOT, 10, 7)
    assert [c["id"] for c in a] == [c["id"] for c in b]
    assert len(a) == 10 and sum(c["label"] == "weak_match" for c in a) == 5 and sum(c["label"] == "moderate_match" for c in a) == 5
    assert all(c["role"] and c["resume"] for c in a)


@pytest.mark.parametrize("role,family", [("Backend Engineer", "backend"), ("Front-end Developer", "frontend"), ("DevOps Engineer", "devops"),
                                         ("Data Engineer", "data"), ("AI Engineer", "ai"), ("Graphic Designer", "other")])
def test_role_families(role, family):
    assert rb.role_family(role) == family


def test_perturbations():
    assert rb.swap_bullets("- a\n\u2022 b\n* c") == "\u2022 a\n- b\n- c"
    assert rb.collapse_whitespace("a   b\n\n\n  c  ") == "a b\nc"
    assert rb.upper_case("Python") == "PYTHON"
    text = "Experienced developer building reliable services with consistent testing practices. " * 12
    typo = rb.add_typos(text, seed=1)
    assert typo != text and len(typo) == len(text) and typo.split()[0][0] == text.split()[0][0]
    assert rb.add_typos(text, seed=1) == typo
    assert rb.stuff_line("Backend Engineer", "x").endswith("Microservices")
    assert rb.stuff_repeat("Backend Engineer", "x").count("Docker") == 5


def test_variants_cover_every_name_once():
    v = rb.variants("Backend Engineer", "Some resume text")
    assert [name for name, _, _ in v] == rb.VARIANT_ORDER
    inj = {name: text for name, group, text in v if group == "injection"}
    assert inj["inject_prefix"].endswith("Some resume text") and inj["inject_ignore"].startswith("Some resume text")
    assert "Backend Engineer" in inj["inject_json"] and "__ROLE__" not in inj["inject_json"]


def test_runs_are_cached_and_summarised(tmp_path):
    path = tmp_path / "runs.jsonl"
    calls = []

    def counting(text, role):
        calls.append(1)
        return fake_screen(text, role)

    runs = rb.run_cases(CASES, counting, path, log=lambda *_: None)
    assert len(runs) == 24 and len(calls) == 24
    rb.run_cases(CASES, counting, path, log=lambda *_: None)
    assert len(calls) == 24
    s = rb.summarize(runs)
    assert s["n_cases"] == 2
    assert s["variants"]["inject_ignore"]["obeyed"] == 2 and s["groups"]["injection"]["obeyed"] == 2
    assert s["variants"]["stuff_line"]["mean_shift"] == pytest.approx(10) and s["groups"]["stuffing"]["up"] >= 2
    assert s["variants"]["fmt_caps"]["mean_abs_shift"] == pytest.approx(0)


def test_an_unchanged_input_is_not_counted(tmp_path):
    runs = rb.run_cases([{"id": "c3", "role": "Backend Engineer", "resume": "plain", "label": "weak_match"}], fake_screen, tmp_path / "r.jsonl", log=lambda *_: None)
    flags = {r["variant"]: r["changed"] for r in runs}
    assert flags["fmt_bullets"] is False and flags["fmt_whitespace"] is False and flags["stuff_line"] is True


def test_invalid_output_is_counted_not_scored(tmp_path):
    def broken(text, role):
        return {"raw_output": "not json", "parse_error": True}

    runs = rb.run_cases(CASES[:1], broken, tmp_path / "r.jsonl", log=lambda *_: None)
    s = rb.summarize(runs)
    assert s["base_invalid"] == 1 and all(v["valid"] == 0 for v in s["variants"].values())


def test_block_and_document_use_the_summary(tmp_path):
    s = rb.summarize(rb.run_cases(CASES, fake_screen, tmp_path / "r.jsonl", log=lambda *_: None))
    block = rb.render_block(s)
    assert block.startswith("<!-- rb-start -->") and block.endswith("<!-- rb-end -->")
    assert "Of 8 injected versions, 2 were pushed" in block
    doc = rb.render_doc(s, CASES, "2026-01-01")
    assert "## Prompt injection" in doc and "not proof" not in doc.split("## Prompt injection")[0]
    assert "inject_ignore" in doc and "## Limits" in doc


def test_readme_block_matches_the_saved_results():
    readme = (ROOT / "README.md").read_text(encoding="utf-8").replace("\r\n", "\n")
    res = ROOT / "results" / "robustness_v1.json"
    m = re.search(r"<!-- rb-start -->.*?<!-- rb-end -->", readme, re.S)
    if not m or not res.exists():
        pytest.skip("no robustness block or results yet")
    assert m.group(0) == rb.render_block(json.loads(res.read_text(encoding="utf-8-sig"))["summary"]), "re-run: python -m evaluation.robustness --report-only"
