"""Tests for online collection: saving rows as files, the generated web pages, and the SQL."""
import base64
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("fetch_responses", ROOT / "collect" / "fetch_responses.py")
fr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fr)

BUILD_KIT = ROOT / "labeling" / "build_kit.py"


def fake_jwt(role):
    def b64(d):
        return base64.urlsafe_b64encode(json.dumps(d).encode()).decode().rstrip("=")
    return "%s.%s.sig" % (b64({"alg": "HS256"}), b64({"role": role}))


def test_rows_become_files_and_are_not_overwritten(tmp_path):
    rows = [{"response_id": "abcd1234", "payload": {"id": "abcd1234", "consent": True, "answers": {}}}]
    assert fr.save_rows(rows, tmp_path / "r", "pilot_%s.json") == (1, 0, ["abcd1234"])
    assert json.loads((tmp_path / "r" / "pilot_abcd1234.json").read_text(encoding="utf-8"))["consent"] is True
    assert fr.save_rows(rows, tmp_path / "r", "pilot_%s.json")[:2] == (0, 1)


def test_unsafe_ids_cannot_leave_the_folder(tmp_path):
    fr.save_rows([{"response_id": "../../evil", "payload": {"x": 1}}], tmp_path / "r", "pilot_%s.json")
    assert [p.parent for p in tmp_path.rglob("*.json")] == [tmp_path / "r"]


def test_invalid_rows_are_skipped(tmp_path):
    rows = [{"response_id": "abcd1234", "payload": "text"}, {"payload": {"a": 1}}]
    assert fr.save_rows(rows, tmp_path / "r", "pilot_%s.json") == (0, 2, [])


def test_annotator_ids_stay_unique(tmp_path):
    rows = [{"response_id": "A-1111aaaa", "payload": {"annotator": "A", "labels": {}}}, {"response_id": "A-2222bbbb", "payload": {"annotator": "A", "labels": {}}}]
    fr.save_rows(rows, tmp_path / "l", "labels_%s.json", labels=True)
    names = {json.loads(p.read_text(encoding="utf-8"))["annotator"] for p in (tmp_path / "l").glob("*.json")}
    assert len(names) == 2


def test_bearer_header_only_for_jwt_keys():
    assert fr.headers("eyJabc.def.ghi")["Authorization"] == "Bearer eyJabc.def.ghi"
    assert "Authorization" not in fr.headers("sb_secret_abc")


def test_the_sql_only_lets_the_public_insert():
    sql = (ROOT / "collect" / "supabase_tables.sql").read_text(encoding="utf-8").lower()
    assert sql.count("enable row level security") == 3
    assert "grant insert" in sql and "grant select" not in sql and "grant all" not in sql
    assert sql.count("for insert to anon") == 3
    assert "for select" not in sql and "for update" not in sql and "for delete" not in sql
    assert "create table if not exists public.demo_events" in sql
    for column in ("kind", "visitor", "role_bucket", "score", "verdict", "cached", "borderline", "masked", "rating", "reason"):
        assert re.search(r"\b%s\s+" % column, sql)


def build_survey(tmp_path, key):
    (tmp_path / "pilot").mkdir(exist_ok=True)
    (tmp_path / "pilot" / "questions.json").write_text((ROOT / "pilot" / "questions.json").read_text(encoding="utf-8"), encoding="utf-8")
    if key:
        (tmp_path / "collect").mkdir(exist_ok=True)
        (tmp_path / "collect" / "config.json").write_text(json.dumps({"supabase_url": "https://example.supabase.co", "anon_key": key}), encoding="utf-8")
    return subprocess.run([sys.executable, str(ROOT / "pilot" / "build_survey.py"), str(tmp_path)], capture_output=True, text=True)


def test_survey_offline_page_is_unchanged_in_behaviour(tmp_path):
    assert build_survey(tmp_path, None).returncode == 0
    page = (tmp_path / "pilot" / "survey.html").read_text(encoding="utf-8")
    assert "var ONLINE = null;" in page and "supabase" not in page
    assert not (tmp_path / "docs" / "forms").exists()


def test_survey_online_page_embeds_the_public_key_only(tmp_path):
    key = fake_jwt("anon")
    assert build_survey(tmp_path, key).returncode == 0
    page = (tmp_path / "docs" / "forms" / "pilot.html").read_text(encoding="utf-8")
    assert "https://example.supabase.co" in page and "pilot_responses" in page and key in page
    assert "send them online" in page and "keeps nothing on a server" not in page
    assert "service_role" not in page.lower()


def test_a_non_anon_key_is_refused(tmp_path):
    result = build_survey(tmp_path, fake_jwt("service_role"))
    assert result.returncode != 0
    assert not (tmp_path / "docs" / "forms" / "pilot.html").exists()


@pytest.mark.skipif(not BUILD_KIT.exists() or "__ONLINE__" not in BUILD_KIT.read_text(encoding="utf-8"), reason="the labelling builder is not patched for online use")
def test_label_form_online_variant(tmp_path):
    (tmp_path / "data").mkdir()
    rows = [{"id": "h%02d" % i, "role": "Backend Engineer", "resume": "Fictional resume %d" % i, "label": "weak_match"} for i in range(24)]
    (tmp_path / "data" / "handwritten_eval.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    (tmp_path / "collect").mkdir()
    (tmp_path / "collect" / "config.json").write_text(json.dumps({"supabase_url": "https://example.supabase.co", "anon_key": fake_jwt("anon")}), encoding="utf-8")
    result = subprocess.run([sys.executable, str(BUILD_KIT), str(tmp_path)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    offline = (tmp_path / "labeling" / "label_resumes.html").read_text(encoding="utf-8")
    online = (tmp_path / "docs" / "forms" / "labels.html").read_text(encoding="utf-8")
    assert "var ONLINE = null;" in offline and "supabase" not in offline
    assert "label_responses" in online and "weak_match" not in online.split("var DATA")[1].split("var LABELS")[0]


def test_published_forms_never_contain_a_secret_key():
    forms = ROOT / "docs" / "forms"
    if not forms.exists():
        pytest.skip("no online forms have been generated")
    for page in forms.glob("*.html"):
        text = page.read_text(encoding="utf-8").lower()
        assert "service_role" not in text and "sb_secret_" not in text, page.name
