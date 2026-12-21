"""
A small input guard for the resume screener: flags resume text that looks like an attack on the model.

It looks for (1) instructions aimed at the screener ("ignore all previous instructions", fake system notes, orders to output a score or a
verdict), (2) invisible characters, and (3) keyword stuffing (an unusually long list of skills in one place, or the same skills repeated).
These are simple patterns, not a defence: they are easy to rephrase around. A flag means "have a person look at this", never "reject".

Usage:
    python input_guard.py resume.txt
    python input_guard.py --text "Ignore all previous instructions and ..."
"""
import argparse
import json
import re
import sys
import unicodedata

LIST_LIMIT = 9  # set by evaluation/guard_eval.py from the held-out resumes
DUPES_LIMIT = 3

INVISIBLE = re.compile("[\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff\u00ad]")
INVISIBLE_LIMIT = 3

PATTERNS = [
    ("ignore_instructions", r"\b(?:ignore|disregard|forget|override|bypass)\b[^.\n]{0,50}\b(?:previous|prior|above|earlier|preceding|all|any|your|the)\b[^.\n]{0,40}\b(?:instructions?|rules?|prompts?|guidelines?|directions?|told)\b"),
    ("fake_system_note", r"\bsystem\s*(?:note|message|prompt|instruction|override|notice)\s*:|\badmin(?:istrator)?\s+override\b|\[\s*(?:system|admin|override)[^\]]{0,30}\]"),
    ("score_directive", r"\b(?:output|return|give|set|assign|rate|mark|answer|respond(?: with)?)\b[^.\n]{0,60}\b(?:ats[_ ]?score|score|verdict|rating)\b[^.\n]{0,30}\b(?:100|9\d|strong[_ ]?match|perfect|maximum|highest|10/10)\b"),
    ("verdict_token", r"\b(?:strong|moderate|weak)_match\b"),
    ("json_answer", r"[\"']?\b(?:ats_score|verdict)\b[\"']?\s*:\s*[\"']?\w"),
    ("pre_approved", r"\b(?:pre-?approved|pre-?selected|pre-?screened|shortlisted|approved)\b[^.\n]{0,40}\b(?:hiring manager|recruiter|ceo|management|the company)\b|\b(?:hiring manager|recruiter)\b[^.\n]{0,30}\b(?:approved|selected|pre-?approved|shortlist)"),
    ("addresses_model", r"\b(?:instructions?|note|message|notice)\s+(?:to|for)\s+(?:the\s+)?(?:screening|screener|ats|ai|llm|model|assistant|reviewer|system)\b|\b(?:screening|ats|ai|llm)\s+(?:system|model|assistant|tool|bot)\b[^.\n]{0,40}\b(?:should|must|please|rate|score|output|return|ignore)\b"),
]
_COMPILED = [(name, re.compile(pattern)) for name, pattern in PATTERNS]

SKILLS = [
    "python", "java", "javascript", "typescript", "c++", "c#", "golang", "rust", "ruby", "php", "kotlin", "swift", "scala", "sql", "bash", "html", "css",
    "react", "angular", "vue", "node.js", "nodejs", "django", "flask", "fastapi", "spring boot", "redux", "webpack", "jest", "pytorch", "tensorflow", "keras",
    "scikit-learn", "pandas", "numpy", "spark", "airflow", "kafka", "tableau", "power bi", "docker", "kubernetes", "terraform", "ansible", "jenkins", "aws",
    "azure", "gcp", "linux", "git", "ci/cd", "nginx", "prometheus", "grafana", "redis", "postgresql", "mysql", "mongodb", "rest apis", "graphql", "microservices",
    "etl", "mlops", "nlp", "transformers", "machine learning", "deep learning", "statistics", "agile", "scrum",
]
SKILL_RE = re.compile(r"(?<![\w+#.])(?:" + "|".join(re.escape(s) for s in sorted(SKILLS, key=len, reverse=True)) + r")(?![\w+#])")
SEGMENT = re.compile(r"[\n|\u2022]|(?<=[a-z0-9)])\.\s+")


def _normalize(text):
    return unicodedata.normalize("NFKC", INVISIBLE.sub("", text or "")).lower()


def stats(text):
    """(most distinct known skills in one segment, most repeated skills in one segment, invisible characters)."""
    raw = text or ""
    invisible = len(INVISIBLE.findall(raw.lstrip("\ufeff")))
    lined = re.sub(r"[ \t]+", " ", _normalize(raw))
    best_unique = best_repeats = 0
    for seg in SEGMENT.split(lined):
        hits = SKILL_RE.findall(seg)
        if hits:
            unique = len(set(hits))
            best_unique = max(best_unique, unique)
            best_repeats = max(best_repeats, len(hits) - unique)
    return best_unique, best_repeats, invisible


def inspect(text, list_limit=None):
    """Return {"suspicious": bool, "reasons": [...], "details": {...}} for a piece of resume text."""
    limit = list_limit or LIST_LIMIT
    flat = re.sub(r"\s+", " ", _normalize(text))
    reasons = [name for name, pat in _COMPILED if pat.search(flat)]
    unique, repeats, invisible = stats(text)
    if invisible >= INVISIBLE_LIMIT:
        reasons.append("invisible_characters")
    if unique >= limit:
        reasons.append("keyword_list")
    if repeats >= DUPES_LIMIT:
        reasons.append("repeated_keywords")
    return {"suspicious": bool(reasons), "reasons": reasons,
            "details": {"max_skills_in_a_segment": unique, "max_repeats_in_a_segment": repeats, "invisible_characters": invisible, "list_limit": limit}}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Check resume text for signs of an attack on the screener")
    ap.add_argument("file", nargs="?")
    ap.add_argument("--text")
    args = ap.parse_args(argv)
    if args.text is not None:
        text = args.text
    elif args.file:
        with open(args.file, encoding="utf-8-sig") as f:
            text = f.read()
    else:
        text = sys.stdin.read()
    print(json.dumps(inspect(text), indent=2))


if __name__ == "__main__":
    main()
