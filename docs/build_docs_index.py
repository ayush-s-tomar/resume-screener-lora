"""
Writes docs/README.md: an index of every document in docs/ with a one-line description.

Usage:
    python docs/build_docs_index.py
"""
import re
from pathlib import Path

DESC = {
    "MODEL_CARD.md": "What the adapter is, how it was trained and evaluated, and what it must not be used for.",
    "ARCHITECTURE.md": "How the data, training, models, command line, demo and evaluation fit together.",
    "RESPONSIBLE_USE.md": "What this project is and is not for, and pointers to the rules that apply to hiring tools.",
    "ERROR_ANALYSIS.md": "Where the adapter's errors sit, and why re-fitting the thresholds is not a fix.",
    "SELECTIVE_PREDICTION.md": "The borderline flag: accuracy against coverage when close verdicts are sent to a person.",
    "BIAS_AUDIT.md": "The name-swap and boundary checks, and what a real bias audit would need.",
    "ROBUSTNESS.md": "Keyword stuffing, prompt injection and formatting changes against the local adapter.",
    "HOSTED_INJECTION.md": "Whether the hosted demo's model follows injected instructions, before and after the demo started withholding the score.",
    "INPUT_GUARD.md": "The input guard: what it flags, how its threshold was set, and what it misses.",
    "PILOT_RESULTS.md": "Results of the classmate pilot (present only once the pilot has been run).",
    "DATASET_CARD.md": "The synthetic and hand-written data published on Hugging Face.",
    "PRIVACY.md": "What the hosted demo, the command line and the labelling form do with data.",
    "COLLECTION.md": "How pilot answers and human labels can be collected by link.",
}
GROUPS = [
    ("Start here", ["MODEL_CARD.md", "ARCHITECTURE.md", "RESPONSIBLE_USE.md"]),
    ("Evidence", ["ERROR_ANALYSIS.md", "SELECTIVE_PREDICTION.md", "BIAS_AUDIT.md", "ROBUSTNESS.md", "HOSTED_INJECTION.md", "INPUT_GUARD.md", "PILOT_RESULTS.md"]),
    ("Data and privacy", ["DATASET_CARD.md", "PRIVACY.md", "COLLECTION.md"]),
]
EXTRA = [
    ("../pilot/PROTOCOL.md", "Pilot protocol, with success criteria fixed before any answer was collected"),
    ("../data/HANDWRITTEN_RUBRIC.md", "The rubric the hand-written resumes were labelled against"),
    ("../CHANGELOG.md", "What changed in each release"),
    ("../CONTRIBUTING.md", "How to contribute and run the tests"),
    ("../SECURITY.md", "How to report a vulnerability"),
]


def title(path):
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        m = re.match(r"#\s+(.+)", line)
        if m:
            return m.group(1).strip()
    return path.stem


def render(root):
    docs = Path(root) / "docs"
    files = sorted(p.name for p in docs.glob("*.md") if p.name != "README.md")
    listed = set()
    L = ["# Documentation index", "", "> Written by `docs/build_docs_index.py`; every document in this folder is listed.", ""]
    for heading, names in GROUPS:
        items = [n for n in names if n in files]
        if not items:
            continue
        L += ["## " + heading, ""]
        for n in items:
            listed.add(n)
            L.append("- [%s](%s): %s" % (title(docs / n), n, DESC.get(n, "")))
        L.append("")
    other = [n for n in files if n not in listed]
    if other:
        L += ["## Other documents", ""]
        for n in other:
            L.append("- [%s](%s): %s" % (title(docs / n), n, DESC.get(n, "")))
        L.append("")
    extra = [(p, d) for p, d in EXTRA if (docs / p).resolve().exists()]
    if extra:
        L += ["## Elsewhere in the repository", ""]
        for p, d in extra:
            L.append("- [%s](%s): %s" % (p.split("/")[-1], p, d))
        L.append("")
    return "\n".join(L)


def main():
    root = Path(__file__).resolve().parents[1]
    (root / "docs" / "README.md").write_text(render(root), encoding="utf-8", newline="\n")
    print("Wrote docs/README.md")


if __name__ == "__main__":
    main()
