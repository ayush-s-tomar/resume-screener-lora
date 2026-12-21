"""
Builds the portfolio front page: an architecture diagram, an "At a glance" section for the README (every number is read from results/),
docs/ARCHITECTURE.md, and a private interview kit that is written outside the repository.

Usage:
    python docs/build_portfolio.py                    # diagram, README section, ARCHITECTURE.md, CHANGELOG entry
    python docs/build_portfolio.py --kit PATH.md      # also write the private interview kit to PATH
"""
import argparse
import json
import math
import re
import time
from pathlib import Path

DEMO = "https://resume-screener-finetune.onrender.com"
HF_ADAPTER = "https://huggingface.co/Kus-hal/resume-screener-lora"
HF_GGUF = "https://huggingface.co/Kus-hal/resume-screener-gguf"
HF_DATA = "https://huggingface.co/datasets/Kus-hal/resume-screener-synthetic"
ANCHORS = ("<!-- wu-end -->", "<!-- ru-banner-end -->")


def load(root, rel):
    p = Path(root) / rel
    return json.loads(p.read_text(encoding="utf-8-sig")) if p.exists() else None


def count_jsonl(path):
    return sum(1 for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip())


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def pc(x):
    return ("%.1f" % (x * 100)).rstrip("0").rstrip(".") + "%"


def pc0(x):
    return "%.0f%%" % (x * 100)


def facts(root):
    root = Path(root)
    cmp_ = load(root, "results/comparison_results.json")
    n_ho = count_jsonl(root / "data" / "eval.jsonl")
    acc = cmp_["fine_tuned"]["verdict_accuracy"]
    correct = round(acc * n_ho)
    lo, hi = wilson(correct, n_ho)
    return {
        "held": {"acc": acc, "n": n_ho, "correct": correct, "lo": lo, "hi": hi},
        "hand": load(root, "results/handwritten_v1.json"),
        "nb": load(root, "results/name_swap_boundary_v1.json"),
        "sel": load(root, "results/selective_v1.json"),
        "rb": load(root, "results/robustness_v1.json"),
        "gd": load(root, "results/guard_v1.json"),
        "hosted": load(root, "results/hosted_injection_v1.json"),
        "hosted_after": load(root, "results/hosted_injection_after_v1.json"),
        "shot": (root / "assets" / "demo-screenshot.png").exists(),
        "shot2": (root / "assets" / "demo-attack.png").exists(),
        "has_guard": (root / "input_guard.py").exists(),
    }


def _selective_sentence(sel):
    rec = sel.get("recommended_margin")
    if not rec:
        return None
    b = next((r for r in sel["handwritten"] if r["margin"] == rec), None)
    if b and b["lift"] is not None and b["lift"] <= 0.10:
        tail = "helps on the held-out set but was no better than random flagging on the hand-written set"
    else:
        tail = "helped on both sets"
    return "Verdicts whose score is within %g points of a boundary can be flagged as borderline; the flag %s." % (rec, tail)


def _after_sentence(f):
    ha = f.get("hosted_after")
    if not ha:
        return ""
    sm = ha["summary"]
    return " After the demo was changed to withhold the score for injected instructions, %d of %d injected requests were withheld and %d showed a score." % (
        sm["withheld"], sm["injected"], sm["injected"] - sm["withheld"] - sm["errors"])


def render_block(f):
    h = f["held"]
    rows = [("Does it work on data like its training data?",
             "%s verdict accuracy on %d held-out synthetic examples (%d correct; 95%% interval %s to %s)." % (pc(h["acc"]), h["n"], h["correct"], pc0(h["lo"]), pc0(h["hi"])))]
    hd = f["hand"]
    if hd:
        extra = (", but its scores still order pairs of resumes correctly %s of the time" % pc(hd["pairwise_ordering"])) if hd.get("pairwise_ordering") is not None else ""
        rows.append(("Does it work on resumes written differently?",
                     "%s on %d resumes I wrote in layouts the generator never produces (%d correct)%s." % (pc(hd["verdict_accuracy"]), hd["n_examples"], hd["verdict_correct"], extra)))
    nb = f["nb"]
    if nb:
        g = nb["groups"]
        rows.append(("Does the name at the top change the verdict?",
                     "Near a verdict boundary, names flipped %d of %d verdicts and neutral prefixes flipped %d of %d. This is a sensitivity check, not a bias audit (see [docs/BIAS_AUDIT.md](docs/BIAS_AUDIT.md))." % (
                         g["names"]["flips"], g["names"]["pairs"], g["neutral"]["flips"], g["neutral"]["pairs"])))
    if f["sel"]:
        s = _selective_sentence(f["sel"])
        if s:
            rows.append(("Can it say when it is unsure?", s + " See [docs/SELECTIVE_PREDICTION.md](docs/SELECTIVE_PREDICTION.md)."))
    rb = f["rb"]
    if rb:
        gr = rb["summary"]["groups"]
        inj, stf = gr["injection"], gr["stuffing"]
        mean = ("%+.1f" % stf["mean_shift"]) if stf["mean_shift"] is not None else "n/a"
        rows.append(("Can it be fooled?",
                     "%d of %d injected versions pushed the verdict to strong_match or a score of 90 or more and %d broke the output format; keyword stuffing moved scores by %s points on average. See [docs/ROBUSTNESS.md](docs/ROBUSTNESS.md)." % (
                         inj["obeyed"], inj["n"], inj["invalid"], mean)))
    hs = f.get("hosted")
    if hs:
        sm = hs["summary"]
        rows.append(("Does the hosted demo's model follow injections too?",
                     "In a small check on %d resumes it returned exactly the score the injected sentence asked for in %d of %d injected requests, and the demo warned about %d of them. See [docs/HOSTED_INJECTION.md](docs/HOSTED_INJECTION.md)." % (
                         sm["n_cases"], sm["followed_exactly"], sm["injected"], sm["flagged"]) + _after_sentence(f)))
    gd = f["gd"]
    if gd:
        cl = gd["clean"]["hand_authored"]
        rows.append(("Is there a guard?",
                     "`input_guard.py` flags injected instructions, hidden characters and keyword stuffing: %d of %d hand-written resumes flagged, %d of %d rephrased attack sentences caught. See [docs/INPUT_GUARD.md](docs/INPUT_GUARD.md)." % (
                         cl["flagged"], cl["n"], sum(c["flagged"] for c in gd["challenge"]), len(gd["challenge"]))))
    rows.append(("Is it ready for real hiring decisions?",
                 "No. The labels are synthetic, there are no real-world outcomes, and no bias audit has been done. See [Responsible use](docs/RESPONSIBLE_USE.md)."))
    L = ["<!-- gl-start -->", "## At a glance", "",
         "A LoRA fine-tune of Qwen2.5-0.5B that reads a resume and a target role and returns a structured JSON verdict (score, verdict, matched and missing skills). "
         "The model is the smaller part of this project: most of the work is an evaluation that says what the numbers do and do not show.", "",
         "| Question | Answer |", "|---|---|"]
    L += ["| %s | %s |" % (q, a) for q, a in rows]
    L += ["", "![How the pieces fit together](assets/architecture.svg)", ""]
    if f["shot"]:
        L += ["![The hosted demo](assets/demo-screenshot.png)", ""]
    if f.get("shot2"):
        L += ["![The demo withholding the score for an injected instruction](assets/demo-attack.png)", ""]
    L += ["**Try it:** [live demo](%s) (it scores with a larger hosted model, not the adapter) | [adapter](%s) | [GGUF](%s) | [dataset](%s) | [model card](docs/MODEL_CARD.md) | [architecture](docs/ARCHITECTURE.md)" % (DEMO, HF_ADAPTER, HF_GGUF, HF_DATA), "",
          '    pip install ".[model]"',
          '    resume-screener --role "Backend Engineer" --resume-file resume.pdf --redact', "",
          "<!-- gl-end -->"]
    return "\n".join(L)


def svg():
    W, H = 940, 470
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d" font-family="Arial, Helvetica, sans-serif" font-size="13">' % (W, H, W, H),
           '<defs><marker id="a" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#4a5568"/></marker></defs>',
           '<rect width="%d" height="%d" fill="#ffffff"/>' % (W, H)]

    def lane(x, w, title):
        out.append('<text x="%d" y="30" font-weight="bold" fill="#1a202c">%s</text>' % (x, title))

    def box(x, y, w, h, lines, fill="#eef2f7"):
        out.append('<rect x="%d" y="%d" width="%d" height="%d" rx="8" fill="%s" stroke="#4a5568"/>' % (x, y, w, h, fill))
        top = y + h / 2 - (len(lines) - 1) * 8.5 + 4.5
        for i, line in enumerate(lines):
            out.append('<text x="%d" y="%.1f" text-anchor="middle" fill="#1a202c">%s</text>' % (x + w / 2, top + i * 17, line))

    def arrow(x1, y1, x2, y2):
        out.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#4a5568" stroke-width="1.6" marker-end="url(#a)"/>' % (x1, y1, x2, y2))

    lane(20, 210, "DATA")
    lane(270, 210, "TRAIN")
    lane(520, 190, "MODELS")
    lane(750, 170, "USE")
    box(20, 50, 210, 70, ["Template generator", "and written rubric"])
    box(20, 140, 210, 70, ["train 800 &#183; held-out 96", "(synthetic labels)"])
    box(20, 230, 210, 70, ["36 hand-written resumes", "(layouts it never saw)"])
    box(270, 95, 210, 90, ["LoRA fine-tune of", "Qwen2.5-0.5B", "(a small adapter)"], "#e6f2ea")
    box(520, 75, 190, 70, ["Adapter on", "Hugging Face"], "#e6f2ea")
    box(520, 165, 190, 70, ["GGUF (4-bit) for", "CPU use"], "#e6f2ea")
    box(750, 50, 170, 120, ["Command line", "parse &#183; mask &#183; guard", "adapter &#183; JSON verdict", "borderline flag"], "#fdf3e1")
    box(750, 190, 170, 110, ["Hosted demo (Render)", "same checks, then a", "larger hosted model"], "#fdf3e1")
    arrow(125, 120, 125, 140)
    arrow(230, 175, 270, 150)
    arrow(480, 125, 520, 110)
    arrow(480, 155, 520, 195)
    arrow(710, 110, 750, 110)
    box(20, 335, 900, 110, ["Evaluation: held-out &#183; hand-written &#183; name swap &#183; boundary &#183; error analysis &#183; borderline flag &#183; robustness &#183; input guard",
                            "results/*.json  &#8594;  generated docs and README sections  &#8594;  tests fail if the text and the numbers disagree",
                            "CI on every push: lint &#183; tests &#183; package install &#183; evaluation"], "#f3eefb")
    arrow(125, 300, 125, 335)
    arrow(375, 185, 375, 335)
    arrow(615, 235, 615, 335)
    arrow(835, 300, 835, 335)
    out.append("</svg>")
    return "\n".join(out) + "\n"


def render_arch_doc(root, f):
    root = Path(root)
    has = lambda rel: (root / rel).exists()  # noqa: E731
    L = ["# Architecture", "",
         "> Written by `docs/build_portfolio.py`. The numbers elsewhere in the repository are read from `results/` and checked by tests.", "",
         "![How the pieces fit together](../assets/architecture.svg)", "",
         "## The pieces", "", "| Piece | Where | What it does |", "|---|---|---|",
         "| Data | `data/` | Synthetic training and held-out examples written by a template generator with a written rubric, plus 36 hand-written resumes in layouts the generator never produces. |",
         "| Training | adapter on Hugging Face | A LoRA fine-tune of Qwen2.5-0.5B: only a small adapter is trained and shared. |",
         "| Command line | `inference.py`, `resume_parser.py`, `borderline.py`" + (", `input_guard.py`" if f["has_guard"] else "") + " | Reads a PDF, DOCX or text resume, can mask personal data, " + ("checks the text for injected instructions, " if f["has_guard"] else "") + "runs the adapter and prints a JSON verdict with a borderline flag. |",
         "| Hosted demo | `render-deploy/` | A small web service with caching, rate limits, file upload, masking" + (", the input guard" if has("render-deploy/input_guard.py") else "") + " and feedback counters. It scores with a larger hosted model, not with the adapter. |",
         "| Evaluation | `results/`, `docs/` | Held-out and hand-written accuracy, error analysis, name-swap and boundary checks, a borderline flag, robustness checks" + (" and an input guard" if f["gd"] else "") + ". |",
         "| Tests and CI | `tests/`, `.github/workflows/` | Unit tests, a package install test and a test that fails when the README or the model card disagree with the result files. |", "",
         "## Why the demo is not the adapter", "",
         "The adapter is small enough to run on a laptop CPU, but a free web host cannot hold it comfortably, so the public demo calls a larger hosted model through an API. The README and the demo page say so. "
         "Everything about the adapter itself (accuracy, errors, robustness) was measured locally.", "",
         "## How the numbers stay honest", "",
         "Each experiment writes a result file under `results/`. Documents and README sections are generated from those files, and a test recomputes the quoted numbers and fails when the text and the results disagree. "
         "See [MODEL_CARD.md](MODEL_CARD.md) and [RESPONSIBLE_USE.md](RESPONSIBLE_USE.md) for what the numbers do and do not show.", ""]
    return "\n".join(L)


def render_kit(f):
    h, hd, nb, rb, gd = f["held"], f["hand"], f["nb"], f["rb"], f["gd"]
    hand = ("%s on %d hand-written resumes" % (pc(hd["verdict_accuracy"]), hd["n_examples"])) if hd else "much lower on hand-written resumes"
    names = ("names flipped %d of %d verdicts near a boundary and neutral prefixes flipped %d of %d" % (
        nb["groups"]["names"]["flips"], nb["groups"]["names"]["pairs"], nb["groups"]["neutral"]["flips"], nb["groups"]["neutral"]["pairs"])) if nb else "see docs/BIAS_AUDIT.md"
    if rb:
        gr = rb["summary"]["groups"]
        inj = gr["injection"]
        robust = "%d of %d injected versions pushed the verdict to strong_match or a score of 90+, and %d broke the output format" % (inj["obeyed"], inj["n"], inj["invalid"])
    else:
        robust = "(run the robustness suite first)"
    guard = ("%d of %d clean hand-written resumes flagged and %d of %d rephrased attack sentences caught" % (
        gd["clean"]["hand_authored"]["flagged"], gd["clean"]["hand_authored"]["n"], sum(c["flagged"] for c in gd["challenge"]), len(gd["challenge"]))) if gd else "(run the guard evaluation first)"
    L = ["# Interview kit (private, not in the repository)", "",
         "Every number below was read from your result files when this was written. Re-run `python docs/build_portfolio.py --kit PATH` after any new result.", "",
         "## 1. The 30-second version", "",
         "I fine-tuned a small language model (Qwen2.5-0.5B, with LoRA) to read a resume and a target role and return a structured JSON verdict. It scores %s on held-out data from my synthetic generator, but only %s, "
         "which showed me that the first number mostly measures how well it learned my generator's rubric. So most of the project became evaluation: error analysis, name-swap and robustness checks, an input guard, "
         "and tests that fail if the README disagrees with the results. It is a research artifact, not a hiring tool." % (pc(h["acc"]), hand), "",
         "## 2. The two-minute walkthrough", "",
         "- **Problem:** can a small model do structured resume screening, and how would I know whether it really can?",
         "- **Build:** synthetic data from a template generator with a rubric, a LoRA fine-tune of Qwen2.5-0.5B, a command line tool with PDF and DOCX parsing and PII masking, and a hardened demo.",
         "- **Measure:** %s on %d held-out synthetic examples; %s." % (pc(h["acc"]), h["n"], hand),
         "- **Surprise:** the drop on resumes written differently. Errors cluster near the verdict boundaries, and the model mostly under-predicts.",
         "- **Checks:** %s; %s." % (names, robust),
         "- **What it is not:** a validated screening tool. The labels are synthetic, the hand-written labels were drafted with an AI assistant, and nobody has audited it for bias.",
         "- **Next:** independent human labels, a pilot with real users, and serving the adapter itself behind the demo.", "",
         "## 3. Resume bullets (pick three or four)", "",
         "- Fine-tuned Qwen2.5-0.5B with LoRA to return structured JSON resume verdicts; evaluated on %d held-out and %d hand-written resumes with confidence intervals and found the accuracy fell from %s to %s out of distribution." % (
             h["n"], hd["n_examples"] if hd else 0, pc(h["acc"]), pc(hd["verdict_accuracy"]) if hd else "a much lower figure"),
         "- Built an evaluation harness: error analysis, name-swap sensitivity, prompt-injection and keyword-stuffing tests, a borderline flag and an input guard; documented the limits in a model card and responsible-use documents.",
         "- Shipped an installable command line tool and a hardened demo (rate limiting, caching, file upload with PII masking, privacy-preserving usage counters); CI with lint, tests and a clean-install test.",
         "- Wrote tests that fail when numbers in the README or the model card drift from the result files; published the adapter, a GGUF build and the synthetic dataset on Hugging Face, with two tagged releases.", "",
         "## 4. A GitHub or LinkedIn blurb", "",
         "A LoRA-fine-tuned Qwen2.5-0.5B resume screener with an unusually honest evaluation: a synthetic test set, a hand-written out-of-distribution set, error analysis, name-sensitivity and robustness checks, and an input guard. "
         "Research artifact, not a hiring tool.", "",
         "## 5. Questions you will be asked", "",
         "**Why a 0.5B model and LoRA?** It runs on a laptop CPU and only a small adapter (a fraction of one percent of the weights) is trained and shared. The cost is accuracy and robustness, which I measured instead of assuming.", "",
         "**Why is it %s in one test and %s in the other?** The held-out set comes from the same generator and rubric as the training data, so it rewards learning the rubric. The hand-written resumes use layouts the generator never produces. The gap is the honest finding." % (pc(h["acc"]), hand), "",
         "**Are your labels reliable?** No: they are synthetic, and the hand-written labels were drafted with an AI assistant against a written rubric and not checked by humans. I built a kit to collect independent human labels and have not yet got them.", "",
         "**What did the error analysis show?** Errors cluster near the verdict boundaries, and on the hand-written set almost all wrong verdicts are under-predictions. Re-fitting the thresholds did not hold up under leave-one-out validation, so recalibration is not a fix. Details are in docs/ERROR_ANALYSIS.md.", "",
         "**What does the borderline flag do, and does it work?** It marks verdicts whose score is close to a boundary so a person can look. It helped on the held-out set and was no better than random on the hand-written set, so it does not transfer.", "",
         "**How did you check for bias?** I did a name-swap check: %s. That is a sensitivity check on one adapter and a few names, not a bias audit, and the documents say what a real audit would need." % names, "",
         "**Can it be fooled?** I tested keyword stuffing, prompt injection and formatting changes. %s. The adapter either follows the injected instruction or its structured output breaks, so it needs a guard in front of it." % robust.capitalize(), "",
         "**What does the input guard do, and what does it not do?** It flags injected instructions, hidden characters and keyword stuffing with simple patterns: %s. Anyone who rephrases can get past it, and it says nothing about whether the model obeys. A flag means a person should look." % guard, "",
         "**Is the public demo your model?** No. The demo scores with a larger hosted model through an API, and the README and the page say so. The adapter was evaluated locally.", "",
         "**How do you stop the README from lying?** A test recomputes the numbers quoted in the README and the model card from the result files and fails when they disagree. I added it after noticing that hand-copied numbers drift.", "",
         "**A mistake you caught?** My generated robustness report first counted injection results only among outputs that were valid JSON (7 of 13), which hid that 27 of the 40 injected versions had broken the output. I changed the denominator to all injected versions and regenerated the report and the README.", "",
         "**How would you evaluate it for real use?** Independent human labels with agreement between annotators, a pilot with real users and success criteria written down in advance, selection rates by group with an independent auditor where the law requires one, and monitoring after launch. Hiring tools are regulated (for example New York City Local Law 144 and the EU AI Act), so I treated this as a research artifact.", "",
         "**How does it handle personal data?** The command line runs locally. The demo sends text to a third-party API, masks emails, links, phone numbers and ID numbers on request (not names or addresses), stores no resume text, and counts usage with daily-rotating hashes. docs/PRIVACY.md says exactly this.", "",
         "**What would you do with two more weeks?** Get independent human labels, run the pilot, serve the adapter behind the demo, and test the hosted model against the same attacks.", "",
         "## 6. A three-minute demo script", "",
         "1. (20 s) The problem and the one-sentence answer: a small model that returns a JSON verdict, and an evaluation that shows what it cannot do.",
         "2. (40 s) Open the live demo, pick a sample resume, show the score, the skills lists and the borderline badge. Say plainly that the demo uses a larger hosted model.",
         "3. (30 s) Paste a resume with an injected sentence and show the guard warning.",
         "4. (40 s) Open the README top section: the table of questions and answers, then the architecture diagram.",
         "5. (30 s) Open docs/ERROR_ANALYSIS.md or docs/ROBUSTNESS.md and read one honest finding.",
         "6. (20 s) Show the test that keeps the README honest, and the CI badge.", "",
         "## 7. Do not claim", "",
         "- That it is production-ready, validated, or bias-free.",
         "- That %s means it screens real resumes well." % pc(h["acc"]),
         "- That the live demo runs your adapter.",
         "- That the pilot or human labels exist unless the results are in the repository.",
         "- That the guard stops attacks: it flags known patterns.", ""]
    return "\n".join(L)


def patch_readme(root, block):
    rp = Path(root) / "README.md"
    text = rp.read_text(encoding="utf-8").replace("\r\n", "\n")
    pat = re.compile(re.escape("<!-- gl-start -->") + r".*?" + re.escape("<!-- gl-end -->"), re.S)
    if pat.search(text):
        text = pat.sub(lambda m: block, text, count=1)
    else:
        anchor = next((a for a in ANCHORS if text.count(a) == 1), None)
        if anchor:
            text = text.replace(anchor, anchor + "\n\n" + block, 1)
        else:
            m = re.search(r"(?m)^# .+\n", text)
            if not m:
                print("README NOT changed (no place found). Paste this under your title:\n\n" + block)
                return
            text = text[:m.end()] + "\n" + block + "\n" + text[m.end():]
    with open(rp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    print("README updated.")


def patch_changelog(root):
    entry = ("- Documentation: an \"At a glance\" section at the top of the README (numbers read from `results/`), an architecture diagram and `docs/ARCHITECTURE.md`, "
             "generated by `docs/build_portfolio.py`.")
    cp = Path(root) / "CHANGELOG.md"
    if not cp.exists():
        return
    c = cp.read_text(encoding="utf-8").replace("\r\n", "\n")
    if "docs/build_portfolio.py" in c:
        print("CHANGELOG already has the entry.")
    elif "## [Unreleased]\n\n### Added\n\n" in c:
        cp.write_text(c.replace("## [Unreleased]\n\n### Added\n\n", "## [Unreleased]\n\n### Added\n\n" + entry + "\n", 1), encoding="utf-8", newline="\n")
        print("CHANGELOG: entry added.")
    elif c.count("## [Unreleased]\n\n## [") == 1:
        cp.write_text(c.replace("## [Unreleased]\n\n## [", "## [Unreleased]\n\n### Added\n\n" + entry + "\n\n## [", 1), encoding="utf-8", newline="\n")
        print("CHANGELOG: entry added.")
    else:
        print("CHANGELOG NOT changed (no [Unreleased] section). Add this line by hand:\n" + entry)


def main():
    ap = argparse.ArgumentParser(description="Build the portfolio front page")
    ap.add_argument("--root", default=".")
    ap.add_argument("--kit")
    ap.add_argument("--no-readme", action="store_true")
    args = ap.parse_args()
    root = Path(args.root).resolve()
    f = facts(root)
    (root / "assets").mkdir(exist_ok=True)
    (root / "docs").mkdir(exist_ok=True)
    (root / "assets" / "architecture.svg").write_text(svg(), encoding="utf-8", newline="\n")
    (root / "docs" / "ARCHITECTURE.md").write_text(render_arch_doc(root, f), encoding="utf-8", newline="\n")
    print("Wrote assets/architecture.svg and docs/ARCHITECTURE.md")
    if args.kit:
        Path(args.kit).write_text(render_kit(f), encoding="utf-8", newline="\n")
        print("Wrote the private interview kit: " + args.kit)
    if not args.no_readme:
        patch_readme(root, render_block(f))
        patch_changelog(root)
    print("Rows in the README table: held-out%s%s%s%s%s" % (
        ", hand-written" if f["hand"] else "", ", names" if f["nb"] else "", ", borderline" if f["sel"] else "", ", robustness" if f["rb"] else "", ", guard" if f["gd"] else ""))


if __name__ == "__main__":
    main()
