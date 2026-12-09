# Architecture

> Written by `docs/build_portfolio.py`. The numbers elsewhere in the repository are read from `results/` and checked by tests.

![How the pieces fit together](../assets/architecture.svg)

## The pieces

| Piece | Where | What it does |
|---|---|---|
| Data | `data/` | Synthetic training and held-out examples written by a template generator with a written rubric, plus 36 hand-written resumes in layouts the generator never produces. |
| Training | adapter on Hugging Face | A LoRA fine-tune of Qwen2.5-0.5B: only a small adapter is trained and shared. |
| Command line | `inference.py`, `resume_parser.py`, `borderline.py`, `input_guard.py` | Reads a PDF, DOCX or text resume, can mask personal data, checks the text for injected instructions, runs the adapter and prints a JSON verdict with a borderline flag. |
| Hosted demo | `render-deploy/` | A small web service with caching, rate limits, file upload, masking, the input guard and feedback counters. It scores with a larger hosted model, not with the adapter. |
| Evaluation | `results/`, `docs/` | Held-out and hand-written accuracy, error analysis, name-swap and boundary checks, a borderline flag, robustness checks and an input guard. |
| Tests and CI | `tests/`, `.github/workflows/` | Unit tests, a package install test and a test that fails when the README or the model card disagree with the result files. |

## Why the demo is not the adapter

The adapter is small enough to run on a laptop CPU, but a free web host cannot hold it comfortably, so the public demo calls a larger hosted model through an API. The README and the demo page say so. Everything about the adapter itself (accuracy, errors, robustness) was measured locally.

## How the numbers stay honest

Each experiment writes a result file under `results/`. Documents and README sections are generated from those files, and a test recomputes the quoted numbers and fails when the text and the results disagree. See [MODEL_CARD.md](MODEL_CARD.md) and [RESPONSIBLE_USE.md](RESPONSIBLE_USE.md) for what the numbers do and do not show.
