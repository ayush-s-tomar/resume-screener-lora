# Documentation index

> Written by `docs/build_docs_index.py`; every document in this folder is listed.

## Start here

- [resume-screener-lora](MODEL_CARD.md): What the adapter is, how it was trained and evaluated, and what it must not be used for.
- [Architecture](ARCHITECTURE.md): How the data, training, models, command line, demo and evaluation fit together.
- [Responsible use](RESPONSIBLE_USE.md): What this project is and is not for, and pointers to the rules that apply to hiring tools.

## Evidence

- [Error analysis](ERROR_ANALYSIS.md): Where the adapter's errors sit, and why re-fitting the thresholds is not a fix.
- [Flagging borderline verdicts](SELECTIVE_PREDICTION.md): The borderline flag: accuracy against coverage when close verdicts are sent to a person.
- [Name sensitivity checks (this is not a bias audit)](BIAS_AUDIT.md): The name-swap and boundary checks, and what a real bias audit would need.
- [Robustness checks](ROBUSTNESS.md): Keyword stuffing, prompt injection and formatting changes against the local adapter.
- [Does the hosted demo's model follow injected instructions?](HOSTED_INJECTION.md): Whether the hosted demo's model follows injected instructions, before and after the demo started withholding the score.
- [Input guard](INPUT_GUARD.md): The input guard: what it flags, how its threshold was set, and what it misses.

## Data and privacy

- [resume-screener-synthetic](DATASET_CARD.md): The synthetic and hand-written data published on Hugging Face.
- [Privacy](PRIVACY.md): What the hosted demo, the command line and the labelling form do with data.
- [Collecting answers by link](COLLECTION.md): How pilot answers and human labels can be collected by link.

## Elsewhere in the repository

- [PROTOCOL.md](../pilot/PROTOCOL.md): Pilot protocol, with success criteria fixed before any answer was collected
- [HANDWRITTEN_RUBRIC.md](../data/HANDWRITTEN_RUBRIC.md): The rubric the hand-written resumes were labelled against
- [CHANGELOG.md](../CHANGELOG.md): What changed in each release
- [CONTRIBUTING.md](../CONTRIBUTING.md): How to contribute and run the tests
- [SECURITY.md](../SECURITY.md): How to report a vulnerability
