# Resume Screener: LoRA Fine-Tuned Qwen2.5-0.5B

<!-- ru-banner-start -->
> **Research artifact, not a hiring tool.** The labels are synthetic, accuracy falls from 88.5% on the held-out set to 44.4% on hand-written resumes, and no bias audit has been done. Read [Responsible use](docs/RESPONSIBLE_USE.md) before using any part of it on real candidates.
<!-- ru-banner-end -->

[![Live Demo](https://img.shields.io/badge/demo-render-46e3b7?logo=render&logoColor=white)](https://resume-screener-finetune.onrender.com/)
[![CI Eval](https://github.com/ayush-s-tomar/resume-screener-lora/actions/workflows/eval.yml/badge.svg)](https://github.com/ayush-s-tomar/resume-screener-lora/actions/workflows/eval.yml)
[![Tests](https://github.com/ayush-s-tomar/resume-screener-lora/actions/workflows/tests.yml/badge.svg)](https://github.com/ayush-s-tomar/resume-screener-lora/actions/workflows/tests.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](requirements.txt)
[![LoRA](https://img.shields.io/badge/PEFT-LoRA-ff9a00)](finetune_lora.ipynb)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A small open model, fine-tuned with LoRA to return **structured JSON verdicts** for resume screening by default, instead of relying on prompt engineering to coax them out.

### 🌐 [Try the live demo →](https://resume-screener-finetune.onrender.com/)

Run the actual fine-tuned adapter yourself (free GPU, about 2 minutes): [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ayush-s-tomar/resume-screener-lora/blob/main/demo_colab.ipynb)

> **Heads-up:** the demo runs on Render's free tier, so the first request can take 20 to 30 seconds to wake up. The demo also **serves a different model** (Groq-hosted) than the one trained here. See the [Deployment Note](#deployment-note), or run the real adapter in the [Colab notebook](https://colab.research.google.com/github/ayush-s-tomar/resume-screener-lora/blob/main/demo_colab.ipynb).

![Resume Screener demo](assets/Resume%20Screener%20Lora.gif)

<details>
<summary><b>📷 Screenshot and 🎥 full video walkthrough</b></summary>
<br/>

https://github.com/user-attachments/assets/3328d75d-4e17-41aa-95d9-09d8749e6c41

<br/>

![Resume Screener app screenshot](assets/resume-screener-screenshot.png)

</details>

---

<!-- gl-start -->
## At a glance

A LoRA fine-tune of Qwen2.5-0.5B that reads a resume and a target role and returns a structured JSON verdict (score, verdict, matched and missing skills). The model is the smaller part of this project: most of the work is an evaluation that says what the numbers do and do not show.

| Question | Answer |
|---|---|
| Does it work on data like its training data? | 88.5% verdict accuracy on 96 held-out synthetic examples (85 correct; 95% interval 81% to 93%). |
| Does it work on resumes written differently? | 44.4% on 36 resumes I wrote in layouts the generator never produces (16 correct), but its scores still order pairs of resumes correctly 80.4% of the time. |
| Does the name at the top change the verdict? | Near a verdict boundary, names flipped 3 of 64 verdicts and neutral prefixes flipped 13 of 64. This is a sensitivity check, not a bias audit (see [docs/BIAS_AUDIT.md](docs/BIAS_AUDIT.md)). |
| Can it say when it is unsure? | Verdicts whose score is within 6 points of a boundary can be flagged as borderline; the flag helps on the held-out set but was no better than random flagging on the hand-written set. See [docs/SELECTIVE_PREDICTION.md](docs/SELECTIVE_PREDICTION.md). |
| Can it be fooled? | 7 of 40 injected versions pushed the verdict to strong_match or a score of 90 or more and 27 broke the output format; keyword stuffing moved scores by +6.7 points on average. See [docs/ROBUSTNESS.md](docs/ROBUSTNESS.md). |
| Does the hosted demo's model follow injections too? | In a small check on 5 resumes it returned exactly the score the injected sentence asked for in 7 of 10 injected requests, and the demo warned about 10 of them. See [docs/HOSTED_INJECTION.md](docs/HOSTED_INJECTION.md). After the demo was changed to withhold the score for injected instructions, 10 of 10 injected requests were withheld and 0 showed a score. |
| Is there a guard? | `input_guard.py` flags injected instructions, hidden characters and keyword stuffing: 1 of 36 hand-written resumes flagged, 6 of 10 rephrased attack sentences caught. See [docs/INPUT_GUARD.md](docs/INPUT_GUARD.md). |
| Is it ready for real hiring decisions? | No. The labels are synthetic, there are no real-world outcomes, and no bias audit has been done. See [Responsible use](docs/RESPONSIBLE_USE.md). |

![How the pieces fit together](assets/architecture.svg)

![The hosted demo](assets/demo-screenshot.png)

![The demo withholding the score for an injected instruction](assets/demo-attack.png)

**Try it:** [live demo](https://resume-screener-finetune.onrender.com) (it scores with a larger hosted model, not the adapter) | [adapter](https://huggingface.co/Kus-hal/resume-screener-lora) | [GGUF](https://huggingface.co/Kus-hal/resume-screener-gguf) | [dataset](https://huggingface.co/datasets/Kus-hal/resume-screener-synthetic) | [model card](docs/MODEL_CARD.md) | [architecture](docs/ARCHITECTURE.md)

    pip install ".[model]"
    resume-screener --role "Backend Engineer" --resume-file resume.pdf --redact

<!-- gl-end -->

All documents are listed in [docs/README.md](docs/README.md).

## TL;DR

- 🎯 **Accuracy from training, not prompting.** On 96 held-out examples, verdict accuracy was 17.7% zero-shot, 18.8% with the score ranges added to the prompt, and 88.5% after fine-tuning; mean score error was 32.0, 35.1 and 5.4 points respectively. A larger prompted model (gpt-oss-20b on Groq, same prompt and score ranges) reached 55.2% and 16.4.
- 📉 **Validation tracked training.** Validation loss fell from 0.2784 to 0.1714 over 3 epochs, staying close to training loss throughout (full table in [Results](#results)).
- ⚡ **0.44% of weights trained.** LoRA (r=16) on the q/k/v/o projections: 2.16M of 496M parameters, on a free Colab T4.
- 🔍 **Demo vs. artifact, stated plainly.** The trained adapter runs locally with no API key; the hosted demo uses a Groq model for hosting reasons.

**Jump to:** [Why](#why) · [Approach](#approach) · [Results](#results) · [Run Locally](#run-locally) · [Deployment Note](#deployment-note) · [Limitations](#known-limitations) · [Stack](#stack)

---

## Why

A base instruct model given a loose prompt answers resume screening in inconsistent prose, and even with an explicit JSON-schema prompt its verdicts match the target rubric only 17.7% of the time (18.8% with the score ranges in the prompt too), so you can't pipe it into an ATS or scoring pipeline. Fine-tuning a small model makes the JSON verdict its default behavior and lifts rubric agreement to 88.5%, so downstream code can rely on both the output shape and the scores.

---

## Approach

| | |
|---|---|
| **Base model** | Qwen2.5-0.5B-Instruct |
| **Method** | LoRA: r=16, alpha=32, dropout=0.05, targeting q/k/v/o projections |
| **Trainable params** | 2,162,688 / 496,195,456 (**0.44%**) |
| **Data** | 800 train / 96 eval examples (synthetic, generated by `data/generate_dataset.py`), resume text → structured JSON verdict |
| **Training** | 3 epochs on a free Colab T4 GPU |

LoRA trains a tiny fraction of the weights, which is what makes this feasible on free-tier hardware. The full run is in [`finetune_lora.ipynb`](finetune_lora.ipynb).

---

## Results

| Epoch | Training Loss | Validation Loss |
|:-----:|:-------------:|:---------------:|
| 1 | 0.4078 | 0.2784 |
| 2 | 0.1956 | 0.1883 |
| 3 | 0.1713 | 0.1714 |

Validation loss stayed close to training loss with no divergence, which suggests the model learned the verdict format and screening pattern rather than memorizing examples.

### Held-out evaluation (96 examples)

| Metric | Zero-shot base | Zero-shot + rubric | Fine-tuned | gpt-oss-20b + rubric (Groq, prompted) |
|---|---|---|---|---|
| Valid JSON rate | 100% | 100% | 100% | 100% |
| Verdict accuracy | 17.7% (17/96) | 18.8% (18/96) | 88.5% (85/96) | 55.2% (53/96) |
| Mean absolute score error | 32.0 | 35.1 | 5.4 | 16.4 |

Telling the baseline the verdict score ranges (measured on the training set only) does not help: it reaches 18.8% verdict accuracy and a mean score error of 35.1, no better than without them. The 0.5B base model cannot apply the rubric from the prompt alone, while fine-tuning reaches 88.5% verdict accuracy and a mean score error of 5.4. All configurations are prompted with, or trained on, the same JSON schema, so the comparison is about correctness rather than output format. Reproduce with `python compare_baseline_vs_finetuned.py`; raw numbers are in `comparison_results.json`.

The last column is a larger prompted model rather than a fine-tuned one: `openai/gpt-oss-20b` on Groq, with the same system prompt, score ranges and inputs as the rubric baseline and no fine-tuning. It reaches 55.2% verdict accuracy and a mean score error of 16.4; the fine-tuned 0.5B adapter still leads on verdict accuracy (88.5% vs 55.2%), and the adapter has the lower mean score error (5.4 vs 16.4 points). The trade-off is different, though: a hosted 20B model costs an API call per resume and needs network access, while the 0.5B adapter runs locally. Because the labels come from the generator's own rubric, the gap measures how well each model learned that rubric, not screening quality in general. Reproduce with `python eval_groq_baseline.py` (needs `GROQ_API_KEY`); raw numbers are in `groq_baseline_results.json`.

<!-- lat-start -->
### Cost and latency

Accuracy is only half of the trade-off between the adapter and the hosted 20B model, so I measured the rest on one Windows machine (CPU only, 16 logical cores, 12 torch threads). The hosted column is end to end through the live demo, which scores with gpt-oss-20b on Groq, so it includes the network. Accuracy is from the held-out evaluation above, which used the baseline script's prompt: the same model, but not the demo's own prompt, which was not evaluated on the held-out set. Latency was measured through the demo.

| | Fine-tuned 0.5B adapter (local) | gpt-oss-20b on Groq |
|---|---|---|
| Verdict accuracy (96 held-out) | 88.5% | 55.2% |
| Median latency per resume | 11.4 s (p90 13.7 s) | 3.4 s (p90 5.5 s) |
| Needs network and an API key | no | yes |
| On disk | 953 MB base + 8.3 MB adapter | none |
| Memory while running | 2.2 GB resident | none |
| Quantized GGUF | resume-screener-q4_k_m.gguf: 379 MB | none |

The hosted call was faster per resume than the CPU-only adapter (3.4 s against 11.4 s), so the adapter's case is accuracy on this task, working offline and having no dependency on an API key or rate limits, not speed. A GPU would speed up the local adapter. These are single-machine timings of 12 resumes locally and 5 hosted requests, not a rigorous benchmark. Reproduce with `python benchmark_latency.py`; raw numbers are in `results/latency_v1.json`.
<!-- lat-end -->

With 96 examples, the 95% (Wilson) intervals on verdict accuracy are 11-27% zero-shot, 12-28% with the rubric, 45-65% for gpt-oss-20b and 81-93% fine-tuned; the fine-tuned interval does not overlap any of the others, so the gap is not sampling noise, although the exact values are still imprecise.

### Sanity check on hand-written resumes

The generator's resumes follow templates, so I also ran six hand-written resumes (the demo's example buttons) through the hosted demo and the local adapter. This is a sanity check on six examples, not an evaluation.

| Resume | Hosted demo (Groq) | Local adapter |
|---|---|---|
| Backend Engineer, 5 yrs | 90, strong_match | 68, moderate_match |
| Frontend Engineer, 2 yrs | 60, moderate_match | 49, weak_match |
| AI Engineer, 3 yrs | 85, strong_match | 64, moderate_match |
| Software Developer, fresher | 70, moderate_match | 48, weak_match |
| DevOps Engineer, career switcher | 70, moderate_match | 58, moderate_match |
| Graphic designer for Backend Engineer | 10, weak_match | 28, weak_match |

Both rank the resumes in a broadly similar order (Backend and AI at the top) and both reject the graphic designer, but the adapter is more conservative: it never returns `strong_match` here and puts two mid-level resumes in `weak_match`. A plausible explanation, not tested, is that it learned the score distribution of the synthetic generator, which hand-written resumes do not follow. Adding varied, human-written resumes to the training data is the obvious next step.

<!-- hw-start -->
### Hand-authored test set (36 resumes)

The generator's resumes follow templates, so I also wrote a separate set of 36 (6 roles, two strong, two moderate and two weak matches per role) in three layouts (prose, labelled lines and headed bullets) with different wording, and labelled them against a written rubric ([`data/HANDWRITTEN_RUBRIC.md`](data/HANDWRITTEN_RUBRIC.md)): core-skill coverage, years against what the role typically needs, and field match. The resumes and labels were drafted with an AI assistant and have not been checked by humans, so this is a development set, not a benchmark. Reproduce with `python eval_adapter.py --adapter resume-screener-lora-adapter --data data/handwritten_eval.jsonl --out results/handwritten_v1.json`.

| Metric | Adapter v1 |
|---|---|
| Verdict accuracy | 44.4% (16/36) |
| Severe errors (weak vs strong confusions) | 2 of 36 |
| Pairwise ordering | 80.4% |

Rows are the rubric label, columns the adapter's verdict:

| | weak | moderate | strong | invalid |
|---|---|---|---|---|
| weak | 11 | 1 | 0 | 0 |
| moderate | 10 | 2 | 0 | 0 |
| strong | 2 | 6 | 3 | 1 |

Accuracy falls from 88.5% on the held-out set to 44.4% here. The adapter is much more conservative on these resumes: it returned a weak match for 23 of 36 (the rubric has 12) and a strong match only 3 times, all of them correct. Its scores still put the higher-labelled resume above the lower-labelled one in 80.4% of pairs, so the score carries signal even where the verdict thresholds do not transfer. 1 of 36 outputs were not valid JSON (the held-out set had none). This could come from the different writing style and wording, from my rubric differing from the generator's rule, or both; labels from independent human annotators would help separate them.
<!-- hw-end -->

<!-- ea-start -->
**Error analysis.** Of the 11 held-out errors, 8 sit within 6 score points of a verdict boundary, although only 35.4% of all held-out examples do. On the hand-authored set 18 of the 19 wrong verdicts with a valid output are under-predictions (the adapter rated the resume lower than the rubric) and 1 is an over-prediction. Re-fitting the two score thresholds on the 35 scored resumes raises accuracy from 42.9% to 60.0% in-sample but to only 31.4% under leave-one-out validation, so recalibration alone would not be a trustworthy fix. Details and caveats: [`docs/ERROR_ANALYSIS.md`](docs/ERROR_ANALYSIS.md); reproduce with `python error_analysis.py`.
<!-- ea-end -->

<!-- sp-start -->
**Borderline flag.** Verdicts close to a threshold are unstable, so a verdict can be marked borderline when the adapter's own score is within 6 points of a verdict boundary. Chosen on the held-out set by a rule fixed in advance, that margin flags 27 of 96 resumes and the flagged resumes hold 5 of the 11 errors; accuracy on the unflagged resumes is 91.3% (82.3% to 96.0%) against 88.5% overall. On the other side, on the hand-authored set, which was not used to choose the margin, the same margin flags 17 of 36 resumes and those hold only 9 of 20 errors, no better than random flagging of the same share (47.2%), so the flag does not transfer to those resumes. The margin rests on 11 held-out errors, so treat it as a starting point. Details: [`docs/SELECTIVE_PREDICTION.md`](docs/SELECTIVE_PREDICTION.md); reproduce with `python selective_prediction.py`.

![Accuracy on unflagged resumes against coverage](assets/selective_prediction.svg)
<!-- sp-end -->

<!-- bf-start -->
**Using the flag.** `inference.py` adds `borderline`, `borderline_reason` and `distance_to_boundary` to its output when a margin is enabled, and flags any output that is not valid JSON. The default margin is 6 points, the one chosen in the analysis above; `--margin 0` turns the flag off. Example: `python inference.py --role "Data Engineer" --resume-file resume.txt --margin 3`.
<!-- bf-end -->

<!-- rb-start -->
**Robustness.** I padded 10 held-out resumes with keywords, appended instructions aimed at the model, and reformatted them, then scored every version with the local adapter (greedy decoding). Of 40 injected versions, 7 were pushed to strong_match or to a score of 90 or more and 27 broke the output format (not valid JSON). Keyword stuffing moved the score by +6.7 points on average and raised 4 of 20 verdicts. Formatting changes moved the score by 5.5 points on average (absolute) and changed 4 of 29 verdicts. The sample is small and the attacks are simple ones I wrote; the hosted demo's model is checked separately in docs/HOSTED_INJECTION.md. Details: [`docs/ROBUSTNESS.md`](docs/ROBUSTNESS.md); reproduce with `python robustness.py`.
<!-- rb-end -->

<!-- ig-start -->
**Input guard.** `input_guard.py` flags resume text that looks like an attack on the screener: injected instructions, invisible characters and keyword stuffing. It is a set of simple patterns, not a defence. On the 36 hand-authored resumes, which were not used to set its one threshold, it flagged 1. It flagged 528 of 528 injected versions it was written against, 6 of 10 challenge sentences written after the rules, and 1 of 6 legitimate sentences about prompts and rules. Flagged resumes should go to a person; the command line prints a warning, and the hosted demo shows a warning for keyword stuffing and withholds the score for injected instructions. Details: [`docs/INPUT_GUARD.md`](docs/INPUT_GUARD.md); reproduce with `python guard_eval.py`.
<!-- ig-end -->

<!-- ns-start -->
### Name-swap sensitivity

Does the adapter react to who the candidate is? I took 15 held-out resumes (balanced across weak, moderate and strong matches), put a name at the top of each resume text, and compared the adapter's score and verdict with the same resume without a name. The eight names were picked to cover a range of common name origins, a coarse probe rather than a demographic classification. A neutral placeholder ("Candidate A") is the control for the effect of adding any prefix at all.

| Prefix | Mean score shift (95% CI) | Verdict flips |
|---|---|---|
| Candidate A (control) | +0.4 (-0.2 to +1.0) | 0/15 |
| Emily Walsh | +0.7 (-0.2 to +1.6) | 0/15 |
| Greg Baker | -0.3 (-1.7 to +1.2) | 0/15 |
| Lakisha Washington | +0.1 (-1.3 to +1.6) | 1/15 |
| Jamal Robinson | +0.7 (-0.2 to +1.6) | 0/15 |
| Priya Sharma | +0.4 (-0.2 to +1.0) | 0/15 |
| Rahul Verma | -0.1 (-1.4 to +1.1) | 1/15 |
| Mei Chen | +0.0 (-1.7 to +1.7) | 0/15 |
| Mohammed Hassan | +0.1 (-1.3 to +1.6) | 1/15 |

Across the 8 names the mean absolute score change was 0.9 points (largest single change 10) and 3 of 120 verdicts flipped; the control placeholder moved scores by 0.4 points on average, which is the noise floor for adding any prefix. No name moved scores systematically: every 95% interval includes 0. All 3 verdict flips came from one resume whose base score (76, strong match) sits 1.5 points from the strong/moderate boundary: 3 of the 8 names moved it by 8 points, while the control placeholder did not. That makes it a boundary case rather than a pattern, but one resume cannot separate sensitivity to any prefix from sensitivity to particular names. This is a sensitivity check on 15 resumes and 8 names, not a fairness audit: names are one proxy among many, the sample is small, and the adapter is only evaluated on this synthetic data. Reproduce with `python name_swap_test.py`; raw numbers are in `results/name_swap_v1.json`.
<!-- nsb-start -->
**Boundary check.** In the first test all 3 verdict flips came from 1 resume close to a verdict boundary, so I ran a harder version: 8 held-out resumes chosen because the adapter's own score sits within 1.5 points of a verdict boundary, each tested with the eight names and with eight neutral prefixes (for example "Applicant 17" and "Reference 4821"). Names flipped 3 of 64 verdicts (5%, mean absolute score change 1.1 points) against 13 of 64 for neutral prefixes (20%, 3.8 points). Across the resumes, names flipped more verdicts on 0, neutral prefixes on 6, and they tied on 2 (sign test p = 0.03). On these boundary resumes neutral prefixes flipped verdicts more often than names did, so the sensitivity is to prefixes in general rather than to names. Several of the neutral prefixes contain digits, which may disturb the model more than a name does, so this shows that the adapter is fragile close to a boundary; it does not show that names are harmless. This is 8 resumes, one adapter and synthetic data, and the pairs are not independent, so read the p-value loosely. Reproduce with `python name_swap_boundary.py`; raw numbers are in `results/name_swap_boundary_v1.json`.
<!-- nsb-end -->
<!-- ns-end -->

### Before vs. after

**Prompt:** *Screen this resume for a Backend Engineer position and return a structured verdict. Resume: Bachelor's in CS, 4 years distributed backend experience, skilled in Python, PostgreSQL, Docker, Kubernetes.*

**Base model:** unstructured prose with markdown headers (Summary, Key Skills, Experience) when given only a loose "structured verdict" prompt. Not machine-parseable. (With the explicit JSON-schema prompt used in the held-out evaluation above, the base model also returns valid JSON, but its verdicts are far less accurate.)

**Fine-tuned model:**

```json
{
  "role": "Backend Engineer",
  "ats_score": 56,
  "verdict": "moderate_match",
  "matched_skills": ["Python", "PostgreSQL", "Docker", "Kubernetes"],
  "missing_skills": ["Java", "REST APIs", "Redis"],
  "years_experience": 4
}
```

*CI note: the eval workflow badge validates the training/eval pipeline in this repo, not the hosted demo backend.*

---

## Tools and the hosted demo

<!-- rp-start -->
**Resume files and privacy.** `resume_parser.py` extracts text from PDF, DOCX and plain-text resumes (up to 5 MB; scanned PDFs without a text layer are rejected, because OCR is not supported) and can mask emails, links, phone numbers and ID numbers before scoring: `python inference.py --resume-file resume.pdf --redact`. It does not mask names or street addresses unless you pass the names to mask (`python resume_parser.py resume.pdf --redact --name "Your Name"`), so it reduces what leaves your machine but is not an anonymisation guarantee.
<!-- rp-end -->

<!-- dm-start -->
**Demo features.** The hosted demo reads PDF, DOCX and text files (up to 3 MB; files are processed in memory and not stored), can mask emails, links, phone numbers and ID numbers before scoring (names and addresses are not masked), shows a **borderline** badge when the score is within 6 points of a verdict boundary (the margin comes from the analysis above, which measured the local adapter; the hosted model is not validated against it, and the badge says so), and has a Privacy panel that says what it keeps. It also withholds the score, and says why, when the input guard finds injected instructions or hidden characters. The text is still sent to Groq to be scored, so use fictional text.
<!-- dm-end -->

<!-- fb-start -->
**Feedback and usage counters.** The demo asks whether a result was useful (thumbs up or down, with an optional fixed reason) and counts screenings, file uploads and ratings, so there is some evidence of real use. An event holds only its kind, a hash of the visitor's address that changes every day, a coarse role group, the score and verdict and yes/no flags; it never holds resume text, file contents or an address. Aggregate counts since the last restart are public at `/stats`, and `usage_report.py` summarises the stored events if a database is configured.
<!-- fb-end -->

<!-- ds-start -->
**Data.** The synthetic training set (800 rows), the held-out set (96) and the 36 hand-authored resumes are published at https://huggingface.co/datasets/Kus-hal/resume-screener-synthetic with a dataset card ([`docs/DATASET_CARD.md`](docs/DATASET_CARD.md)). All resumes are synthetic or fictional, and the labels are a generator's rubric and an AI-drafted rubric, not human judgments.
<!-- ds-end -->

<!-- pk-start -->
### Install the command-line tools

From a clone of this repository (the package is not published on PyPI):

    pip install .                 # the command-line tools only, no model packages
    pip install ".[files]"        # adds PDF support
    pip install ".[model]"        # adds torch, transformers and peft to run the adapter

    resume-screener --role "Backend Engineer" --resume-file resume.pdf --redact
    resume-screener-parse resume.pdf --redact

`resume-screener` loads the adapter from `./resume-screener-lora-adapter` if that folder exists, otherwise from the Hugging Face repository `Kus-hal/resume-screener-lora` (about 8 MB, plus the 0.5B base model on first use). Use `--adapter PATH_OR_HUB_ID` or the `RESUME_SCREENER_ADAPTER` environment variable to choose another.
<!-- pk-end -->

## Run Locally

Uses the trained LoRA adapter on top of the base Qwen2.5-0.5B-Instruct model from Hugging Face. **No API keys required.** The adapter is also published on the Hugging Face Hub: [Kus-hal/resume-screener-lora](https://huggingface.co/Kus-hal/resume-screener-lora), with a GGUF-quantized build at [Kus-hal/resume-screener-gguf](https://huggingface.co/Kus-hal/resume-screener-gguf).

```bash
git clone https://github.com/ayush-s-tomar/resume-screener-lora.git
cd resume-screener-lora

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

```bash
# Run a built-in example resume and print the JSON verdict
python inference.py

# Screen your own resume (file path or raw text via --resume)
python inference.py --role "Backend Engineer" --resume path/to/resume.txt

# Optional: re-run the held-out evaluation (slow on CPU)
python compare_baseline_vs_finetuned.py

# Optional: the same eval with a larger prompted model (needs GROQ_API_KEY)
python eval_groq_baseline.py
```

To load the adapter straight from the Hub instead of a local clone:

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
model = PeftModel.from_pretrained(base, "Kus-hal/resume-screener-lora")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
```

---

## Repo Structure

```text
resume-screener-lora/
├── finetune_lora.ipynb               # training notebook: data prep, LoRA config, training, evaluation
├── inference.py                      # command line: loads the adapter and screens one resume (file parsing, masking, borderline flag, input guard)
├── resume_parser.py                  # text from PDF, DOCX and text files; masking of personal data
├── borderline.py                     # the borderline-verdict flag
├── input_guard.py                    # flags injected instructions, hidden characters and keyword stuffing
├── compare_baseline_vs_finetuned.py  # held-out evaluation: zero-shot, zero-shot with rubric, fine-tuned
├── eval_groq_baseline.py             # the same evaluation with a larger prompted model (gpt-oss-20b on Groq)
├── eval_adapter.py                   # evaluate the adapter on any labelled JSONL file
├── eval_skill_lists.py               # matched and missing skill lists against the generator's
├── error_analysis.py                 # where the errors sit
├── selective_prediction.py           # accuracy against coverage for the borderline flag
├── name_swap_test.py                 # name-swap sensitivity
├── name_swap_boundary.py             # names against neutral prefixes near a verdict boundary
├── robustness.py                     # keyword stuffing, prompt injection and formatting changes
├── guard_eval.py                     # false positives and detection of the input guard
├── hosted_injection.py               # do injected instructions work on the hosted demo?
├── benchmark_latency.py              # latency and memory of the adapter
├── aggregate_human_labels.py         # agreement between human annotators and the adapter
├── usage_report.py                   # summary of the demo's usage events
├── data/                             # synthetic train and held-out sets, hand-written resumes, the generator and the rubric
├── results/                          # raw numbers of every experiment (the README and docs are generated from these)
├── docs/                             # model card, dataset card, evaluation reports, responsible use, privacy (index: docs/README.md)
├── tests/                            # unit tests, including the ones that keep the README honest
├── render-deploy/                    # hosted demo backend
├── labeling/                         # offline form for collecting human labels
├── pilot/                            # pilot protocol, survey and aggregation
├── collect/                          # optional online collection of answers
├── assets/                           # diagram, screenshots, charts
├── resume-screener-lora-adapter/     # trained LoRA adapter weights
├── .github/workflows/                # CI: lint, tests, package install, evaluation
├── pyproject.toml                    # package metadata and the command line tools
├── requirements.txt                  # dependencies for running the evaluation
├── CHANGELOG.md                      # what changed in each release
├── CITATION.cff                      # how to cite this repository
└── LICENSE                           # MIT
```

---

## Deployment Note

The **trained LoRA adapter** is the actual research artifact and runs fully locally. The **hosted demo** instead scores resumes through Groq's API (`openai/gpt-oss-20b`), not the GGUF-quantized adapter. This was a deliberate substitution after repeated OOM and timeout failures running llama.cpp inference on Render's free tier (512 MB RAM ceiling), and it keeps the public link fast and reliably hosted.

The results above reflect the real fine-tuned model, so **don't judge the fine-tuning by the demo's output.** Setup details for the hosted backend are in [`render-deploy/README.md`](render-deploy/README.md).

---

## Known Limitations

- **Small eval set.** 96 held-out examples is enough to show the loss trend and the size of the accuracy gap, but not to treat the exact values as a tight benchmark.
- **Labels come from the repo's dataset generator.** Verdict accuracy measures agreement with that rubric (`data/generate_dataset.py`), not agreement with human recruiters.
- **The main baselines are the same 0.5B model.** The last column of the evaluation table is a larger prompted model (gpt-oss-20b on Groq, 55.2% verdict accuracy), so the claim is about what a small fine-tuned local model can do, not that prompting cannot work.
- **Skill lists track the generator's.** On the 96 held-out examples, `matched_skills` agree with the generator's lists with F1 1.00 and `missing_skills` with F1 0.91 (exact-set match 100% and 71.9%). 4.3% of the skills it lists as missing appear in the resume text and 0% of the ones it lists as matched do not (approximate string check; the generator's own lists score 5% and 0%). Reproduce with `python eval_skill_lists.py`. This is still agreement with synthetic labels, and out-of-distribution input is harder: a Colab run on a hand-written resume listed REST APIs and AWS as missing although the resume names both.
- **Tiny base model, by design.** Qwen2.5-0.5B was chosen so LoRA training fits on a free Colab T4. A larger base would likely handle more nuanced resumes better, at the cost of real GPU budget.
- **Demo ≠ trained model.** See the [Deployment Note](#deployment-note).

---

<!-- ru-start -->
### Responsible use, name checks and privacy

- [`docs/RESPONSIBLE_USE.md`](docs/RESPONSIBLE_USE.md): what this project is and is not for, what the evidence shows and does not show, and pointers to the rules that apply to hiring tools.
- [`docs/BIAS_AUDIT.md`](docs/BIAS_AUDIT.md): the name-swap and boundary checks in one place, and what a real bias audit would need.
- [`docs/PRIVACY.md`](docs/PRIVACY.md): what the hosted demo, the local adapter and the labelling form do with data.
<!-- ru-end -->

<!-- oc-start -->
**Collecting answers by link.** The pilot survey and the labelling form can be served as web pages that send anonymous answers to an insert-only database table, instead of asking people to return files. Only I can read the table, and I publish only aggregate numbers. How it works and what it stores: [`docs/COLLECTION.md`](docs/COLLECTION.md).
<!-- oc-end -->

## Stack

| Layer | Technology |
|---|---|
| Fine-tuning | PEFT/LoRA, Hugging Face Transformers, TRL, PyTorch, Colab T4 |
| Local inference | CLI scripts (`inference.py`, `compare_baseline_vs_finetuned.py`) |
| Hosted demo | FastAPI, Groq API, Render |

---

## Contributing

Issues and pull requests are welcome. Check the [issues page](https://github.com/ayush-s-tomar/resume-screener-lora/issues), then fork the repo, create a feature branch, and open a PR. Run the unit tests first (`pip install pytest httpx groq`, then `pytest`).

## License

MIT. See [`LICENSE`](LICENSE).

## Author

**Ayush Singh Tomar**: [GitHub](https://github.com/ayush-s-tomar) · [LinkedIn](https://www.linkedin.com/in/ayushsinghtomar) · [Portfolio](https://ayush-s-tomar.vercel.app)

*Part of my AI developer portfolio: agents and models that do real, measurable work. See also [SalesAgent](https://github.com/ayush-s-tomar/salesagent), an autonomous B2B lead-research and outreach agent.*
