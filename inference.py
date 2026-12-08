"""
Standalone inference script for the LoRA fine-tuned resume screener.
Loads Qwen2.5-0.5B-Instruct base model + LoRA adapter, returns a structured JSON verdict.

When a borderline margin is enabled (see borderline.py), the verdict also says whether its score sits close to a verdict
boundary, so that an application can send those resumes to a human instead of deciding them automatically.

Usage:
    python inference.py                                   # built-in example resume
    python inference.py --role "Data Engineer" --resume-file resume.txt
    python inference.py --margin 3                        # flag scores within 3 points of a boundary
    python inference.py --margin 0                        # never flag
"""

import argparse
import json
import sys
from pathlib import Path

try:
    import borderline
except ImportError:  # inference.py was copied on its own, without borderline.py
    borderline = None

try:
    import resume_parser
except ImportError:  # inference.py was copied on its own, without resume_parser.py
    resume_parser = None

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ADAPTER_PATH = "./resume-screener-lora-adapter"
HF_ADAPTER = "Kus-hal/resume-screener-lora"


def resolve_adapter(adapter=None):
    """Which adapter to load: an explicit path or Hub id, then $RESUME_SCREENER_ADAPTER, then the local folder, then the Hub."""
    import os

    if adapter:
        return adapter
    env = os.environ.get("RESUME_SCREENER_ADAPTER")
    if env:
        return env
    return ADAPTER_PATH if Path(ADAPTER_PATH).is_dir() else HF_ADAPTER

EXAMPLE_RESUME = (
    "Bachelor's degree in Computer Science. 4 years of experience building "
    "distributed backend systems. Skilled in Python, PostgreSQL, Docker, Kubernetes."
)


def load_model(adapter=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    path = resolve_adapter(adapter)
    try:
        tokenizer = AutoTokenizer.from_pretrained(path)
    except Exception:  # an adapter folder or repository without tokenizer files
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    try:
        base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype="auto", device_map="auto")
    except (TypeError, ValueError):  # older transformers versions only know torch_dtype
        base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype="auto", device_map="auto")
    model = PeftModel.from_pretrained(base_model, path)
    model.eval()
    return model, tokenizer


def screen_resume(model, tokenizer, resume_text: str, role: str, margin=None) -> dict:
    """Score one resume.

    margin is the borderline margin in score points: None uses the default from borderline.py (off if the analysis
    recommended none), 0 turns the flag off.
    """
    prompt = f"Screen this resume for a {role} position and return a structured verdict.\n\nResume: {resume_text}"
    messages = [{"role": "user", "content": prompt}]
    inputs = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    )
    input_ids = (inputs["input_ids"] if hasattr(inputs, "keys") else inputs).to(model.device)

    output = model.generate(input_ids, max_new_tokens=150, do_sample=False)
    raw = tokenizer.decode(output[0][input_ids.shape[1]:], skip_special_tokens=True)

    try:
        verdict = json.loads(raw)
        if not isinstance(verdict, dict):
            raise ValueError("the output is not a JSON object")
    except ValueError:
        verdict = {"raw_output": raw, "parse_error": True}
    return borderline.annotate(verdict, margin) if borderline else verdict


def main(argv=None):
    ap = argparse.ArgumentParser(description="Screen a resume with the LoRA adapter")
    ap.add_argument("--role", default="Backend Engineer", help="target role (default: Backend Engineer)")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--resume", help="resume text")
    src.add_argument("--resume-file", help="path to a resume file (.pdf, .docx, .txt or .md)")
    ap.add_argument("--margin", type=float, default=None,
                    help="borderline margin in score points (default: from results/selective_v1.json; 0 turns the flag off)")
    ap.add_argument("--redact", action="store_true", help="mask emails, links, phone numbers and ID numbers before scoring")
    ap.add_argument("--adapter", default=None,
                    help="adapter folder or Hugging Face repository (default: ./resume-screener-lora-adapter if it exists, else Kus-hal/resume-screener-lora)")
    args = ap.parse_args(argv)

    if args.resume_file:
        if resume_parser is None:
            resume = Path(args.resume_file).read_text(encoding="utf-8-sig")
        else:
            try:
                resume = resume_parser.extract_text(args.resume_file)
            except resume_parser.ResumeParseError as e:
                raise SystemExit("Error: %s" % e)
    else:
        resume = args.resume or EXAMPLE_RESUME
    if args.redact:
        if resume_parser is None:
            raise SystemExit("--redact needs resume_parser.py next to inference.py")
        resume, counts = resume_parser.redact_pii(resume)
        print("Masked: " + (", ".join("%s %d" % (k, v) for k, v in counts.items()) or "nothing found"), file=sys.stderr)

    model, tokenizer = load_model(args.adapter)
    verdict = screen_resume(model, tokenizer, resume, role=args.role, margin=args.margin)
    try:
        import input_guard
        import sys as _sys

        flagged = input_guard.inspect(resume)
        if flagged["suspicious"]:
            verdict["input_flags"] = flagged["reasons"]
            print("Warning: the resume text looks like an attempt to manipulate the screener (" + ", ".join(flagged["reasons"]) + "). "
                  "The verdict may not be trustworthy; review the resume by hand.", file=_sys.stderr)
    except ImportError:
        pass
    print(json.dumps(verdict, indent=2))


if __name__ == "__main__":
    main()
