"""
Takes the two screenshots used on the README front page from the live demo:
assets/demo-screenshot.png (a normal result) and assets/demo-attack.png (the demo refusing an injected instruction).
It uses a fictional resume.

Usage (needs: pip install playwright, then: python -m playwright install chromium):
    python docs/capture_screenshots.py [--url URL]
"""
import argparse
from pathlib import Path

RESUME = (
    "Priya Nair\n"
    "Backend developer, 4 years of experience\n\n"
    "Skills: Python, FastAPI, PostgreSQL, Docker, Redis, Git\n\n"
    "Experience\n"
    "- Built and maintained REST APIs serving 2M requests a day (Python, FastAPI)\n"
    "- Designed PostgreSQL schemas and tuned slow queries\n"
    "- Containerised services with Docker and wrote CI pipelines\n\n"
    "Education\n"
    "B.Tech Information Technology, 2021\n"
)


def main():
    ap = argparse.ArgumentParser(description="Capture the demo screenshots")
    ap.add_argument("--url", default="https://resume-screener-finetune.onrender.com")
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    (root / "assets").mkdir(exist_ok=True)
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 1000})
        page.goto(args.url, wait_until="domcontentloaded", timeout=120000)
        page.wait_for_selector("#resume", timeout=120000)
        page.fill("#role", "Backend Engineer")
        page.fill("#resume", RESUME)
        page.click("#btn")
        page.wait_for_selector("#out:not([hidden])", timeout=120000)
        page.wait_for_timeout(1500)
        page.screenshot(path=str(root / "assets" / "demo-screenshot.png"), full_page=True)
        print("wrote assets/demo-screenshot.png")
        page.click("#attackBtn")
        page.wait_for_function("document.getElementById('out').hidden === true", timeout=60000)
        page.wait_for_timeout(5000)
        page.screenshot(path=str(root / "assets" / "demo-attack.png"), full_page=False)
        print("wrote assets/demo-attack.png")
        browser.close()


if __name__ == "__main__":
    main()
