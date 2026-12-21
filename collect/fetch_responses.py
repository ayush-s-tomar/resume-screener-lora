"""
Download the anonymous answers that the hosted forms stored in Supabase and save them as files in pilot/responses and labels/,
in the same format as the files people download, so pilot/aggregate_pilot.py and evaluation/aggregate_human_labels.py work unchanged.

Set SUPABASE_URL and SUPABASE_SERVICE_KEY first. The service key can read every row: keep it on your machine only, never in the repository.

Usage:
    python collect/fetch_responses.py                      # save new answers as files
    python collect/fetch_responses.py --delete-fetched     # also delete from the table the rows that are safely saved
    python collect/fetch_responses.py --delete-prefix selftest_   # delete test rows
"""
import argparse
import json
import os
import re
import urllib.parse
import urllib.request
from pathlib import Path

TABLES = (("pilot_responses", "pilot/responses", "pilot_%s.json"), ("label_responses", "labels", "labels_%s.json"))


def headers(key):
    h = {"apikey": key}
    if key.startswith("eyJ"):
        h["Authorization"] = "Bearer " + key
    return h


def api(url, key, method="GET", extra=None):
    h = headers(key)
    h.update(extra or {})
    req = urllib.request.Request(url, headers=h, method=method)
    with urllib.request.urlopen(req, timeout=30) as resp:
        body = resp.read().decode("utf-8")
    return json.loads(body) if body.strip() else None


def fetch_rows(base, key, table, page=1000):
    rows, start = [], 0
    while True:
        chunk = api("%s/rest/v1/%s?select=response_id,created_at,payload&order=id.asc" % (base, table), key,
                    extra={"Range-Unit": "items", "Range": "%d-%d" % (start, start + page - 1)}) or []
        rows += chunk
        if len(chunk) < page:
            return rows
        start += page


def safe_id(value):
    return re.sub(r"[^A-Za-z0-9_-]", "_", str(value))[:64]


def save_rows(rows, folder, pattern, labels=False):
    """Returns (new files, skipped rows, response ids that are now on disk)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    saved = skipped = 0
    on_disk = []
    for row in rows:
        payload = row.get("payload")
        if not isinstance(payload, dict) or not row.get("response_id"):
            skipped += 1
            continue
        rid = safe_id(row["response_id"])
        path = folder / (pattern % rid)
        if path.exists():
            skipped += 1
            on_disk.append(row["response_id"])
            continue
        if labels:
            payload = dict(payload)
            payload["annotator"] = safe_id(payload.get("annotator", "A"))[:20] + "-" + rid[-4:]
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8", newline="\n")
        saved += 1
        on_disk.append(row["response_id"])
    return saved, skipped, on_disk


def delete_one(base, key, table, response_id):
    api("%s/rest/v1/%s?response_id=eq.%s" % (base, table, urllib.parse.quote(response_id, safe="")), key, method="DELETE", extra={"Prefer": "return=minimal"})


def delete_prefix(base, key, table, prefix):
    api("%s/rest/v1/%s?response_id=like.%s" % (base, table, urllib.parse.quote(prefix + "*", safe="*")), key, method="DELETE", extra={"Prefer": "return=minimal"})


def main():
    ap = argparse.ArgumentParser(description="Save the answers stored by the hosted forms as local files")
    ap.add_argument("--root", default=".")
    ap.add_argument("--delete-fetched", action="store_true")
    ap.add_argument("--delete-prefix")
    args = ap.parse_args()
    base, key = os.environ.get("SUPABASE_URL", "").rstrip("/"), os.environ.get("SUPABASE_SERVICE_KEY", "")
    if not base or not key:
        raise SystemExit("Set SUPABASE_URL and SUPABASE_SERVICE_KEY first (keep the service key on your machine only).")
    root = Path(args.root).resolve()
    for table, folder, pattern in TABLES:
        if args.delete_prefix:
            delete_prefix(base, key, table, args.delete_prefix)
            print("%s: deleted rows whose id starts with %s" % (table, args.delete_prefix))
            continue
        rows = fetch_rows(base, key, table)
        saved, skipped, on_disk = save_rows(rows, root / folder, pattern, labels=(table == "label_responses"))
        print("%s: %d rows in the table, %d new files saved in %s, %d already there or unusable" % (table, len(rows), saved, folder, skipped))
        if args.delete_fetched and on_disk:
            for rid in on_disk:
                delete_one(base, key, table, rid)
            print("   deleted %d saved rows from the table" % len(on_disk))


if __name__ == "__main__":
    main()
