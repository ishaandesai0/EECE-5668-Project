"""Sanity-check data/prompts/prompts.jsonl after every rebuild.

Usage:
  python src/prompts/check_prompts.py [path/to/prompts.jsonl]

Exits with an error if anything FAILs. Checks:
  - 300 rows, 100 per category (qa / email / story), unique prompt_ids
  - human_words matches the real word count and sits inside the filter range
  - no URL_n placeholders (HC3 replaces links with these; models can't see them)
  - no leftover tokenization artifacts in the human text ("do n't", "word .",
    spaced curly quotes, "<newline>") -- qa and story must be 0; email may have a
    couple, because real people type "check ." and the script shouldn't "fix" that
  - no leftover email encoding codes ("=20", "=01")
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

PATH = Path(sys.argv[1] if len(sys.argv) > 1 else "data/prompts/prompts.jsonl")
EXPECTED = {"qa": 100, "email": 100, "story": 100}
WORD_RANGE = {"qa": (60, 400), "email": (60, 400), "story": (150, 800)}
EMAIL_TYPO_TOLERANCE = 2   # genuine human typos like "check ."

CHECKS = {
    "URL_n placeholder":      (lambda t: bool(re.search(r"URL_\d+", t)), 0),
    "split contraction":      (lambda t: bool(re.search(r" n't\b", t)), None),
    "space before . or ,":    (lambda t: bool(re.search(r"\w [.,](\s|$|\")", t)), None),
    "spaced curly quote":     (lambda t: bool(re.search(r"\u201c |\s\u201d| \u2019 ?(s|t|d|ll|re|ve|m)\b", t)), None),
    "<newline> token":        (lambda t: "<newline>" in t, 0),
    "email encoding (=20)":   (lambda t: "=20" in t or "=01" in t, 0),
}

rows = [json.loads(line) for line in open(PATH, encoding="utf-8")]
failures = []

def fail(msg):
    failures.append(msg)
    print("  FAIL:", msg)

print(f"{PATH}: {len(rows)} rows")

counts = Counter(r["category"] for r in rows)
if dict(counts) != EXPECTED:
    fail(f"category counts {dict(counts)} != {EXPECTED}")
if len({r["prompt_id"] for r in rows}) != len(rows):
    fail("duplicate prompt_ids")

for r in rows:
    n = len(r["human_reference"].split())
    lo, hi = WORD_RANGE[r["category"]]
    if r["human_words"] != n:
        fail(f"{r['prompt_id']}: human_words={r['human_words']} but actual={n}")
    if not lo <= n <= hi:
        fail(f"{r['prompt_id']}: {n} words outside {lo}-{hi}")

print(f"\n{'check':24}{'qa':>8}{'email':>8}{'story':>8}")
for name, (test, limit) in CHECKS.items():
    hits = {c: [r["prompt_id"] for r in rows
                if r["category"] == c and test(r["prompt"] + "\n" + r["human_reference"])]
            for c in EXPECTED}
    print(f"{name:24}" + "".join(f"{len(hits[c]):>8}" for c in EXPECTED))
    for c, ids in hits.items():
        allowed = limit if limit is not None else (EMAIL_TYPO_TOLERANCE if c == "email" else 0)
        if len(ids) > allowed:
            fail(f"{name}: {len(ids)} {c} rows (allowed {allowed}), e.g. {ids[:5]}")

print("\nRESULT:", "FAILED" if failures else "all checks passed")
sys.exit(1 if failures else 0)
