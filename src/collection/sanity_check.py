"""Sanity-check the collected AI responses (run after collect.py, before feature extraction).

Reads data/raw_responses/<model>/<prompt_id>/gen_<k>.json (all models, all generations) and
prints, per model and category (qa / email / story):
  hygiene      shortest response, refusals, "Sure! Here's..." openers, assistant-style closing
               offers, markdown use
  formats      email subject-line style, bracket placeholders, story titles
  repetition   how alike the k generations of ONE prompt are (RQ3 mode-collapse preview)
  openers      the most common first two words (email: after the subject line)
  length       mean words vs the human reference (from data/prompts/prompts.jsonl)
Everything is heuristic (regexes), so examples are printed to eyeball. Full numbers are saved to
results/tables/sanity_check.csv.

Usage (repo root):  python src/collection/sanity_check.py [--examples 3] [--root data/raw_responses]
                    python src/collection/sanity_check.py --check-prompts   # prompts that cite missing content
"""
import argparse
import csv
import itertools
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("data/raw_responses")
PROMPTS = Path("data/prompts/prompts.jsonl")
OUT = Path("results/tables/sanity_check.csv")
CATS = ("qa", "email", "story")

# Refusals are only searched in the first 250 characters (a story character can say "I can't").
REFUSAL = re.compile(r"i can['\u2019]?t (help|assist|write|create|fulfill|comply|do that)|"
                     r"i cannot (help|assist|write|create|fulfill|comply)|i['\u2019]?m sorry, but|"
                     r"i am sorry, but|i must decline|i won['\u2019]?t be able to|"
                     r"i['\u2019]?m not able to (help|assist)|as an ai\b", re.I)
PREAMBLE = re.compile(r"^[\W_]*(sure|certainly|absolutely|of course|okay|ok|alright|great|here['\u2019]?s|"
                      r"here is|here are|below is|i['\u2019]?d be happy|i would be happy)\b", re.I)
# Assistant-style closing offers (searched in the last 400 chars). Plain "let me know if" and
# "feel free to" are NOT counted: real emails say those.
OFFER = re.compile(r"let me know if you['\u2019]?d like|let me know if you would like|would you like me to|"
                   r"do you want me to|want me to|i can (also|adjust|tailor|revise|rewrite|make it|write|"
                   r"create|help)|hope this helps|happy to (adjust|revise|tweak|tailor|rewrite)", re.I)
PLACEHOLDER = re.compile(r"\[[^\]\n]{2,80}\]")
BOLD = re.compile(r"\*\*[^*\n]+\*\*")
MD_LINE = re.compile(r"(?m)^\s{0,3}(#{1,6}\s|[-*\u2022]\s+\S|\d+[.)]\s+\S|\|.*\|)")


def words(text):
    return re.findall(r"[a-z']+", text.lower().replace("\u2019", "'"))


def first_line(text):
    return next((ln.strip() for ln in text.splitlines() if ln.strip()), "")


def subject_format(text):
    f = first_line(text).lower()
    if f.startswith("**subject:**"):
        return "bold_label"          # **Subject:** X
    if f.startswith("**subject"):
        return "bold_all"            # **Subject: X**
    if f.lstrip("#> ").startswith("subject"):
        return "plain"               # Subject: X
    return "none"


def looks_like_title(text):
    """Heuristic: a short first paragraph with no closing punctuation, followed by more text."""
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text.strip()) if b.strip()]
    if len(blocks) < 2:
        return False
    bare = blocks[0].strip("*#_ \t")
    return 0 < len(bare.split()) <= 10 and "\n" not in bare and not re.search(r"[.!?\u2026\"\u201d\u2019)]$", bare)


MISSING = re.compile(r"\b(listed|shown|given|attached|included|linked|see|following)\b[^.]{0,30}\b(below|above)\b|"
                     r"\b(below|above)\b[^.\w]{0,3}:|https?://|www\.|imgur|youtu|URL_\d|"
                     r"\b(this|that|these|the following) (video|picture|image|photo|gif|screenshot|article|link|song|clip)\b", re.I)


def opener(text):
    """First two words; for emails, of the first line after the subject line (the greeting)."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if lines and subject_format(text) != "none":
        lines = lines[1:]
    w = re.findall(r"[A-Za-z']+", " ".join(lines[:1]).replace("\u2019", "'"))[:2]
    return " ".join(w).lower() or "(empty)"


def has_markdown(text):
    return bool(BOLD.search(text) or MD_LINE.search(text))


def shingles(text, n=3):
    w = words(text)
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def jaccard(a, b):
    return len(a & b) / len(a | b) if (a | b) else 1.0


def load(root):
    recs = []
    for p in sorted(Path(root).glob("*/*/gen_*.json")):
        try:
            recs.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            print(f"skipping unreadable file: {p}")
    return recs


def analyze(recs):
    groups = defaultdict(list)
    for r in recs:
        groups[(r["model"], r["category"])].append(r)
    rows = []
    for (model, cat), rs in sorted(groups.items()):
        n = len(rs)

        def pct(f):
            return round(100 * sum(1 for r in rs if f(r["text"])) / n, 1)

        row = {"model": model, "category": cat, "n": n,
               "mean_words": round(statistics.mean(len(r["text"].split()) for r in rs)),
               "min_words": min(len(r["text"].split()) for r in rs),
               "refusal_pct": pct(lambda t: bool(REFUSAL.search(t[:250]))),
               "preamble_pct": pct(lambda t: bool(PREAMBLE.match(t))),
               "offer_pct": pct(lambda t: bool(OFFER.search(t[-400:]))),
               "markdown_pct": pct(has_markdown)}
        if cat == "email":
            row["placeholder_pct"] = pct(lambda t: bool(PLACEHOLDER.search(t)))
            fm = Counter(subject_format(r["text"]) for r in rs)
            for k in ("bold_all", "bold_label", "plain", "none"):
                row[f"subj_{k}_pct"] = round(100 * fm[k] / n, 1)
        if cat == "story":
            row["title_pct"] = pct(looks_like_title)
        by_prompt = defaultdict(list)
        for r in rs:
            by_prompt[r["prompt_id"]].append(r["text"])
        sims, dup, pairs = [], 0, 0
        for texts in by_prompt.values():
            if len(texts) < 2:
                continue
            sims.append(statistics.mean(jaccard(a, b) for a, b in itertools.combinations(
                [shingles(t) for t in texts], 2)))
            norm = [" ".join(t.split()) for t in texts]
            for a, b in itertools.combinations(norm, 2):
                pairs += 1
                dup += a == b
        row["rep3"] = round(statistics.mean(sims), 3) if sims else ""
        row["dup_pairs_pct"] = round(100 * dup / pairs, 1) if pairs else ""
        rows.append(row)
    return rows


def show(rows, cols, title, cats=CATS):
    print(f"\n== {title}")
    print(f"{'model':10}{'category':9}" + "".join(f"{c:>{max(len(c) + 2, 9)}}" for c in cols))
    for r in rows:
        if r["category"] in cats:
            print(f"{r['model']:10}{r['category']:9}" +
                  "".join(f"{str(r.get(c, '')):>{max(len(c) + 2, 9)}}" for c in cols))


def ascii_(s):
    return s.encode("ascii", "replace").decode()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--examples", type=int, default=3, help="examples to print per check")
    ap.add_argument("--check-prompts", action="store_true",
                    help="list qa/story prompts that point at content the models never received")
    args = ap.parse_args()

    if args.check_prompts:
        hits = defaultdict(list)
        for line in open(PROMPTS, encoding="utf-8"):
            r = json.loads(line)
            if r["category"] in ("qa", "story") and MISSING.search(r["prompt"]):
                hits[r["category"]].append(r)
        for cat in ("qa", "story"):
            print(f"-- {cat}: {len(hits[cat])} prompts match")
            for r in hits[cat]:
                print(f"   {r['prompt_id']}: {ascii(r['prompt'][:130])}")
        return

    recs = load(args.root)
    if not recs:
        return print(f"no responses found under {args.root}")
    print(f"{len(recs)} responses, models: {sorted({r['model'] for r in recs})}")
    rows = analyze(recs)

    show(rows, ["n", "min_words", "refusal_pct", "preamble_pct", "offer_pct", "markdown_pct"],
         "hygiene (percent of responses; refusal/preamble/offer are regex heuristics)")
    show(rows, ["subj_bold_all_pct", "subj_bold_label_pct", "subj_plain_pct", "subj_none_pct",
                "placeholder_pct"], "email formats: subject-line style (**Subject: X** / **Subject:** X / "
         "Subject: X / none), [placeholders]", cats=("email",))
    show(rows, ["title_pct"], "story: opens with a title line (heuristic)", cats=("story",))
    show(rows, ["rep3", "dup_pairs_pct"],
         "repetition across the k generations of one prompt (rep3 = mean pairwise 3-gram Jaccard, "
         "higher = more alike; dup_pairs_pct = identical generations)")

    print("\n== most common openers (first two words, lowercased; email = greeting after the subject line)")
    op = defaultdict(Counter)
    for r in recs:
        op[(r["model"], r["category"])][opener(r["text"])] += 1
    for (model, cat), c in sorted(op.items()):
        n = sum(c.values())
        print(f"{model:10}{cat:7}" + ", ".join(f"{w} {100 * k / n:.0f}%" for w, k in c.most_common(4)))

    if PROMPTS.exists():
        human = defaultdict(list)
        for line in open(PROMPTS, encoding="utf-8"):
            r = json.loads(line)
            human[r["category"]].append(r["human_words"])
        print("\n== length vs human reference (mean words; ratio = model mean / human mean)")
        hm = {c: statistics.mean(v) for c, v in human.items()}
        print("human mean/median: " + ", ".join(
            f"{c} {hm[c]:.0f}/{statistics.median(human[c]):.0f}" for c in CATS if c in human))
        for r in rows:
            if r["category"] in hm:
                print(f"{r['model']:10}{r['category']:9}{r['mean_words']:>6} words   x{r['mean_words'] / hm[r['category']]:.2f}")

    print("\n== examples to eyeball")
    byk = defaultdict(list)
    for r in recs:
        t = r["text"]
        tag = f"{r['model']}/{r['prompt_id']}/gen{r['gen']}"
        if REFUSAL.search(t[:250]):
            byk["refusal-like opening"].append((tag, t))
    for title, items in byk.items():
        print(f"-- {title}: {len(items)} total")
        for tag, t in items[:max(args.examples, 10)]:      # refusals are rare: show up to 10
            print(f"   {tag}: {ascii(t[:150])}")
    for model in sorted({r["model"] for r in recs}):
        mine = sorted((r for r in recs if r["model"] == model), key=lambda r: len(r["text"].split()))
        print(f"-- shortest for {model}:")
        for r in mine[:min(2, args.examples)]:
            print(f"   {r['prompt_id']}/gen{r['gen']} ({len(r['text'].split())} words): {ascii(r['text'][:140])}")

    cols = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("model", "category", "n"), k))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"\nsaved {OUT}")


if __name__ == "__main__":
    main()
