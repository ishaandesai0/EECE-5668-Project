"""RQ3 on-task audit: do verbalized-sampling (VS) answers still do the task? Blind, and paired with the baseline.

Same labels and idea as the RQ2 audit (src/olmo_tracing/sample_audit.py):
  on      does the task in the requested form
  partly  right topic or form, but drifts, rambles, repeats or breaks off
  off     wrong form or topic, garbled, continues the prompt, or meta-text

Design: for DeepSeek and Gemini, 5 held-out test prompts per category (the same prompts for every cell), and for each
prompt one random baseline answer and one random VS answer: 2 models x 3 categories x 2 conditions x 5 = 60 answers,
shuffled with the model and condition hidden (seed 5668). Answers are shown as saved (framing included).

  python src/interventions/audit_vs.py               # writes audit_vs_blind.csv / .txt (to label) and audit_vs_key.csv
  python src/interventions/audit_vs.py --summarize   # after labels_<name>.csv files (columns id,label) are saved

Files go to results/tables/rq3_audit/. Use at least two independent labelers (the RQ2 audit used three, majority
vote); the summary reports agreement and lists answers with no majority for an author to decide.
"""
import argparse
import itertools
import json
import random
import sys
from pathlib import Path

import pandas as pd

PROMPTS = Path("data/prompts/prompts.jsonl")
RESP = Path("data/raw_responses")
SPLIT = Path("data/splits/split.json")
OUT = Path("results/tables/rq3_audit")
MODELS = ["deepseek", "gemini"]
CATS = ["qa", "email", "story"]
PER_CELL, SEED = 5, 5668
LABELS = ["on", "partly", "off"]


def load_prompts():
    out = {}
    for line in PROMPTS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["prompt_id"]] = (r["category"], r["prompt"])
    return out


def gens(model, pid):
    return sorted((RESP / model / pid).glob("gen_*.json"))


def draw():
    rng = random.Random(SEED)
    test = set(json.loads(SPLIT.read_text(encoding="utf-8"))["test"]) - {"story-0005"}
    prompts = load_prompts()
    rows = []
    for cat in CATS:
        have = sorted(p for p in test if prompts[p][0] == cat
                      and all(gens(m + s, p) for m in MODELS for s in ("", "_vs")))
        if len(have) < PER_CELL:
            sys.exit(f"Only {len(have)} test prompts in '{cat}' have baseline and _vs answers for both models.")
        for pid in rng.sample(have, PER_CELL):
            for m in MODELS:
                for cond, suffix in (("baseline", ""), ("vs", "_vs")):
                    f = rng.choice(gens(m + suffix, pid))
                    rec = json.loads(f.read_text(encoding="utf-8"))
                    rows.append(dict(model=m, condition=cond, category=cat, prompt_id=pid, gen=rec["gen"],
                                     prompt=prompts[pid][1], answer=rec["text"], words=len(rec["text"].split())))
    rng.shuffle(rows)
    for i, r in enumerate(rows, 1):
        r["id"] = f"a{i:03d}"
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df[["id", "category", "prompt", "answer"]].to_csv(OUT / "audit_vs_blind.csv", index=False)
    df[["id", "model", "condition", "category", "prompt_id", "gen", "words"]].to_csv(OUT / "audit_vs_key.csv", index=False)
    with open(OUT / "audit_vs_blind.txt", "w", encoding="utf-8") as f:
        for r in df.itertuples():
            f.write(f"===== {r.id} ({r.category}) =====\nPROMPT: {r.prompt}\n\nANSWER:\n{r.answer}\n\n")
    print(f"Wrote {len(df)} blind answers to {OUT}/audit_vs_blind.csv and audit_vs_blind.txt (key in audit_vs_key.csv)")


def summarize():
    key = pd.read_csv(OUT / "audit_vs_key.csv")
    files = sorted(OUT.glob("labels_*.csv"))
    if len(files) < 2:
        sys.exit(f"Need at least two files named labels_<name>.csv (columns id,label) in {OUT}; found {len(files)}.")
    cols = {}
    for f in files:
        s = pd.read_csv(f).set_index("id").label.astype(str).str.strip().str.lower()
        bad = sorted(set(s) - set(LABELS))
        missing = sorted(set(key.id) - set(s.index))
        if bad or missing:
            sys.exit(f"{f.name}: unknown labels {bad}; missing ids {missing[:5]}")
        cols[f.stem.replace("labels_", "")] = s.loc[key.id]
    lab = pd.DataFrame(cols).reset_index(drop=True)
    from sklearn.metrics import cohen_kappa_score
    print(f"{len(files)} labelers: {', '.join(cols)}")
    for a, b in itertools.combinations(cols, 2):
        agree = (lab[a] == lab[b]).mean()
        print(f"  {a} vs {b}: agree {agree:.0%}, Cohen's kappa {cohen_kappa_score(lab[a], lab[b]):.2f}")

    def vote(row):
        top = row.value_counts()
        return top.index[0] if top.iloc[0] * 2 > len(row) else "split"
    key["label"] = lab.apply(vote, axis=1).values
    print(f"unanimous: {int((lab.nunique(axis=1) == 1).sum())} of {len(lab)}; no majority: {int((key.label == 'split').sum())}")
    if (key.label == "split").any():
        print("Decide these by hand (no majority):", ", ".join(key[key.label == "split"].id))

    def table(by):
        t = pd.crosstab([key[c] for c in by], key.label).reindex(columns=LABELS + (["split"] if "split" in set(key.label) else []), fill_value=0)
        t["n"] = t.sum(axis=1)
        return t

    for title, by in (("by model and condition", ["model", "condition"]), ("by category and condition", ["category", "condition"]),
                      ("by condition", ["condition"])):
        print(f"\nOn-task counts {title}:")
        print(table(by).to_string())
    key.to_csv(OUT / "audit_vs_results.csv", index=False)
    print(f"\nsaved {OUT / 'audit_vs_results.csv'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summarize", action="store_true", help="combine the labeler files into counts")
    summarize() if ap.parse_args().summarize else draw()
