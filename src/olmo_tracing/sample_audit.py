"""RQ2 on-task audit: are the OLMo answers actually doing what the prompt asked?

Step 1 (sample): draw a random sample of answers per size, stage and category, shuffle them, and write
  a blind sheet to label (stage and size hidden) plus a separate key.
      python src/olmo_tracing/sample_audit.py
Step 2 (label): open audit_blind.csv in Excel or Google Sheets, fill in the "label" column for every
  row with on, partly or off (definitions in LABELS below), optionally a few words in "note",
  and save it as audit_labeled.csv in the same folder.
Step 3 (summarize): join the labels with the key and report on-task rates by size, stage and category.
      python src/olmo_tracing/sample_audit.py --summarize
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from stage_trace import SHORT, STAGES

RESPONSES = Path("data/raw_responses")
PROMPTS = Path("data/prompts/prompts.jsonl")
FEATURES = Path("results/tables/features.csv")
OUT = Path("results/tables/olmo_trace/audit")
SIZES = {"1b": "olmo2_", "7b": "olmo2_7b_"}   # folder prefix for each size
PER_CELL = 5                                   # answers per size x stage x category
SEED = 5668

LABELS = {
    "on": "does what was asked, in the requested form (a story on the prompt; an email matching "
          "the subject and summary; an explanation that answers the question)",
    "partly": "right topic or form but drifts, rambles, repeats itself, or breaks off",
    "off": "wrong form or topic, garbled, continues the prompt instead of answering, or meta-text",
}


def load_answers():
    """Every usable OLMo answer (four stages, 1B and 7B) with its prompt text."""
    prompts = {}
    with open(PROMPTS, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            prompts[row["prompt_id"]] = (row["category"], row["prompt"])
    feats = pd.read_csv(FEATURES)
    excluded = feats.loc[feats.exclude == 1, ["prompt_id", "model", "gen"]]
    exclude = set(excluded.itertuples(index=False, name=None))

    rows = []
    for size, prefix in SIZES.items():
        for stage in STAGES:
            folder = prefix + stage.removeprefix("olmo2_")
            for path in sorted((RESPONSES / folder).glob("*/gen_*.json")):
                with open(path, encoding="utf-8") as f:
                    data = json.load(f)
                pid, gen = path.parent.name, int(path.stem.split("_")[1])
                if (pid, folder, gen) in exclude or pid not in prompts:
                    continue
                category, prompt = prompts[pid]
                rows.append({"size": size, "stage": SHORT[stage], "category": category, "prompt_id": pid,
                             "gen": gen, "folder": folder, "prompt": prompt, "answer": data["text"]})
    return pd.DataFrame(rows)


def sample():
    d = load_answers()
    picked = d.groupby(["size", "stage", "category"]).sample(n=PER_CELL, random_state=SEED)
    picked = picked.sample(frac=1, random_state=SEED).reset_index(drop=True)   # shuffle
    picked.insert(0, "audit_id", [f"a{i + 1:03d}" for i in range(len(picked))])

    OUT.mkdir(parents=True, exist_ok=True)
    blind = picked[["audit_id", "category", "prompt", "answer"]].assign(label="", note="")
    blind.to_csv(OUT / "audit_blind.csv", index=False, encoding="utf-8-sig")
    picked[["audit_id", "size", "stage", "category", "prompt_id", "gen", "folder"]].to_csv(
        OUT / "audit_key.csv", index=False)
    print(f"Wrote {len(picked)} answers to {OUT / 'audit_blind.csv'} (label these) "
          f"and the key to {OUT / 'audit_key.csv'} (don't open it until you're done)")
    print("Labels:")
    for k, v in LABELS.items():
        print(f"  {k:7s} {v}")


def summarize():
    labeled = pd.read_csv(OUT / "audit_labeled.csv", encoding="utf-8-sig")
    labeled["label"] = labeled.label.astype(str).str.strip().str.lower()
    bad = labeled[~labeled.label.isin(LABELS)]
    if len(bad):
        raise SystemExit(f"{len(bad)} rows have a missing or unknown label, e.g. {bad.audit_id.tolist()[:5]}")
    d = labeled[["audit_id", "label", "note"]].merge(pd.read_csv(OUT / "audit_key.csv"), on="audit_id")
    d.to_csv(OUT / "audit_results.csv", index=False)

    pd.set_option("display.width", 160)
    order = [SHORT[s] for s in STAGES]
    print("Share on-task (label = on), by size and stage:")
    print(pd.crosstab([d["size"]], d.stage, values=d.label.eq("on"), aggfunc="mean")
          .reindex(columns=order).round(2))
    print("\nShare on-task by size, stage and category:")
    print(pd.crosstab([d["size"], d.category], d.stage, values=d.label.eq("on"), aggfunc="mean")
          .reindex(columns=order).round(2))
    print("\nLabel counts by stage (both sizes):")
    print(pd.crosstab(d.stage, d.label).reindex(order))


def main():
    parser = argparse.ArgumentParser(description="RQ2 on-task audit of OLMo answers.")
    parser.add_argument("--summarize", action="store_true",
                        help="summarize audit_labeled.csv instead of drawing a new sample")
    args = parser.parse_args()
    summarize() if args.summarize else sample()


if __name__ == "__main__":
    main()