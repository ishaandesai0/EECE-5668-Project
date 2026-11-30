"""RQ3: do the interventions make the writing read as less AI-like? Applies the RQ1 human-vs-AI classifier.

Same classifier as RQ1 (classify.py: same features a human reference can show, same pipeline), with one difference
in how it is trained, so baseline and intervention are compared fairly:

  - It is trained ONLY on the train-split prompts (human references + the five assistants' baseline answers).
  - It then scores the held-out test-split prompts: the human references, the five assistants' baseline answers,
    and every intervention folder found in features.csv (names ending in _vs or _vs_full, e.g. gemini_vs).

The interventions were run on the test prompts, so no prompt the classifier saw in training is scored, and the
baseline and the intervention answers to the same prompt are scored by the same model. Score = P(AI) in [0, 1];
"share AI" = fraction of answers above 0.5. Per-model values average P(AI) within each prompt first, then across
prompts; 95% intervals resample prompts (1,000 resamples, seed 5668), as in the RQ2 scripts.

The key column is the paired change: for each prompt, the intervention's mean P(AI) minus the same model's
baseline mean P(AI), averaged over prompts (negative = reads more human).

Length is not a feature (human_cols leaves it out), which matters because verbalized-sampling answers are much
shorter than the baseline. Read the scores as relative: the classifier learned these five assistants' habits.

Usage (repo root, after extract_features.py has been rerun so features.csv includes the _vs answers):
  python src/interventions/ai_likeness_vs.py
Writes results/tables/interventions/ai_likeness_vs.csv.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "classifier"))
import classify as cl  # noqa: E402

OUT = Path("results/tables/interventions")
BOOT = 1000
SEED = 5668
SUFFIXES = ("_vs", "_vs_full")


def boot(values, rng):
    v = np.asarray(values, float)
    if len(v) < 5:
        return v.mean(), np.nan, np.nan
    m = v[rng.integers(0, len(v), (BOOT, len(v)))].mean(axis=1)
    return v.mean(), *np.percentile(m, [2.5, 97.5])


def fmt(m, lo, hi, signed=False):
    s = f"{m:+.2f}" if signed else f"{m:.2f}"
    return f"{s} [{lo:+.2f}, {hi:+.2f}]" if signed and np.isfinite(lo) else (
        f"{s} [{lo:.2f}, {hi:.2f}]" if np.isfinite(lo) else s)


def main():
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(SEED)
    split = json.loads(cl.SPLIT.read_text(encoding="utf-8"))
    train_ids, test_ids = set(split["train"]), set(split["test"])
    df = pd.read_csv(cl.FEATURES)
    df = df[(df.exclude == 0) & (df.n_words > 0)]
    interventions = sorted(m for m in df.model.unique() if m.endswith(SUFFIXES))
    if not interventions:
        sys.exit("No intervention answers in features.csv (folders ending in _vs). "
                 "Rerun src/features/extract_features.py after adding them to data/raw_responses/.")

    out = []
    for cat in cl.CATEGORIES:
        c = df[df.category == cat]
        ref = c[c.model.isin(cl.MODELS + ["human"])].copy()
        ref["is_ai"] = (ref.model != "human").astype(int)
        cols = cl.usable(ref, cl.human_cols(cat))
        tr = ref[ref.prompt_id.isin(train_ids)]
        clf = cl.pipeline().fit(tr[cols], tr.is_ai)

        test = c[c.prompt_id.isin(test_ids) & c.model.isin(cl.MODELS + ["human"] + interventions)].copy()
        test["p_ai"] = clf.predict_proba(test[cols])[:, 1]
        base_test = test[test.model.isin(cl.MODELS + ["human"])]
        auc = roc_auc_score((base_test.model != "human").astype(int), base_test.p_ai)
        print(f"\n================ {cat} ================ (held-out human-vs-AI AUC of the train-split classifier: "
              f"{auc:.3f}; {len(tr)} training texts)")

        per_prompt = test.groupby(["model", "prompt_id"]).p_ai.mean()
        rows = []
        for model in ["human"] + cl.MODELS + interventions:
            if model not in per_prompt.index.get_level_values(0):
                continue
            pp = per_prompt[model]
            g = test[test.model == model]
            row = {"category": cat, "model": model, "n_answers": len(g), "n_prompts": len(pp),
                   "mean_words": g.n_words.mean(), "share_ai": (g.p_ai > 0.5).mean()}
            row["p_ai"], row["p_ai_lo"], row["p_ai_hi"] = boot(pp.values, rng)
            base = model.removesuffix("_vs_full").removesuffix("_vs")
            if model in interventions and base in per_prompt.index.get_level_values(0):
                both = pd.concat([pp.rename("iv"), per_prompt[base].rename("base")], axis=1).dropna()
                row["baseline"] = base
                row["change"], row["change_lo"], row["change_hi"] = boot((both.iv - both.base).values, rng)
                row["n_paired_prompts"] = len(both)
            rows.append(row)
        t = pd.DataFrame(rows)
        show = t.assign(**{
            "P(AI) [95% CI]": [fmt(*r) for r in zip(t.p_ai, t.p_ai_lo, t.p_ai_hi)],
            "share AI": t.share_ai.map(lambda x: f"{x:.0%}"),
            "words": t.mean_words.round(0).astype(int),
            "change vs baseline [95% CI]": [fmt(*r, signed=True) if pd.notna(r[0]) else ""
                                            for r in zip(t.get("change", pd.Series(np.nan, index=t.index)),
                                                         t.get("change_lo", pd.Series(np.nan, index=t.index)),
                                                         t.get("change_hi", pd.Series(np.nan, index=t.index)))]})
        print(show[["model", "n_answers", "words", "P(AI) [95% CI]", "share AI",
                    "change vs baseline [95% CI]"]].to_string(index=False))
        out.append(t)

    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat(out).to_csv(OUT / "ai_likeness_vs.csv", index=False)
    print(f"\nsaved {OUT / 'ai_likeness_vs.csv'}")


if __name__ == "__main__":
    main()
