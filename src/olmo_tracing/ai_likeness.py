"""RQ2: how AI-like is each OLMo stage? Applies the RQ1 human-vs-AI classifier to the OLMo answers.

The classifier is the one from classify.py (same features a human reference can show, same pipeline), trained on
the human references and the five assistants' answers of each category. The assistants' and humans' own scores are
out-of-fold (prompt-grouped folds), so the reference lines are not inflated by training on them. OLMo answers are
scored by a model trained on all of the human and assistant texts. The score is P(AI) in [0, 1]; "share" is the
fraction of answers with P(AI) above 0.5. 95% intervals resample prompts (1,000 resamples).

It measures how far an answer's style features sit from human text on the side of the assistants, not whether the
text is good: base answers that ramble or drift off-task can score oddly, and a classifier trained on five
assistants may not transfer to a different model family, so read the scores as relative (stage against stage).

Usage (repo root):  python src/olmo_tracing/ai_likeness.py
Writes results/tables/olmo_trace/ai_likeness.csv. On Windows PowerShell save the output with
| Out-File -Encoding utf8 ai_likeness.txt
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "classifier"))
import classify as cl  # noqa: E402

FEATURES = Path("results/tables/features.csv")
OUT = Path("results/tables/olmo_trace")
SIZES = {"1b": "olmo2", "7b": "olmo2_7b", "13b": "olmo2_13b"}
STAGES = {"base": "base", "sft": "SFT", "dpo": "DPO", "instruct": "RLVR"}
BOOT = 1000
SEED = 5668


def boot_mean(values_by_prompt, rng):
    v = np.asarray(values_by_prompt, float)
    if len(v) < 5:
        return v.mean(), np.nan, np.nan
    idx = rng.integers(0, len(v), (BOOT, len(v)))
    m = v[idx].mean(axis=1)
    return v.mean(), *np.percentile(m, [2.5, 97.5])


def main():
    rng = np.random.default_rng(SEED)
    df = pd.read_csv(FEATURES)
    df = df[(df.exclude == 0) & (df.n_words > 0)]
    out = []
    for cat in cl.CATEGORIES:
        c = df[df.category == cat]
        ref = c[c.model.isin(cl.MODELS + ["human"])].reset_index(drop=True)
        ref["is_ai"] = (ref.model != "human").astype(int)
        cols = cl.usable(ref, cl.human_cols(cat))
        oof = pd.Series(index=ref.index, dtype=float)
        for a, b in cl.cv_folds(ref):
            oof.iloc[b] = cl.pipeline().fit(ref.iloc[a][cols], ref.iloc[a].is_ai).predict_proba(ref.iloc[b][cols])[:, 1]
        ref["p_ai"] = oof
        auc = roc_auc_score(ref.is_ai, ref.p_ai)
        full = cl.pipeline().fit(ref[cols], ref.is_ai)

        print(f"\n================ {cat} ================ (sanity check: out-of-fold human-vs-AI AUC {auc:.3f}, "
              f"as in the RQ1 results)")
        rows = []
        for label, mask in (("human (held out)", ref.model == "human"), ("5 assistants (held out)", ref.model != "human")):
            g = ref[mask].groupby("prompt_id")
            m, lo, hi = boot_mean(g.p_ai.mean().values, rng)
            share = (ref[mask].p_ai > 0.5).mean()
            rows.append(dict(size="-", stage=label, n=int(mask.sum()), p_ai=m, lo=lo, hi=hi, share_ai=share))
        for size, prefix in SIZES.items():
            for key, short in STAGES.items():
                o = c[c.model == f"{prefix}_{key}"].copy()
                if o.empty:
                    continue
                o["p_ai"] = full.predict_proba(o[cols])[:, 1]
                m, lo, hi = boot_mean(o.groupby("prompt_id").p_ai.mean().values, rng)
                rows.append(dict(size=size, stage=short, n=len(o), p_ai=m, lo=lo, hi=hi, share_ai=(o.p_ai > 0.5).mean()))
        t = pd.DataFrame(rows)
        t["P(AI) [95% CI]"] = [f"{m:.2f} [{lo:.2f}, {hi:.2f}]" if np.isfinite(lo) else f"{m:.2f}"
                               for m, lo, hi in zip(t.p_ai, t.lo, t.hi)]
        t["share AI"] = t.share_ai.map(lambda x: f"{x:.0%}")
        print(t[["size", "stage", "n", "P(AI) [95% CI]", "share AI"]].to_string(index=False))
        out.append(t.assign(category=cat))
    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat(out).to_csv(OUT / "ai_likeness.csv", index=False)
    print(f"\nsaved {OUT / 'ai_likeness.csv'}")


if __name__ == "__main__":
    main()
