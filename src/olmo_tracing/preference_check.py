"""RQ2 "why" check: do the OLMo 2 1B DPO preference data favor the habits that appear at DPO?

Data: allenai/olmo-2-0425-1b-preference-mix (about 378K chosen/rejected pairs), downloaded to
.cache/olmo_pref/data/. A random sample of pairs is measured with the same feature definitions as the
OLMo trace (extract_features.extract), then chosen is compared with rejected for each feature:

  A. all pairs            paired difference (chosen - rejected), effect size d_z = mean / sd of the
                          differences, 95% bootstrap interval over pairs, Holm-corrected p-value
  B. length-matched       only pairs whose two answers are within -20%/+25% of each other in length
  C. within generator     chosen and rejected answers come from different models (only ~0.01% of pairs
                          share a model), so "chosen" is confounded with "written by a stronger model".
                          This compares chosen vs rejected WITHIN each generator (generator fixed effects),
                          so only models that appear in both roles contribute; effect in within-generator
                          standard deviations, 95% bootstrap interval over pairs
  D. on-policy pairs      pairs whose rejected answer is OLMo 2 1B SFT's own: what DPO moves the SFT model
                          away from and toward
  E. by source            effect size per data source, for the key features
  F. by prompt type       the prompts are general chat, not our stories/emails/explanations, so the pairs are
                          split by a keyword guess at the prompt type (story, email, explain, other) and the
                          within-generator effect is rechecked in each (example prompts are printed so the guess
                          can be checked)

Two effect measures are reported for the paired views. d_z is the usual standardized mean difference; many
features here are mostly zeros with a few large values (bold, dashes), which makes d_z tiny even when the
means differ a lot, so "win" is also given: among pairs where the two answers differ, the share where chosen
is higher. A feature counts as "favored" when the sign test is significant after Holm correction, the win
share is at least 55% (at most 45% for "rejected favored") and the mean difference points the same way; if the
win share and the mean disagree (heavy-tailed features) it is labelled "mixed". With this many pairs almost any
difference is significant, so a minimum effect is required too. This is correlational: it shows what the training data
rewards, not that the feature caused the change at DPO.

Usage (repo root):  python src/olmo_tracing/preference_check.py [--n 40000] [--seed 5668] [--boot 500]
Writes CSVs to results/tables/preference_check/. On Windows PowerShell save the output with
| Out-File -Encoding utf8 pref_check.txt
"""
import argparse
import glob
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "features"))
import extract_features as ef  # noqa: E402  (loads the word lists, so run from the repo root)

DATA = Path(".cache/olmo_pref/data")
OUT = Path("results/tables/preference_check")
FEATS = ["n_words", "dash_per100", "emdash_per100", "bold_per100", "bullets_per100", "headers_per100",
         "kobak_style_per100", "juzek_words_per100", "hedges_per100", "lexical_diversity", "sent_len_mean",
         "sent_len_sd", "curly_quote_share", "placeholders_per100", "has_subject_line", "has_postscript"]
KEY = ["n_words", "dash_per100", "bold_per100", "bullets_per100", "kobak_style_per100"]
SFT_LABEL = "olmo2_1b_sft"
FOCUS = ["dash_per100", "emdash_per100", "bold_per100", "n_words", "kobak_style_per100"]
STORY = re.compile(r"\b(short story|story about|a story|write (me )?(a|an) (\w+ ){0,3}(story|poem|tale|fable|song)|"
                   r"fiction|fairy ?tale|narrative)\b", re.I)
EMAIL = re.compile(r"\b(e-?mail|cover letter|write (a|an) (\w+ ){0,3}letter|subject line)\b", re.I)
EXPLAIN = re.compile(r"(^\s*(explain|why|how (does|do|can|is|are)|what (is|are|does|do)|describe)\b|\beli5\b|"
                     r"explain (like|to me|how|why|what)|in simple terms)", re.I)


def prompt_type(text):
    """Crude keyword guess at what kind of request a prompt is (first 400 characters only)."""
    head = (text or "")[:400]
    if STORY.search(head):
        return "story"
    if EMAIL.search(head):
        return "email"
    if EXPLAIN.search(head):
        return "explain"
    return "other"


def first_user(messages):
    if isinstance(messages, str):
        return ""
    for m in messages:
        if m.get("role") == "user":
            return m.get("content") or ""
    return ""
MIN_WIN = 0.55


# ------------------------------------------------------------------ loading and measuring
def last_reply(messages):
    """Final assistant message of a conversation (a list of {role, content}), or the string itself."""
    if isinstance(messages, str):
        return messages
    for m in reversed(messages):
        if m.get("role") == "assistant":
            return m.get("content") or ""
    return messages[-1].get("content") or ""


def load_pairs(n, seed):
    files = sorted(glob.glob(str(DATA / "*.parquet")))
    if not files:
        raise SystemExit(f"No parquet files in {DATA}: download the dataset first (see the docstring).")
    try:
        sizes = [pl.scan_parquet(f).select(pl.len()).collect().item() for f in files]
    except AttributeError:                     # older polars: pl.len() was pl.count()
        sizes = [pl.scan_parquet(f).select(pl.count()).collect().item() for f in files]
    frac = min(1.0, n / sum(sizes))
    cols = ["chosen", "rejected", "chosen_model", "rejected_model", "source"]
    parts = [pl.read_parquet(f, columns=cols).sample(fraction=frac, seed=seed) for f in files]
    df = pl.concat(parts)
    print(f"{sum(sizes)} pairs in {len(files)} file(s); sampled {len(df)} (seed {seed})")
    return [dict(prompt=first_user(r["chosen"]), chosen=last_reply(r["chosen"]), rejected=last_reply(r["rejected"]),
                 chosen_model=r["chosen_model"], rejected_model=r["rejected_model"], source=r["source"])
            for r in df.iter_rows(named=True)]


def measure(text):
    f = ef.extract(text, "qa")          # "qa": no story-title removal; subject lines and closing offers are removed
    return {k: (np.nan if f[k] == "" else float(f[k])) for k in FEATS}


def measure_pairs(rows):
    out, dropped, t0 = [], 0, time.time()
    for i, r in enumerate(rows, 1):
        if not ef.get_words(r["chosen"]) or not ef.get_words(r["rejected"]) \
                or ef.REFUSAL.search(r["chosen"][:250]) or ef.REFUSAL.search(r["rejected"][:250]):
            dropped += 1
            continue
        c, j = measure(r["chosen"]), measure(r["rejected"])
        rec = {"chosen_model": r["chosen_model"], "rejected_model": r["rejected_model"], "source": r["source"],
               "prompt_type": prompt_type(r.get("prompt", "")), "prompt_head": (r.get("prompt") or "")[:90].replace("\n", " ")}
        rec.update({f"{k}_c": v for k, v in c.items()})
        rec.update({f"{k}_r": v for k, v in j.items()})
        out.append(rec)
        if i % 5000 == 0:
            print(f"  measured {i}/{len(rows)} pairs ({(time.time() - t0) / 60:.1f} min)", flush=True)
    print(f"{len(out)} pairs kept ({dropped} dropped: empty or refusal)")
    return pd.DataFrame(out)


# ------------------------------------------------------------------ statistics
def holm(p):
    p = np.asarray(p, float)
    order, adj, run = np.argsort(p), np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def paired(c, r, boot, rng):
    ok = ~np.isnan(c) & ~np.isnan(r)
    d = (c - r)[ok]
    n = len(d)
    if n < 30 or d.std(ddof=1) == 0:
        return None
    dz = d.mean() / d.std(ddof=1)
    bs = np.empty(boot)
    for b in range(boot):
        s = d[rng.integers(0, n, n)]
        sd = s.std(ddof=1)
        bs[b] = s.mean() / sd if sd > 0 else np.nan
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    t = d.mean() / (d.std(ddof=1) / math.sqrt(n))
    differ = d != 0
    m = int(differ.sum())
    wins = int((d[differ] > 0).sum())
    return dict(n=n, chosen=c[ok].mean(), rejected=r[ok].mean(), diff=d.mean(), d_z=dz, lo=lo, hi=hi,
                p=2 * stats.t.sf(abs(t), n - 1), win=(wins / m if m else np.nan),
                p_sign=(stats.binomtest(wins, m, 0.5).pvalue if m else 1.0))


def paired_table(pairs, boot, rng, skip=()):
    rows = []
    for f in FEATS:
        if f in skip:
            continue
        s = paired(pairs[f"{f}_c"].values, pairs[f"{f}_r"].values, boot, rng)
        if s:
            rows.append(dict(feature=f, **s))
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    t["p_holm"] = holm(t.p_sign.values)
    sig = t.p_holm < 0.05
    fav = sig & (t.win >= MIN_WIN) & (t["diff"] > 0)
    rej = sig & (t.win <= 1 - MIN_WIN) & (t["diff"] < 0)
    mixed = sig & ((t.win >= MIN_WIN) | (t.win <= 1 - MIN_WIN)) & ~fav & ~rej
    t["verdict"] = np.select([fav, rej, mixed], ["chosen favored", "rejected favored", "mixed: win and mean disagree"],
                             "no clear preference")
    return t


def fixed_effect(pairs, f, boot, rng):
    """Chosen minus rejected within generator, in within-generator SDs, with a bootstrap interval over pairs."""
    c, r = pairs[f"{f}_c"].values, pairs[f"{f}_r"].values
    ok = (~np.isnan(c) & ~np.isnan(r) & pd.notna(pairs.chosen_model.values) & pd.notna(pairs.rejected_model.values))
    c, r = c[ok], r[ok]
    gc, gr = pairs.chosen_model.values[ok], pairs.rejected_model.values[ok]
    n = len(c)
    if n < 30:
        return None
    codes = pd.factorize(np.concatenate([gc, gr]))[0]
    g = codes
    y = np.concatenate([c, r])
    x = np.concatenate([np.ones(n), np.zeros(n)])
    pair = np.concatenate([np.arange(n), np.arange(n)])

    def coef(w):
        sw = np.bincount(g, weights=w)
        sw[sw == 0] = 1e-12
        yt = y - (np.bincount(g, weights=w * y) / sw)[g]
        xt = x - (np.bincount(g, weights=w * x) / sw)[g]
        den, sd = np.sum(w * xt * xt), math.sqrt(np.sum(w * yt * yt) / np.sum(w))
        return (np.sum(w * xt * yt) / den) / sd if den > 0 and sd > 0 else np.nan

    est = coef(np.ones(2 * n))
    if not np.isfinite(est):
        return None
    bs = np.array([coef(rng.multinomial(n, np.full(n, 1.0 / n)).astype(float)[pair]) for _ in range(boot)])
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return dict(d_fe=est, lo=lo, hi=hi)


def fmt(d, lo, hi):
    return f"{d:+.2f} [{lo:+.2f},{hi:+.2f}]" + (" ns" if lo < 0 < hi else "")


def show_paired(title, t):
    print(f"\n{title}")
    if t.empty:
        print("  (too few pairs)")
        return
    v = t.assign(**{"d_z [95% CI]": [fmt(a, b, c) for a, b, c in zip(t.d_z, t.lo, t.hi)]})
    v = v[["feature", "n", "chosen", "rejected", "d_z [95% CI]", "win", "p_holm", "verdict"]]
    v["p_holm"] = v.p_holm.map(lambda p: "<0.001" if p < 0.001 else f"{p:.3f}")
    print(v.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=40000, help="pairs to sample")
    ap.add_argument("--seed", type=int, default=5668)
    ap.add_argument("--boot", type=int, default=500, help="bootstrap resamples")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    pd.set_option("display.width", 220, "display.max_columns", 30)
    OUT.mkdir(parents=True, exist_ok=True)

    pairs = measure_pairs(load_pairs(args.n, args.seed))
    saved = []

    # A. all pairs
    a = paired_table(pairs, args.boot, rng)
    show_paired(f"A. ALL PAIRS ({len(pairs)}): chosen vs rejected, paired (d_z > 0: more in chosen)", a)
    saved.append(a.assign(view="all pairs"))

    # B. length-matched
    ratio = pairs.n_words_c / pairs.n_words_r
    matched = pairs[(ratio >= 0.8) & (ratio <= 1.25)]
    b = paired_table(matched, args.boot, rng, skip=("n_words",))
    show_paired(f"B. LENGTH-MATCHED PAIRS ({len(matched)} of {len(pairs)}): answers within -20%/+25% in length", b)
    saved.append(b.assign(view="length-matched"))

    # C. within generator
    cm, rm = pairs.chosen_model.dropna(), pairs.rejected_model.dropna()
    both = set(cm) & set(rm)
    covered = (pairs.chosen_model.isin(both).sum() + pairs.rejected_model.isin(both).sum()) / (2 * len(pairs))
    nameless = int((pairs.chosen_model.isna() | pairs.rejected_model.isna()).sum())
    print(f"\nC. WITHIN GENERATOR (fixed effects): {len(set(cm) | set(rm))} generators, {len(both)} appear as both "
          f"chosen and rejected, covering {covered:.0%} of answers ({nameless} pairs lack a generator name and are skipped here)")
    rows = []
    for f in FEATS:
        e = fixed_effect(pairs, f, args.boot, rng)
        if e:
            rows.append(dict(feature=f, **e))
    cdf = pd.DataFrame(rows)
    if not cdf.empty:
        allp = a.set_index("feature").d_z
        cdf["d_z all pairs"] = cdf.feature.map(allp)
        cdf["d_fe [95% CI]"] = [fmt(x, y, z) for x, y, z in zip(cdf.d_fe, cdf.lo, cdf.hi)]
        print("  (d_fe: chosen minus rejected holding the generator fixed; compare with d_z from A, which mixes in "
              "'a stronger model wrote it')")
        print(cdf[["feature", "d_z all pairs", "d_fe [95% CI]"]].round(2).to_string(index=False))
    saved.append(cdf.assign(view="within generator"))

    # D. on-policy: rejected = OLMo 2 1B SFT's own answer
    on = pairs[pairs.rejected_model == SFT_LABEL]
    d = paired_table(on, args.boot, rng)
    show_paired(f"D. ON-POLICY PAIRS ({len(on)}): rejected = the SFT model's own answer, chosen = another model's", d)
    saved.append(d.assign(view="on-policy (rejected = SFT)"))

    # E. by source
    rows = []
    for src, grp in pairs.groupby("source"):
        for f in KEY:
            s = paired(grp[f"{f}_c"].values, grp[f"{f}_r"].values, 100, rng)
            if s:
                rows.append(dict(source=src, feature=f, n=s["n"], d_z=s["d_z"]))
    e = pd.DataFrame(rows)
    if not e.empty:
        pv = e.pivot(index="source", columns="feature", values="d_z")
        pv.index = [str(i)[-30:] for i in pv.index]
        print("\nE. BY SOURCE: d_z for the key features (chosen minus rejected)")
        print(pv.round(2).to_string())
    saved.append(e.assign(view="by source"))

    # F. by prompt type
    print("\nF. BY PROMPT TYPE (keyword guess at what the prompt asked for)")
    print("  counts:", ", ".join(f"{k} {v}" for k, v in pairs.prompt_type.value_counts().items()))
    rows = []
    for ptype in ["story", "email", "explain", "other"]:
        sub_ = pairs[pairs.prompt_type == ptype]
        if len(sub_) < 200:
            continue
        print(f"  example {ptype} prompts: " + " | ".join(sub_.prompt_head.head(3).str[:60]))
        for f in FOCUS:
            w = paired(sub_[f"{f}_c"].values, sub_[f"{f}_r"].values, 100, rng)
            fe = fixed_effect(sub_, f, args.boot, rng)
            if w and fe:
                rows.append(dict(prompt_type=ptype, n=w["n"], feature=f, chosen=w["chosen"], rejected=w["rejected"],
                                 win=w["win"], d_fe=fe["d_fe"], lo=fe["lo"], hi=fe["hi"]))
    fdf = pd.DataFrame(rows)
    if not fdf.empty:
        fdf["d_fe [95% CI]"] = [fmt(x, y, z) for x, y, z in zip(fdf.d_fe, fdf.lo, fdf.hi)]
        print("  chosen vs rejected by prompt type; d_fe holds the generator fixed")
        print(fdf[["prompt_type", "n", "feature", "chosen", "rejected", "win", "d_fe [95% CI]"]].round(3).to_string(index=False))
    saved.append(fdf.assign(view="by prompt type"))

    pd.concat(saved, ignore_index=True).to_csv(OUT / "preference_check.csv", index=False)
    print(f"\nsaved {OUT / 'preference_check.csv'}")


if __name__ == "__main__":
    main()
