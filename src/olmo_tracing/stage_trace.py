"""RQ2 stage trace: how do the style features change from OLMo 2 base -> SFT -> DPO -> Instruct?

Reads results/tables/features.csv (extract_features.py, must include the olmo2_* rows) and each OLMo
answer's finish_reason / truncated flag from data/raw_responses/olmo2_*/. Descriptive only: checkpoints
show WHEN a feature appears, not why.

Prints, per category (qa / email / story):
  1. truncation: share of answers that hit the token cap (the base model often rambles on)
  2. mean of each feature per writer (human and the 5 assistants' average are there for reference),
     for all answers and for only the answers that ended naturally (truncated = False)
  3. stage-to-stage change in each feature, as an effect size (Cohen's d, in pooled standard
     deviations; * marks |d| >= 0.5): the transition with the big jump is where a feature appears
  4. OLMo answers that extract_features.py flagged exclude=1 (check for false refusals)
  5. the one-frame control (if olmo2_*_scaffold rows exist): the same prompts with the tuned stages on the
     base model's plain frame, and whether each stage-to-stage change survives it
  6. 95% bootstrap intervals for the key effect sizes (prompts are resampled with all their generations, so the
     interval reflects prompt-to-prompt variation; 2,000 resamples, seed 5668), for the main stages and the control
Writes CSVs to results/tables/olmo_trace/ and, if matplotlib is installed, a chart to
results/figures/olmo_stage_trace.png, plus a four-panel slide chart (olmo_stage_trace_slide.png).

Usage (repo root):  python src/olmo_tracing/stage_trace.py [--size 1b|7b|13b]
--size picks which OLMo 2 size to analyse (default 1b); other sizes write to results/tables/olmo_trace/<size>/
and results/figures/olmo_stage_trace_<size>.png, and are read from the olmo2_<size>_<stage> labels.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = Path("results/tables/features.csv")
RAW = Path("data/raw_responses")
OUT = Path("results/tables/olmo_trace")
FIG = Path("results/figures/olmo_stage_trace.png")
FIG_SLIDE = Path("results/figures/olmo_stage_trace_slide.png")
STAGES = ["olmo2_base", "olmo2_sft", "olmo2_dpo", "olmo2_instruct"]
SHORT = {"olmo2_base": "base", "olmo2_sft": "SFT", "olmo2_dpo": "DPO", "olmo2_instruct": "Instruct"}
API = ["chatgpt", "claude", "deepseek", "gemini", "grok"]
CATS = ["qa", "email", "story"]
# comparable with human text vs only meaningful between AI texts (human qa/email lost their markdown,
# typography and framing in the source data)
COMPARABLE = ["n_words", "sent_len_mean", "sent_len_sd", "dash_per100", "hedges_per100",
              "kobak_style_per100", "lexical_diversity"]
AI_ONLY = ["bullets_per100", "headers_per100", "bold_per100", "placeholders_per100", "has_subject_line",
           "has_title", "has_postscript", "emdash_per100", "curly_quote_share"]
CHART = ["dash_per100", "bold_per100", "sent_len_sd", "hedges_per100"]
KEYS = ["prompt_id", "model", "gen"]


def load_meta():
    """finish_reason / truncated / text for every OLMo answer, keyed like features.csv."""
    rows = []
    for f in sorted(RAW.glob("olmo2_*/*/gen_*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        rows.append({"model": f.parent.parent.name, "prompt_id": f.parent.name,
                     "gen": int(re.search(r"gen_(\d+)", f.name).group(1)),
                     "truncated": bool(r.get("truncated")), "text": r.get("text", "")})
    return pd.DataFrame(rows)


def means(d, feats, with_human):
    g = d.groupby("model")[feats].mean(numeric_only=True)
    rows = {}
    if with_human and "human" in g.index:
        rows["human"] = g.loc["human"]
    for s in STAGES:
        if s in g.index:
            rows[SHORT[s]] = g.loc[s]
    rows["5 assistants"] = g.reindex(API).mean()
    return pd.DataFrame(rows).T


def cohens_d(a, b):
    a, b = a.dropna(), b.dropna()
    pooled = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / max(len(a) + len(b) - 2, 1))
    return (b.mean() - a.mean()) / pooled if pooled > 0 else np.nan


def transitions(d):
    steps = [("base", "SFT", STAGES[0], STAGES[1]), ("SFT", "DPO", STAGES[1], STAGES[2]),
             ("DPO", "Instruct", STAGES[2], STAGES[3]), ("base", "Instruct", STAGES[0], STAGES[3])]
    out = {}
    for a, b, ma, mb in steps:
        da, db = d[d.model == ma], d[d.model == mb]
        out[f"{a}->{b}"] = {f: cohens_d(da[f], db[f]) for f in COMPARABLE + AI_ONLY if f in d.columns}
    return pd.DataFrame(out)


CTRL_FEATS = {"qa": ["n_words", "dash_per100", "bold_per100", "kobak_style_per100", "hedges_per100"],
              "email": ["n_words", "dash_per100", "bold_per100", "kobak_style_per100", "has_subject_line",
                        "placeholders_per100"],
              "story": ["n_words", "dash_per100", "kobak_style_per100", "has_title"]}


def control(d):
    """Same prompts, tuned stages with their chat template vs the plain frame (generate.py --scaffold-all)."""
    if not d.model.str.endswith("_scaffold").any():
        return None
    print("\n================ one-frame control: tuned stages on the base model's plain frame ================")
    print("  (same prompts for every row; chat and base rows use all their generations of those prompts)")
    saved = []
    for cat in CATS:
        c = d[d.category == cat]
        ids = set(c[c.model.str.endswith("_scaffold")].prompt_id)
        if not ids:
            continue
        c = c[c.prompt_id.isin(ids)]
        feats = CTRL_FEATS[cat]
        order = [("base", "olmo2_base")]
        for name, m in (("SFT", "olmo2_sft"), ("DPO", "olmo2_dpo"), ("Instruct", "olmo2_instruct")):
            order += [(f"{name} chat", m), (f"{name} plain frame", m + "_scaffold")]
        rows = {}
        for label, m in order:
            x = c[c.model == m]
            if len(x):
                rows[label] = {**{f: x[f].mean() for f in feats}, "n": len(x), "cap %": 100 * x.truncated.mean()}
        tab = pd.DataFrame(rows).T
        print(f"\n  {cat}: {len(ids)} prompts")
        print(tab.round(2).to_string())
        steps = [("SFT->DPO chat", "olmo2_sft", "olmo2_dpo"), ("SFT->DPO plain", "olmo2_sft_scaffold", "olmo2_dpo_scaffold"),
                 ("base->SFT chat", "olmo2_base", "olmo2_sft"), ("base->SFT plain", "olmo2_base", "olmo2_sft_scaffold"),
                 ("DPO->Inst chat", "olmo2_dpo", "olmo2_instruct"), ("DPO->Inst plain", "olmo2_dpo_scaffold", "olmo2_instruct_scaffold")]
        eff = pd.DataFrame({name: {f: cohens_d(c[c.model == a][f], c[c.model == b][f]) for f in feats}
                            for name, a, b in steps})
        fmt = lambda v: "" if pd.isna(v) else f"{v:+.2f}{'*' if abs(v) >= 0.5 else ''}"
        print("\n  stage-to-stage change, chat vs plain frame (Cohen's d; * = |d| >= 0.5). Plain-frame columns "
              "compare stages on the SAME frame; small samples, read as a rough check")
        print((eff.round(2).map(fmt) if hasattr(eff, "map") else eff.round(2).applymap(fmt)).to_string())
        saved += [tab.assign(category=cat, view="means").reset_index(names="row"),
                  eff.assign(category=cat, view="effect sizes").reset_index(names="feature")]
    return pd.concat(saved) if saved else None


BOOT, SEED = 2000, 5668


def prompt_stats(c, model, feat, pids):
    """Per-prompt count, sum and sum of squares of one model's non-blank values (for fast bootstrap)."""
    x = c[c.model == model][["prompt_id", feat]].dropna()
    g = x.groupby("prompt_id")[feat].agg(n="count", s="sum", q=lambda v: float((v ** 2).sum())).reindex(pids).fillna(0.0)
    return g.n.values.astype(float), g.s.values.astype(float), g.q.values.astype(float)


def boot_d(c, a, b, feat, rng):
    """Cohen's d (b minus a) and its 95% CI, resampling prompts. Returns (d, lo, hi) or None if undefined."""
    pids = sorted(set(c[c.model == a].prompt_id) | set(c[c.model == b].prompt_id))
    if len(pids) < 5:
        return None
    na, sa, qa = prompt_stats(c, a, feat, pids)
    nb, sb, qb = prompt_stats(c, b, feat, pids)
    W = rng.multinomial(len(pids), np.full(len(pids), 1.0 / len(pids)), size=BOOT).astype(float)
    W = np.vstack([np.ones(len(pids)), W])                       # row 0 = the original sample

    def d_of(W):
        with np.errstate(divide="ignore", invalid="ignore"):
            n1, s1, q1 = W @ na, W @ sa, W @ qa
            n2, s2, q2 = W @ nb, W @ sb, W @ qb
            v1 = (q1 - s1 ** 2 / n1) / (n1 - 1)
            v2 = (q2 - s2 ** 2 / n2) / (n2 - 1)
            pooled = np.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2))
            return (s2 / n2 - s1 / n1) / pooled

    d = d_of(W)
    if not np.isfinite(d[0]):
        return None
    lo, hi = np.nanpercentile(d[1:], [2.5, 97.5])
    return float(d[0]), float(lo), float(hi)


def fmt_ci(r):
    if r is None:
        return ""
    d, lo, hi = r
    return f"{d:+.2f} [{lo:+.2f},{hi:+.2f}]" + (" ns" if lo < 0 < hi else "")


def bootstrap_section(d):
    """95% bootstrap intervals for the key stage-to-stage effect sizes, and for the control."""
    rng = np.random.default_rng(SEED)
    print("\n================ bootstrap intervals (Cohen's d [95% CI over prompts]; ns = interval includes 0) ================")
    saved = []
    steps = [("SFT->DPO", "olmo2_sft", "olmo2_dpo"), ("DPO->Instruct", "olmo2_dpo", "olmo2_instruct"),
             ("base->SFT", "olmo2_base", "olmo2_sft")]
    for cat in CATS:
        c = d[d.category == cat]
        res = {name: {f: boot_d(c, a, b, f, rng) for f in CTRL_FEATS[cat]} for name, a, b in steps}
        print(f"\n  {cat} (all prompts, all generations)")
        print(pd.DataFrame({k: {f: fmt_ci(v) for f, v in r.items()} for k, r in res.items()}).to_string())
        saved += [dict(category=cat, view="main", transition=k, feature=f, d=v[0], lo=v[1], hi=v[2])
                  for k, r in res.items() for f, v in r.items() if v]
    if d.model.str.endswith("_scaffold").any():
        print("\n  one-frame control: SFT->DPO on the chat template vs the plain frame (same prompts)")
        for cat in CATS:
            c = d[d.category == cat]
            ids = set(c[c.model.str.endswith("_scaffold")].prompt_id)
            if not ids:
                continue
            c = c[c.prompt_id.isin(ids)]
            pairs = {"SFT->DPO chat": ("olmo2_sft", "olmo2_dpo"), "SFT->DPO plain": ("olmo2_sft_scaffold", "olmo2_dpo_scaffold")}
            res = {k: {f: boot_d(c, a, b, f, rng) for f in CTRL_FEATS[cat]} for k, (a, b) in pairs.items()}
            print(f"\n  {cat} ({len(ids)} prompts)")
            print(pd.DataFrame({k: {f: fmt_ci(v) for f, v in r.items()} for k, r in res.items()}).to_string())
            saved += [dict(category=cat, view="control", transition=k, feature=f, d=v[0], lo=v[1], hi=v[2])
                      for k, r in res.items() for f, v in r.items() if v]
    return pd.DataFrame(saved)


def show(df, title):
    print(f"\n  {title}")
    print(df.round(2).to_string())


def select_size(frame, size):
    """Keep one OLMo size and rename its labels to the 1B-style names the rest of the script uses."""
    sized = frame.model.str.match(r"^olmo2_(7b|13b|32b)_")
    if size == "1b":
        return frame[~sized]
    keep = ~frame.model.str.startswith("olmo2_") | frame.model.str.startswith(f"olmo2_{size}_")
    out = frame[keep].copy()
    out["model"] = out.model.str.replace(f"olmo2_{size}_", "olmo2_", regex=False)
    return out


def main():
    global OUT, FIG, FIG_SLIDE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", default="1b", choices=["1b", "7b", "13b"], help="OLMo 2 size to analyse (default 1b)")
    args = ap.parse_args()
    if args.size != "1b":
        OUT = OUT / args.size
        FIG = FIG.with_name(f"olmo_stage_trace_{args.size}.png")
        FIG_SLIDE = FIG_SLIDE.with_name(f"olmo_stage_trace_slide_{args.size}.png")
    df = select_size(pd.read_csv(FEATURES), args.size)
    meta = select_size(load_meta(), args.size)
    if meta.empty or not df.model.isin(STAGES).any():
        raise SystemExit("No olmo2_* rows found: run generate.py, copy the answers to data/raw_responses, "
                         "then run extract_features.py.")
    df = df.merge(meta[KEYS + ["truncated"]], on=KEYS, how="left")
    df["truncated"] = df.truncated.fillna(False).astype(bool)
    flagged = df[(df.exclude == 1) & df.model.isin(STAGES) & (df.prompt_id != "story-0005")]
    d = df[(df.exclude == 0) & (df.n_words > 0)]
    OUT.mkdir(parents=True, exist_ok=True)
    saved = []

    print(f"{len(d)} usable rows; OLMo answers per stage: "
          + ", ".join(f"{SHORT[s]} {int((d.model == s).sum())}" for s in STAGES))
    for cat in CATS:
        c = d[d.category == cat]
        print(f"\n================ {cat} ================")
        tr = c[c.model.isin(STAGES)].groupby("model").truncated.agg(["sum", "count"]).reindex(STAGES)
        print("  hit the token cap: " + ", ".join(f"{SHORT[s]} {int(r['sum'])}/{int(r['count'])}"
                                                   for s, r in tr.iterrows()))
        for view, cc in (("all answers", c), ("only answers that ended naturally", c[~c.truncated])):
            show(means(cc, COMPARABLE, True), f"means, {view} (comparable with human text)")
            show(means(cc, AI_ONLY, False), f"means, {view} (AI-only features)")
            for name, tab in (("comparable", means(cc, COMPARABLE, True)), ("ai_only", means(cc, AI_ONLY, False))):
                saved.append(tab.assign(category=cat, view=view, group=name).reset_index(names="writer"))
        t = transitions(c[c.model.isin(STAGES)])
        print("\n  stage-to-stage change (Cohen's d; + = higher in the later stage; * = |d| >= 0.5)")
        fmt = lambda v: "" if pd.isna(v) else f"{v:+.2f}{'*' if abs(v) >= 0.5 else ''}"
        print((t.round(2).map(fmt) if hasattr(t, "map") else t.round(2).applymap(fmt)).to_string())
        saved.append(t.assign(category=cat, view="transitions").reset_index(names="feature"))

    pd.concat(saved).to_csv(OUT / "stage_trace.csv", index=False)
    print(f"\n== OLMo answers flagged exclude=1 (apart from story-0005): {len(flagged)}")
    txt = meta.set_index(KEYS).text
    for r in flagged.itertuples():
        print(f"  {SHORT[r.model]:8} {r.prompt_id:11} {txt.get((r.prompt_id, r.model, r.gen), '')[:90]!r}")

    ctrl = control(d)
    if ctrl is not None:
        ctrl.to_csv(OUT / "control.csv", index=False)
        print(f"\nsaved {OUT / 'control.csv'}")
    boot = bootstrap_section(d)
    boot.to_csv(OUT / "bootstrap.csv", index=False)
    print(f"\nsaved {OUT / 'bootstrap.csv'}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n(pip install matplotlib to also get the chart)")
        return
    fig, axes = plt.subplots(len(CHART), len(CATS), figsize=(11, 8), squeeze=False)
    for j, cat in enumerate(CATS):
        c = d[d.category == cat]
        g = c.groupby("model")[CHART].mean(numeric_only=True)
        for i, f in enumerate(CHART):
            ax = axes[i][j]
            ax.plot([SHORT[s] for s in STAGES], [g.loc[s, f] if s in g.index else np.nan for s in STAGES],
                    marker="o", color="tab:blue", label="OLMo 2 (1B)")
            if f in COMPARABLE and "human" in g.index:
                ax.axhline(g.loc["human", f], color="tab:green", ls="--", lw=1, label="human")
            ax.axhline(g.reindex(API)[f].mean(), color="tab:red", ls=":", lw=1, label="5 assistants (mean)")
            if i == 0:
                ax.set_title(cat)
            if j == 0:
                ax.set_ylabel(f)
            if i == 0 and j == 0:
                ax.legend(fontsize=7)
    fig.suptitle("Style features by OLMo 2 training stage (1 generation per prompt)")
    fig.tight_layout()
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, dpi=150)
    panels = [("story", "dash_per100", "Dashes per 100 words (stories)", True),
              ("email", "bold_per100", "Bold text per 100 words (email)", False),
              ("email", "has_subject_line", "Emails with a subject line (share)", False),
              ("story", "has_title", "Stories with a title (share)", False)]
    fig2, axes2 = plt.subplots(1, len(panels), figsize=(13, 3.3))
    for ax, (cat, f, title, show_human) in zip(axes2, panels):
        g = d[d.category == cat].groupby("model")[f].mean(numeric_only=True)
        ax.plot([SHORT[s] for s in STAGES], [g.loc[s] if s in g.index else np.nan for s in STAGES],
                marker="o", color="tab:blue", label="OLMo 2 (1B)")
        ax.axhline(g.reindex(API).mean(), color="tab:red", ls=":", lw=1.4, label="5 assistants (mean)")
        if show_human and "human" in g.index:
            ax.axhline(g.loc["human"], color="tab:green", ls="--", lw=1.4, label="human")
        ax.set_title(title, fontsize=9)
    axes2[0].legend(fontsize=7)
    fig2.tight_layout()
    fig2.savefig(FIG_SLIDE, dpi=200)
    print(f"\nsaved {OUT / 'stage_trace.csv'}, {FIG} and {FIG_SLIDE}")


if __name__ == "__main__":
    main()
