"""RQ2 grammar trace figures. Run stage_grammar.py for 1b, 7b and 13b first, then from the repo root:
    python src/olmo_tracing/plot_grammar.py

Writes three figures to results/figures/ (PNG for slides, PDF for the report):
  rq2_grammar_trajectory           slide figure: four headline story features across the four stages
  rq2_grammar_trajectory_relative  the same, divided by the human rate so all panels share one scale
  rq2_grammar_heatmap              report figure: every focus feature, transition and size as one grid
  rq2_grammar_sft_dpo              detail figure: the SFT->DPO change with 95% intervals
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from stage_grammar import FOCUS, OUT, STEP_NAMES, load_data
from stage_trace import SHORT, STAGES

FIGS = Path("results/figures")
RQ1_BIBER = Path("results/tables/biber_features.csv")
API = ["chatgpt", "claude", "deepseek", "gemini", "grok"]
SIZES = {"1b": ("OLMo 2 1B", "#2b5c8a", "o"),
         "7b": ("7B", "#2e8b6e", "s"),
         "13b": ("13B", "#7b5ea7", "^")}
PANELS = [("story", "Stories"), ("email", "Email"), ("qa", "Q&A")]
HEADLINE = ["f_44_mean_word_length", "f_40_adj_attr", "f_14_nominalizations", "f_03_present_tense"]
LABELS = {
    "f_44_mean_word_length": "Word length",
    "f_40_adj_attr": "Attributive adjectives",
    "f_14_nominalizations": "Nominalizations",
    "f_25_present_participle": "-ing clauses",
    "f_51_demonstratives": "Demonstratives (before a noun)",
    "f_07_second_person_pronouns": "You (second person)",
    "f_01_past_tense": "Past tense",
    "f_49_emphatics": "Emphatics",
    "f_03_present_tense": "Present tense",
    "f_19_be_main_verb": "Be as main verb",
    "f_10_demonstrative_pronoun": "Demonstrative pronouns",
}
UNITS = {"f_44_mean_word_length": "letters per word"}


def load_effects():
    """Saved effect sizes for all three sizes in one table."""
    frames = []
    for size in SIZES:
        path = OUT / f"grammar_effects_{size}.csv"
        if not path.exists():
            raise SystemExit(f"Missing {path}: run stage_grammar.py --size {size} first.")
        frames.append(pd.read_csv(path).assign(size=size))
    e = pd.concat(frames)
    e["significant"] = e.significant.astype(str).str.lower() == "true"
    return e


def feature_order(e):
    """Focus features sorted by their average SFT->DPO change in stories (largest increase on top)."""
    s = e[(e.category == "story") & (e.transition == "SFT->DPO") & e.feature.isin(FOCUS)]
    return s.groupby("feature").d.mean().sort_values().index.tolist()


def save(fig, name):
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / f"{name}.png", dpi=200)
    fig.savefig(FIGS / f"{name}.pdf")
    plt.close(fig)
    print(f"Wrote {FIGS / name}.png and .pdf")


def stage_means(category):
    """Mean of each headline feature at each stage and size, plus the RQ1 reference levels for the
    same category: each assistant's mean, their average, and the human references."""
    means = {size: load_data(size).query("category == @category").groupby("model")[HEADLINE].mean()
                   .reindex(STAGES) for size in SIZES}
    ref = None
    if RQ1_BIBER.exists():
        r = pd.read_csv(RQ1_BIBER)
        r = r[r.prompt_id.str.startswith(category)]
        per_model = r[r.model.isin(API)].groupby("model")[HEADLINE].mean()
        ref = {"per model": per_model, "5 assistants": per_model.mean(),
               "human": r[r.model == "human"][HEADLINE].mean()}
    return means, ref


def trajectory(means, ref, category="story"):
    """Slide figure: mean of each headline feature at each stage, one line per OLMo size. The shaded
    band is the range of the five assistants (lowest to highest model), the dotted line their
    average, and the dashed line the human references. Each panel has its own scale."""
    # a narrower canvas makes text and markers larger once the figure is scaled to the page width
    fig, axes = plt.subplots(1, len(HEADLINE), figsize=(10.5, 3.6))
    x = range(len(STAGES))
    for ax, feat in zip(axes, HEADLINE):
        if ref is not None:
            lo, hi = ref["per model"][feat].min(), ref["per model"][feat].max()
            ax.axhspan(lo, hi, color="#c8753d", alpha=0.15, label="5 assistants (range)")
            ax.axhline(ref["5 assistants"][feat], color="#c8753d", linestyle=":", linewidth=2,
                       label="5 assistants (average)")
            ax.axhline(ref["human"][feat], color="#555555", linestyle="--", linewidth=1.5, label="human")
        for size, (label, color, marker) in SIZES.items():
            ax.plot(x, means[size][feat], marker=marker, color=color, linewidth=2, label=label)
        ax.set_xticks(list(x))
        ax.set_xticklabels([SHORT[s].replace("Instruct", "RLVR") for s in STAGES], fontsize=9.5)
        ax.tick_params(axis="y", labelsize=9.5)
        ax.set_title(LABELS[feat], fontsize=12)
        ax.set_ylabel(UNITS.get(feat, "per 100 tokens"), fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    handles, labels = axes[0].get_legend_handles_labels()
    order = [labels.index(l) for l in [SIZES[s][0] for s in SIZES] if l in labels] + \
            [i for i, l in enumerate(labels) if l not in [SIZES[s][0] for s in SIZES]]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="lower center",
               ncol=len(labels), fontsize=9.5, frameon=False)
    fig.tight_layout(rect=[0, 0.09, 1, 1])
    save(fig, "rq2_grammar_trajectory")


def heatmap(e):
    """Report figure: Cohen's d for every focus feature, stage transition and size; a dot marks
    changes that survive the Benjamini-Hochberg correction."""
    order = feature_order(e)[::-1]                      # largest increase in the top row
    cols = [(t, s) for t in STEP_NAMES for s in SIZES]
    lim = 1.5

    fig, axes = plt.subplots(1, 3, figsize=(14, 5.6), sharey=True, layout="constrained")
    for ax, (cat, title) in zip(axes, PANELS):
        c = e[(e.category == cat) & e.feature.isin(FOCUS)].set_index(["feature", "transition", "size"])
        grid = np.array([[c.d.get((f, t, s), np.nan) for t, s in cols] for f in order])
        sig = np.array([[bool(c.significant.get((f, t, s), False)) for t, s in cols] for f in order])
        im = ax.imshow(grid, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
        ys, xs = np.nonzero(sig)
        ax.scatter(xs, ys, s=10, color="black")
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels([SIZES[s][0].replace("OLMo 2 ", "") for _, s in cols], fontsize=8)
        for i, t in enumerate(STEP_NAMES):
            ax.text(i * len(SIZES) + 1, -0.75, t, ha="center", fontsize=9)
            if i:
                ax.axvline(i * len(SIZES) - 0.5, color="white", linewidth=3)
        ax.set_title(title, pad=20, fontsize=12)
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels([LABELS.get(f, f) for f in order])
    cbar = fig.colorbar(im, ax=axes, shrink=0.8)
    cbar.set_label("Cohen's d (red = increase, blue = decrease)")
    fig.suptitle("Change in grammar features at each training stage "
                 "(dot = survives Benjamini-Hochberg, q < 0.05)", fontsize=11)
    save(fig, "rq2_grammar_heatmap")


def forest(e):
    """Detail figure: the SFT->DPO change with 95% intervals; filled markers survive the correction,
    open markers do not."""
    e = e[(e.transition == "SFT->DPO") & e.feature.isin(FOCUS)]
    order = feature_order(e)
    offsets = {"1b": -0.22, "7b": 0.0, "13b": 0.22}

    fig, axes = plt.subplots(1, 3, figsize=(12, 5.5), sharey=True, sharex=True)
    for ax, (cat, title) in zip(axes, PANELS):
        c = e[e.category == cat]
        for size, (label, color, marker) in SIZES.items():
            s = c[c["size"] == size].set_index("feature").reindex(order)
            y = np.arange(len(order)) + offsets[size]
            ax.errorbar(s.d, y, xerr=[s.d - s.lo, s.hi - s.d], fmt="none", ecolor=color,
                        capsize=2, linewidth=1)
            filled = s.significant.fillna(False).astype(bool).values
            ax.scatter(s.d[filled], y[filled], marker=marker, color=color, s=30, label=label)
            ax.scatter(s.d[~filled], y[~filled], marker=marker, facecolors="white",
                       edgecolors=color, s=30)
        ax.axvline(0, color="grey", linewidth=0.8)
        ax.set_title(title)
        ax.set_xlabel("Change from SFT to DPO (Cohen's d)")
        ax.grid(axis="x", alpha=0.3)
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels([LABELS.get(f, f) for f in order])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.suptitle("Grammar changes from SFT to DPO (bars: 95% interval; "
                 "filled: survives Benjamini-Hochberg, open: does not)", fontsize=10)
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    save(fig, "rq2_grammar_sft_dpo")


def main():
    e = load_effects()
    means, ref = stage_means("story")
    trajectory(means, ref)
    heatmap(e)
    forest(e)


if __name__ == "__main__":
    main()