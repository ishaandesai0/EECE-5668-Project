# Where Does the AI Voice Come From? Shared and Model-Specific Style in LLM Writing

EECE 5668 (Large Language Models) — Fall 2026 course project
Team: Ishaan Desai, Stephany Erhabor, Shivam Patel

## Research Questions

- **RQ1 — Measuring style.** Which stylistic features are common to LLMs as a
  group (relative to humans), and which distinguish individual models?
- **RQ2 — Tracing the source.** Which post-training stage (base → SFT → DPO →
  RLVR, released as "Instruct") introduces each feature?
- **RQ3 — Reducing homogenized style.** Can we make model writing more varied
  and human-like without sacrificing quality?

See `reports/midterm_report/` for the midterm write-up, `reports/final_report/` for the final report, and
`TIMELINE.md` for the week-by-week plan and all results with their numbers.

## Status

RQ1 (style and grammar classifiers) is done. RQ2 is done: the stage trace at 1B, 7B and 13B, the one-frame
control, the preference-data check, the grammar trace and the on-task audit. RQ3 has its first results
(Verbalized Sampling on DeepSeek and Gemini, with Self-BLEU, Distinct-n and a human-likeness score); the on-task
audit and the opener classifier (RQ1) are in progress. Final presentation Mon Dec 7, final report Mon Dec 14.

## Pipeline order

1. `src/prompts/build_prompts.py` -> `data/prompts/prompts.jsonl` (already built)
2. `src/collection/collect.py` -> `data/raw_responses/<assistant>/`
3. `src/olmo_tracing/generate.py` (needs a GPU; see its README) -> `data/raw_responses/olmo2_*/`
4. `src/features/extract_features.py`, then `extract_biber.py` -> `results/tables/features.csv`, `biber_features.csv`
5. `src/classifier/classify.py`, `classify_grammar.py` -> RQ1 results
6. `src/olmo_tracing/stage_trace.py` -> RQ2 results (stage trace, control, intervals)
7. `src/olmo_tracing/preference_check.py` -> RQ2 "why" (what the DPO preference data rewards)
8. `src/olmo_tracing/stage_grammar.py`, `plot_grammar.py` -> RQ2 grammar trace; `ai_likeness.py` -> P(AI) by stage;
   `sample_audit.py` -> the blind on-task audit
9. `src/interventions/verbalized_sampling.py` (paid API calls) -> `data/raw_responses/<model>_vs/`, then
   `diversity.py` -> RQ3 diversity results

`data/raw_responses/` and `results/` are not committed; the raw responses are shared through the team Drive.


## Repo layout

```
data/
  prompts/         prompts.jsonl — the 300 fixed prompts (100 qa / 100 email / 100 story),
                    each already paired with a human_reference; built by src/prompts/
  raw_responses/   k=5 generations per prompt per model, logged with model version + date;
                    also olmo2_base/sft/dpo/instruct folders from RQ2 and olmo2_<stage>_scaffold
                    folders from the one-frame control (see src/olmo_tracing/)
  human_refs/      unused by the current pipeline: human references ship bundled inside
                    data/prompts/prompts.jsonl (sources in data/human_refs/README.md)
  wordlists/       published word lists (Juzek & Ward, Kobak et al.) + stop words; sources
                    in data/wordlists/README.md
  splits/          split.json — the 80/20 train/test split by prompt (seed 5668); everyone
                    uses this file

src/
  prompts/         build_prompts.py — generates data/prompts/prompts.jsonl from
                    HC3 (qa), AESLC (email), WritingPrompts (story); seeded, rerun only
                    if the prompt set itself needs to change
  collection/      collect.py — queries Claude / ChatGPT / DeepSeek / Gemini / Grok with the
                    locked settings; resumable. See src/collection/README.md for commands
  features/        extract_features.py — RQ1 style features (one row per response);
                    extract_biber.py — Biber grammatical features (spaCy + pybiber; slow,
                    run once); rank_words.py — descriptive AI-vs-human word rankings.
                    See src/features/README.md
  classifier/      make_split.py — the 80/20 split; classify.py — which model wrote it,
                    and human vs AI; classify_grammar.py — adds the grammatical features.
                    See src/classifier/README.md
  olmo_tracing/    RQ2 — generate.py runs the same 300 prompts through OLMo 2 base/SFT/DPO/
                    Instruct (1B) on a GPU and writes the answers in collect.py's layout;
                    run_olmo.sbatch is the Slurm wrapper; stage_trace.py compares the features across stages (plus the control and bootstrap intervals);
                    preference_check.py tests what the DPO preference data rewards;
                    stage_grammar.py and plot_grammar.py trace the Biber features across stages;
                    ai_likeness.py scores each stage with the RQ1 human-vs-AI classifier;
                    sample_audit.py draws and summarizes the blind on-task audit.
                    See src/olmo_tracing/README.md
  interventions/   RQ3 — verbalized_sampling.py asks once for five responses (Zhang et al., 2025);
                    diversity.py computes Self-BLEU and Distinct-n, also on the first 50 words.
                    See src/interventions/README.md

notebooks/         exploratory analysis, scratch work
results/
  figures/         scripted charts (regenerated, not committed)
  tables/          features.csv, biber_features.csv, word_rankings/, classifier/, olmo_trace/
                    (regenerated by the scripts, not committed). features.csv also holds the
                    olmo2_* rows (14,069 rows in all); classify.py ignores them
reports/
  midterm_report/  the submitted report (PDF) and presentation
  figures/         RQ2 charts for the final presentation and report
  tables/          committed result tables: rq2_audit/, rq2_grammar/, rq2_preference/, rq3_diversity/
  final_report/    the final report (LaTeX source and PDF)
```

## Data collection conventions

- Generation settings, locked for every model: **temperature 1.0** (must be >0 — at 0 all
  k=5 generations would be identical, breaking RQ3's diversity measurement; 1.0 because
  Claude's current models only accept their default, so 1.0 for everyone keeps sampling
  identical), **max tokens 4000** (a safety stop, not a target — tokenizers differ, Claude
  needs ~2 tokens/word vs ~1.3-1.5 for the others, so a tight cap would give each model a
  different word budget; you pay only for tokens generated), **no custom system prompt**
  (provider default only). Everything else (top_p, etc.) left at provider defaults.
- Models: claude-sonnet-5-5, gpt-6-sol, gemini-3.8-flash, deepseek-flash, grok-4.3, each with
  hidden reasoning turned off or measured (the `reason_tok` column in `--audit`).
- Log model name, version string, and collection date for every response
  (model-version drift matters most for whichever model updates most frequently — check
  each provider's changelog periodically).
- k = 5 generations per prompt per model, stored under
  `data/raw_responses/<model>/<prompt_id>/gen_0..4.json`.

## Setup

```bash
python -m venv venv
source venv/bin/activate
# Windows (Git Bash): source venv/Scripts/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm   # only needed for extract_biber.py
```

API keys go in a local `.env` (gitignored; copy `.env.example`) — never commit keys.

### Cluster (Explorer, RQ2)

- Logins need an SSH key from Nov 6, 2026 (passwords stop working). Research Computing
  generates one for you: download `<username>-<date>` and `.pub` from
  ood.explorer.northeastern.edu (Files -> Home -> `.ssh`, show dotfiles) into `~/.ssh` on
  your machine, and point MobaXterm at the private key (Advanced SSH settings).
- GPU environment, job commands, V100 PyTorch note: see `src/olmo_tracing/README.md`.