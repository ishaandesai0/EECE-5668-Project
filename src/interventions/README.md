# src/interventions/ (RQ3: more varied writing)

Three scripts. Run them from the repo root with the venv active. `verbalized_sampling.py` calls paid APIs (keys in
`.env`, the same as `src/collection/collect.py`); `diversity.py` and `audit_vs.py` are free and work on saved answers.
`diversity.py` needs `sacrebleu` (`pip install sacrebleu`).

## verbalized_sampling.py

Instead of asking a model the same prompt five separate times (the RQ1 baseline), ask once for five responses, each
with the probability the model gives it, using the authors' published user prompt (Zhang et al., 2025): "sample at
random from the tails of the distribution, such that the probability of each response is less than 0.10"
(`--variant full` removes the cap). Everything else follows RQ1 and reuses `collect.py`: the same models and IDs,
temperature, reasoning settings and retries (at most 8 attempts per call). One change: the output cap goes from 4,000
to `--max-tokens` (default 12,000), because five stories in one reply are long.

Each response is saved as its own answer in the baseline layout, so the feature scripts and `diversity.py` read it
unchanged:

    data/raw_responses/<model>_vs/<prompt_id>/gen_0.json ... gen_4.json    (--variant full: <model>_vs_full)

Each file also records the stated probability and its position in the reply. The whole reply is kept in
`<prompt_id>/_raw.json` (with `reply_status`: `ok`, `truncated` or `parsed_N`), which the feature scripts ignore.
It runs on the held-out test prompts by default (`data/splits/split.json`, 59 prompts after `story-0005`).

```bash
python src/interventions/verbalized_sampling.py --dry-run --models deepseek gemini   # show the prompt and plan, no calls
python src/interventions/verbalized_sampling.py --models deepseek --limit 1          # pilot: 3 prompts
python src/interventions/verbalized_sampling.py --audit --models deepseek --limit 1  # parsed, truncated, tokens
python src/interventions/verbalized_sampling.py --models deepseek gemini             # full run
```

**Cost.** Always pass `--models`: without it the script runs every model that has a key in `.env`, including the
expensive ones. Pilot first, set a spend limit on each provider's dashboard, and check `--audit` before using
`--retry-bad`, because every rerun is billed again. The DeepSeek and Gemini runs (59 calls each) cost about $0.05 for
DeepSeek (51,624 tokens); Gemini used 98,226 output tokens including hidden reasoning.

**Notes.** Gemini's thinking cannot be switched off (level "low"), and verbalized-sampling replies used about 350
reasoning tokens per call against at most 2 per response in the baseline; they are billed as output. The replies are
also much shorter than baseline answers (DeepSeek stories 933 to 161 words), so compare diversity on the
length-matched columns. If a provider caps output below 12,000 tokens, rerun with the cap it names.

## diversity.py

How much do a model's answers to the same prompt repeat each other? Per prompt and model it computes Self-BLEU
(Zhu et al., 2018; each answer scored against the model's other answers, 0 to 100, higher means more repeated
wording) and Distinct-n for n = 1, 2, 3 (Li et al., 2016; unique over total n-grams in the pooled answers, higher
means more varied). Scores are averaged per model and category with 95% intervals that resample prompts
(1,000 resamples, seed 5668), as in the RQ2 scripts.

Both measures depend on length, so each is also computed on the first L words of every answer (columns ending in
`_L50`, `--length` to change it); compare conditions on those. Text is prepared as in RQ1 (`extract_features.py`:
subject lines, story titles and closing offers removed), `story-0005` and refusal-like answers are excluded, and a
prompt needs at least two usable answers. Humans have one reference per prompt, so there is no human value.

```bash
python src/interventions/diversity.py --split test                                  # the five assistants (baseline)
python src/interventions/diversity.py --split test --models deepseek deepseek_vs gemini gemini_vs
python src/interventions/diversity.py --split test --models olmo2_sft olmo2_dpo olmo2_instruct   # by training stage
```

It writes `results/tables/diversity/diversity_by_prompt.csv` and `diversity_summary.csv` (overwritten on each run, so
put every model you want to compare in one command). Final copies are in `reports/tables/rq3_diversity/`.

**Reading the numbers.** The measures count shared wording, not shared plots, so a low Self-BLEU does not prove
varied ideas. OLMo and the assistants were sampled with different settings, so do not compare them with each other;
compare stages within OLMo, or a model with its `_vs` version. Leave the base model out of stage comparisons, since
its answers mostly do not do the task. Neither script measures quality.

## audit_vs.py

Blind on-task audit of the verbalized-sampling (VS) answers, the quality check for RQ3, with the same labels as the RQ2
audit: **on** (does the task in the requested form), **partly** (right topic or form, but drifts, rambles, repeats or
breaks off) and **off** (wrong form or topic, garbled, continues the prompt, or meta-text). For DeepSeek and Gemini it
draws 5 held-out test prompts per category and, for each prompt, one random baseline answer and one random VS answer
(60 answers), shuffles them and hides the model and condition (seed 5668).

```bash
python src/interventions/audit_vs.py               # writes audit_vs_blind.csv/.txt (to label) and audit_vs_key.csv
python src/interventions/audit_vs.py --summarize   # after labels_<name>.csv files (columns id,label) are saved
```

Files go to `results/tables/rq3_audit/` (final copies in `reports/tables/rq3_audit/`). Label with at least two
independent labelers, each in a fresh chat (the blind file is split into batches of 15 answers to paste). The summary
prints pairwise agreement and Cohen's kappa, majority-vote counts by model, category and condition, and lists answers
with no majority for an author to decide.

Results (Claude Opus 5.5 at max effort and at medium effort, ChatGPT gpt-6): VS stayed on task. On-task answers out of 30
(VS / baseline): 30 / 30, 30 / 29 and 27 / 26 for the three labelers; majority vote 30 / 29; none off-task, and the
"partly" calls fall in both conditions. Raw agreement is 88-98% pairwise (53 of 60 unanimous). Kappa is uninformative
(0.00-0.23) because one labeler marked every answer on-task, so report raw agreement and counts. The audit is near
ceiling: it rules out a large drop in task-following, not a small one, and it does not measure writing quality. Do not
open `audit_vs_key.csv` until labeling is finished, since it reveals the condition.
