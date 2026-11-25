# RQ2: tracing style features through OLMo 2's training stages

Run the same 300 prompts (`data/prompts/prompts.jsonl`) through four OLMo 2 1B checkpoints, then apply
the `src/features` pipeline to the answers. The question: at which stage does each style feature
(dashes, markdown, closing offers, titles, grammar) first appear or sharpen? Checkpoints show *when*,
not *why*.

| Stage | Label in `data/raw_responses/` | Checkpoint | Prompt format |
|---|---|---|---|
| Base | `olmo2_base` | `allenai/OLMo-2-0425-1B` | plain frame: `Request:\n{prompt}\n\nResponse:\n`, stops at the next `\nRequest:` |
| SFT | `olmo2_sft` | `allenai/OLMo-2-0425-1B-SFT` | the model's chat template, no system prompt |
| DPO | `olmo2_dpo` | `allenai/OLMo-2-0425-1B-DPO` | chat template |
| RLVR (released as Instruct) | `olmo2_instruct` | `allenai/OLMo-2-0425-1B-Instruct` | chat template |

The base model cannot follow a chat format, so it gets a plain request/response frame. We avoid
`###` headers because they are markdown (they could prime the base model to write markdown, one of
the features we measure) and a stop rule on `###` would cut off the model's own headers. `--scaffold-all` is the control for that: it runs sft, dpo and instruct with the base scaffold instead of their chat template (saved as `olmo2_<stage>_scaffold`; base already uses the scaffold, so it is skipped), to check that stage differences are not format differences. Use it with `--limit` for a subset.

Sampling: temperature 1.0, top-p 1.0, top-k off, float16 (V100s have no bfloat16), `max_new_tokens`
1500 by default (the API runs used a 4000-token cap). Output goes to
`data/raw_responses/olmo2_<stage>/<prompt_id>/gen_<k>.json`, same schema as `collect.py`. The script
is resumable: finished files are skipped.

## Running it

```bash
python src/olmo_tracing/generate.py --help
# smoke test: 2 prompts per category, 1 generation, all four stages
python src/olmo_tracing/generate.py --stages base sft dpo instruct --limit 2 --k 1 --batch-size 6
# gen 0: one generation per prompt per stage (1,200 answers)
python src/olmo_tracing/generate.py --stages base sft dpo instruct --k 1 --batch-size 48
# one-frame control: tuned stages with the base scaffold, first 30 prompts per category
python src/olmo_tracing/generate.py --stages sft dpo instruct --scaffold-all --limit 30 --k 1 --batch-size 32
```

`run_olmo.sbatch` is the full-run Slurm wrapper (`mkdir -p logs` first). To rerun one stage after
changing it, delete that stage's folder first (for example `data/raw_responses/olmo2_base`), because
finished files are skipped.

## Cluster notes (Explorer)

- **Login**: SSH key required from Nov 6, 2026 (see the root README).
- **Environment**: `module load python/3.13.5 cuda/12.8.0`, then the repo's `venv`. The V100s have no
  kernels in the newest CUDA 12.8 PyTorch wheels, so install the CUDA 12.6 build on a compute node:
  `pip install torch --index-url https://download.pytorch.org/whl/cu126`, plus `transformers`,
  `accelerate`, `huggingface_hub` and `pandas`.
- **Installs and downloads**: do them in a batch job, not on the login node, which kills big
  processes with `Killed` (out of memory). For downloads, set `HF_HUB_DISABLE_XET=1` and use
  `snapshot_download(repo, max_workers=2)`.
- **GPU jobs**: `sbatch --partition=gpu-short --gres=gpu:1 --cpus-per-task=4 --mem=32G ...`. Batch
  size 48 sits near the V100's memory limit for the long-answer stages; use `--batch-size 32` if a
  job reports `OutOfMemoryError`.
- **Git on the cluster**: set an identity once per repo (`git config user.email ...`,
  `git config user.name ...`) before committing.
- **Getting results to a laptop**: `tar -czf olmo_gen0.tgz data/raw_responses/olmo2_*`, download it
  through MobaXterm's file panel, extract into `data/raw_responses`, then run
  `src/features/extract_features.py`.

## Stage trace

`python src/olmo_tracing/stage_trace.py` (repo root) reads `results/tables/features.csv` and each answer's
`truncated` flag and prints, per category: how many answers hit the token cap; the mean of each style feature
per stage (with human text and the 5 assistants for reference, for all answers and for answers that ended
naturally); and the stage-to-stage change as an effect size (Cohen's d, `*` = |d| >= 0.5). It also lists OLMo
answers flagged as refusals; compares the one-frame control (`olmo2_*_scaffold`) with the chat-template runs on
the same prompts; and gives 95% bootstrap intervals for the key effect sizes (prompts resampled with all their
generations, 2,000 resamples, seed 5668). It writes `stage_trace.csv`, `control.csv` and `bootstrap.csv` to
`results/tables/olmo_trace/` and two charts to `results/figures/` (matplotlib optional).

On Windows PowerShell, save the output with `| Out-File -Encoding utf8 trace.txt`; plain `>` writes UTF-16.

Known issues: base often does not end its answer (about 20% hit the cap, mostly rambling; the `\nRequest:` stop
string rarely fires), so use the natural-ending view when comparing base. The tuned stages on the plain frame do
not ramble, so this is a base-model trait. Outside the control, base also uses a different frame than the tuned
stages. Sampling is pure (top-p 1.0, top-k off), which lets 1B text drift; changing it means rerunning all four
stages. Bootstrap intervals on sparse features (mostly zeros, small subsets) can be unreliable: if the estimate
sits at the edge of its interval, trust the direction, not the width.

## Preference-data check

`python src/olmo_tracing/preference_check.py [--n 40000] [--seed 5668] [--boot 500]` (repo root) asks whether the
data used for OLMo 2 1B's DPO stage rewards the habits that appear at DPO. It samples chosen/rejected pairs,
measures them with the same `extract()` features as the trace, and compares chosen with rejected: all pairs,
length-matched pairs, within each generator model (fixed effects), pairs whose rejected answer is the SFT
model's own, by source, and by a keyword guess at prompt type. It takes about two minutes and writes
`results/tables/preference_check/preference_check.csv`. On Windows PowerShell, save text output with
`| Out-File -Encoding utf8 pref_check.txt`.

One-time download (about 1.3 GB, gitignored):
```bash
pip install huggingface_hub
python -c "from huggingface_hub import snapshot_download; snapshot_download('allenai/olmo-2-0425-1b-preference-mix', repo_type='dataset', local_dir='.cache/olmo_pref', allow_patterns=['data/*','README.md'])"
```

Notes: chosen and rejected answers almost never come from the same model (about 0.01% of pairs), so "chosen" is
confounded with "written by a stronger model"; the within-generator view is the control for that. `win` is the
share of differing pairs where chosen is higher (more informative than d_z for mostly-zero features such as bold
or dashes); a feature is "favored" only if the sign test survives Holm correction, win is at least 55%, and the
mean points the same way. The preference labels very likely come from an LLM judge (not verified for this mix), so
write "preferred in the training data". Results are correlational.

## Larger sizes (`--size`)

`generate.py --size 7b` (or `13b`) runs the same prompts through the OLMo 2 7B/13B checkpoints (labels
`olmo2_7b_<stage>`; default batch size 32 for 1b, 8 for 7b, 4 for 13b), and `stage_trace.py --size 7b` analyses them
(outputs in `results/tables/olmo_trace/7b/` and `results/figures/olmo_stage_trace_7b.png`).

On Explorer, 7B wants a big GPU: the checkpoints are 15 GB each (the 7B base is 29 GB, stored in fp32), so a V100
only fits a batch of about 8, while an H200 (`--gres=gpu:h200:1 --dtype bfloat16 --batch-size 32`, partition `gpu` or
`gpu-short`) ran a full four-stage pass of all 300 prompts in 26 minutes. Download the checkpoints (about 73 GB for
7B) to `/scratch/$USER/hf` in a batch job with `HF_HUB_DISABLE_XET=1`, and set `export HF_HOME=/scratch/$USER/hf` in
every job that loads them; the 1B checkpoints stay in the default cache. 13B (about 130 GB of checkpoints) ran as four
one-stage jobs on `gpu-short` (about 30 minutes of wall time; the partition runs two of your jobs at a time, so the other
two wait with `QOSMaxJobsPerUserLimit`).

## AI-likeness by stage

`python src/olmo_tracing/ai_likeness.py` (repo root) applies the RQ1 human-vs-AI classifier (`classify.py`: same
features a human reference can show, same pipeline) to the OLMo answers at every stage and size. It is trained on the
human references and the five assistants of each category; their own scores are out-of-fold, and the first line per
category prints the held-out AUC as a check against the RQ1 numbers. It writes
`results/tables/olmo_trace/ai_likeness.csv`. The score is relative (stage against stage), not a quality measure.

## Grammar trace (`stage_grammar.py`, `plot_grammar.py`)

Traces the 66 Biber grammatical features (see `src/features/README.md`) across the four stages. Run from the repo
root, after `python src/features/extract_biber.py --olmo` (about 1.5 hours for all three sizes) and
`python src/features/extract_features.py` (supplies category, exclude and n_words):

```bash
python src/olmo_tracing/stage_grammar.py --size 7b   # also --size 1b and --size 13b
python src/olmo_tracing/plot_grammar.py              # after all three sizes have run
```

- Effect sizes: Cohen's d for every feature, category and transition, with 95% bootstrap intervals over prompts
  (`boot_d` from `stage_trace.py`, seed 5668, so the method matches the style trace).
- Significance: each prompt's answers are averaged per stage, compared with a paired Wilcoxon test, and all tests for
  a size are corrected with Benjamini-Hochberg (significant = q < 0.05).
- Focus features: 11 features fixed before any OLMo results (`FOCUS`): the RQ1 grammar fingerprints and AI-vs-human
  differences, plus the features Reinhart et al. (2025) found most overused by instruction-tuned models.
- Robustness (focus features): recomputed on length-matched prompts (the two stages' answers within 30% of each
  other's length, as in RQ1) and on answers that ended naturally.
- Outputs: `results/tables/olmo_trace/grammar/grammar_effects_<size>.csv` (all features: d, interval, p, q,
  significant, focus) and `grammar_robustness_<size>.csv`; figures `rq2_grammar_trajectory`, `rq2_grammar_heatmap`
  and `rq2_grammar_sft_dpo` in `results/figures/` (PNG for slides, PDF for the report). Final copies are in
  `reports/tables/rq2_grammar/` and `reports/figures/`.
- Notes: 7B and 13B are the main evidence (the parser is less reliable on 1B text); 1B k=5 is the check. Base -> SFT
  mixes training stage and prompt frame (the control exists only at 1B), and 1B comes from a different release than
  7B/13B.

## On-task audit (`sample_audit.py`)

Checks whether OLMo answers do what the prompt asked. Draws 5 answers per size x stage x category (1B and 7B, 120
total, seed 5668), shuffles them, and hides the size and stage:

```bash
python src/olmo_tracing/sample_audit.py              # writes audit_blind.csv (to label) and audit_key.csv
python src/olmo_tracing/sample_audit.py --summarize  # after audit_labeled.csv is saved
```

Labels: **on** (does the task in the requested form), **partly** (right topic or form but drifts, rambles, repeats or
breaks off), **off** (wrong form or topic, garbled, continues the prompt, or meta-text). Files are in
`results/tables/olmo_trace/audit/`. Labels came from two independent LLM passes, with disagreements decided by an author.
