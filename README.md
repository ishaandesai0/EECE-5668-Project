# Where Does the AI Voice Come From? Shared and Model-Specific Style in LLM Writing

EECE 5668 (Large Language Models) — Fall 2026 course project
Team: Ishaan Desai, Stephany Erhabor, Shivam Patel

## Research Questions

- **RQ1 — Measuring style.** Which stylistic features are common to LLMs as a
  group (relative to humans), and which distinguish individual models?
- **RQ2 — Tracing the source.** Which post-training stage (base → SFT → DPO →
  instruct) introduces each feature?
- **RQ3 — Reducing homogenized style.** Can we make model writing more varied
  and human-like without sacrificing quality?

See `reports/proposal.pdf` for the full write-up (motivation, related work,
methods) and `TIMELINE.md` for the week-by-week plan.

## Repo layout

```
data/
  prompts/         prompts.jsonl — the 300 fixed prompts (100 qa / 100 email / 100 story),
                    each already paired with a human_reference; built by src/prompts/
  raw_responses/   k=5 generations per prompt per model, logged with model version + date
  human_refs/      unused by the current pipeline — human references now ship bundled
                    inside data/prompts/prompts.jsonl instead of a separate corpus sample

src/
  prompts/         build_prompts.py — generates data/prompts/prompts.jsonl from
                    HC3 (qa), AESLC (email), WritingPrompts (story); seeded, rerun only
                    if the prompt set itself needs to change
  collection/      collect.py — queries Claude / ChatGPT / DeepSeek / Gemini / Grok with the
                    locked settings; resumable. See src/collection/README.md for commands
  features/        RQ1 feature extraction (overused words, markdown, sentence-length
                    variance, lexical diversity, hedging, Reinhart et al. grammatical features)
  classifier/       RQ1 logistic-regression fingerprint classifier + human-distance comparison
  olmo_tracing/    RQ2 — run fixed prompts through OLMo 2 base/SFT/DPO/instruct checkpoints
  interventions/   RQ3 — prompting interventions + LoRA fine-tuning, Self-BLEU/Distinct-n,
                    LLM-as-judge pairwise eval

notebooks/         exploratory analysis, scratch work
results/
  figures/
  tables/
reports/
  proposal.pdf
  midterm_report/
  final_report/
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
pip install -r requirements.txt
```

API keys go in a local `.env` (gitignored; copy `.env.example`) — never commit keys.
