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
  prompts/         the ~300 fixed prompts (Q&A / practical writing / creative), by genre
  raw_responses/   k=5 generations per prompt per model, logged with model version + date
  human_refs/      HC3 subset (Q&A) and WritingPrompts subset (creative), for comparison

src/
  collection/      scripts that query Claude / ChatGPT / DeepSeek / Gemini / Grok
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

- Fix temperature and log it for every generation (confound control from the proposal's
  Risks section).
- Log model name, version string, and collection date for every response
  (temperature and model-version drift matter most for whichever model updates most
  frequently — check each provider's changelog periodically).
- k = 5 generations per prompt per model, stored under
  `data/raw_responses/<model>/<prompt_id>/gen_0..4.json`.

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

API keys go in a local `.env` (gitignored) — never commit keys.
