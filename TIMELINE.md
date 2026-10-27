# Project Timeline

Course meets Mondays. Key fixed dates: **midterm report + presentation — Mon Nov 9**
(moved from Nov 2 — confirmed via TA, as of 10/20), **final report + presentation —
Mon Dec 14**. Proposal (submitted 10/5) scoped RQ1 as the guaranteed midterm milestone,
RQ2 as the core contribution, and RQ3's LoRA fine-tune as a stretch goal.

Dates below are working targets, not hard deadlines except the two in bold.

## Phase 0 — Setup (done Oct 26; planned for Oct 18)
- [x] Repo skeleton
- [x] Generation settings locked: temperature 1.0 (Claude only accepts its default), max tokens
      4000 (tokenizers differ, so a tight cap isn't a fair word budget), no custom system prompt
- [x] ~300 prompts finalized — `data/prompts/prompts.jsonl` (100 qa / 100 email / 100
      story + human reference each) via `src/prompts/build_prompts.py`. Two rounds of
      cleanup fixes applied (detokenization bug, then spacing/garbled-word issues in
      stories + emails) and rebuilt — verified clean.
- [x] API/account access for all 5 models — keys set up and smoke-tested (`--limit 2 --k 1`):
      claude-sonnet-5-5, gpt-6-sol, gemini-3.8-flash (billing enabled), deepseek-flash, grok-4.3.
      Each passed: 0 truncated, no hidden reasoning tokens, no errors.
- [x] Collection script `src/collection/collect.py` — resumable, retries, failure log, `--audit`

## Phase 1 — Data collection (Oct 26 → Oct 28; ~1 week behind the Oct 19-25 plan; runs finished Oct 27)
- [x] Run all 300 prompts × 5 models × k=5 generations — done Oct 27: 7,500 responses, 0 failed,
      0 truncated, one model version per model (claude-sonnet-5-5, gpt-6-sol, gemini-3.8-flash,
      deepseek-flash, grok-4.3). Est. spend from token counts: Claude ~$13, ChatGPT ~$3.90,
      Gemini ~$3.70, DeepSeek ~$1.10, Grok ~$0.90 (confirm on the provider consoles)
- [x] `--audit` shows missing 0 for every model
- [x] Back up `data/raw_responses`: zipped (7,500 files, 11 MB, count verified) and uploaded to
      Drive. It's gitignored on purpose, don't commit it
- [x] Sanity-check (`src/collection/sanity_check.py`, Oct 27): no systematic refusals or junk.
      Exclude from analysis: prompt `story-0005` (cites music "listed below" that no model
      received) and the 8 refusal-like responses (Gemini story-0034 x4 safety refusals, Grok
      story-0014 and story-0036 x1 each, Claude story-0005 x2). Drop refusals from the style
      features but report the counts (0.1% of 7,500)
- [x] First draft of RQ1 feature extraction script — works on human responses now,
      extend once AI responses are in
- **Note:** qa and email human references have no line breaks (AESLC/HC3 source data
  strips paragraph structure — not a bug, inherent to those sources). Markdown/bullet/
  bold/line-break features are only meaningful for the **story** category; don't compare
  them for qa/email.

## Phase 2 — RQ1 analysis + midterm writeup (Oct 28 → Nov 8)
- [ ] Finish feature extraction across full dataset (v2; design the cleaning rules from ALL five
      models' data, raw text is kept untouched):
  - strip a leading subject line (formats seen: `**Subject: X**`, `Subject: X`,
    `**Subject:** X`), a story title, and a trailing "let me know if you'd like..." offer;
    keep them as features (`has_subject_line`, `has_title`, `has_postscript`)
  - `placeholders_per100` (`[Your Name]` etc.), markdown-table count
  - `emdash_per100` separate from `dash_per100` (humans use `--`; ignore spaced hyphens)
  - typography (curly vs straight quotes, double spaces after periods): compare AI vs AI only,
    human references can't show it. Run the classifier with and without these features
- [ ] Train logistic-regression fingerprint classifier
- [ ] Compare each model's feature distribution to the human distribution → shared "AI voice"
- [ ] Draft midterm report + slides (RQ1 is the core content; RQ2 can be "in progress")
- Extra week here vs. the original plan, from the midterm date moving — use as buffer or
  to start RQ2 setup early if ahead

## **Mon Nov 9 — Midterm report + presentation due**

## Phase 3 — RQ2 setup + early runs (Nov 10 → Nov 15)
- [ ] Pull OLMo 2 base / SFT / DPO / instruct checkpoints (1B, free-GPU budget)
- [ ] Run the same 300 prompts through all 4 stages
- [ ] Incorporate any midterm feedback into scope

## Phase 4 — RQ2 analysis (Nov 16 → Nov 22)
- [ ] Apply RQ1's feature pipeline to the OLMo stage outputs
- [ ] Identify which stage each feature first appears/sharpens at
- [ ] Cross-check against Tülu 3 post-training data for overrepresentation (sample, not
      full-corpus scan — feasibility risk flagged in the proposal)

## Thanksgiving week (Nov 23 → Nov 29) — buffer, expect reduced capacity

## Phase 5 — RQ3 interventions (Nov 30 → Dec 6)
- [ ] Prompting interventions: style instructions, human few-shot examples, verbalized sampling
- [ ] If time allows: start LoRA fine-tune of a small open model (stretch — don't let it
      block the prompting-only results)

## Phase 6 — RQ3 evaluation, consolidation + final report (Dec 7 → Dec 13)
- [ ] Self-BLEU / Distinct-n across each model's k=5 generations (mode-collapse check)
- [ ] Pairwise LLM-as-judge comparisons, both answer orders
- [ ] Small human evaluation
- [ ] Consolidate RQ1 + RQ2 + RQ3 into final report + slides
- RQ3 + final report compressed into 2 weeks (was 3) to absorb the midterm date moving a
  week later — tightest part of the whole timeline, don't let Phase 5 slip

## **Mon Dec 14 — Final report + presentation due**

## Things to state in the report (limitations / deviations)
- Models differ in tier (Claude Sonnet 5.5 and GPT-6 Sol are $2/$10 mid-tier; Gemini 3.8 Flash,
  DeepSeek Flash and Grok 4.3 are cheaper everyday models). Proposal promised "widely used
  assistants", not matched tiers.
- Copilot was replaced by DeepSeek (no standalone API; drops the product-layer-only test).
- Temperature 1.0 for all (Claude only accepts its default); Gemini 3.8 can't turn thinking off
  (thinking_level "low"), measured as reason_tok. Max tokens 4000 because tokenizers differ.
- Length differs a lot by model (full data, mean words per response, qa/email/story): Claude
  313/237/765, ChatGPT 146/52/386, DeepSeek 338/113/898, Gemini 356/155/869, Grok 142/76/291;
  human mean/median 130/100, 120/89, 410/386. Features are per 100 words, but say so, and
  re-check the key results on length-matched subsets.
- Paired email prompts are rebuilt from a human summary of the email, so models write from a
  one-line gist while the human had full context (hence the bracket placeholders).
- Human qa/email references have no line breaks or markdown (source data), so formatting
  features are story-only; qa also contains tokenizer leftovers (spaced hyphens).
- Early sanity-check findings to test properly: Claude emails end with an assistant-style offer
  59% of the time and Claude stories open with a title 99%; story openers are formulaic
  ("The first..." ChatGPT 34%, DeepSeek 21%; "The last..." Claude 19%) while Gemini/Grok vary;
  Q&A openers differ ("Imagine you..." Gemini 65%+, "Great question" DeepSeek 18% / Claude 8%);
  every model writes [placeholders] in 92-100% of emails; Gemini refused one suicide-themed story
  prompt in 4 of 5 generations. Openers are partly prompt-driven: check how many prompts
  account for each model's top openers.
