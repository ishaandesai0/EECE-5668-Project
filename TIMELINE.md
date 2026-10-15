# Project Timeline

Course meets Mondays. Key fixed dates: **midterm report + presentation — Mon Nov 2
(Week 9)**, **final report + presentation — Mon Dec 14 (Week 15)**.
Proposal (submitted 10/5) scoped RQ1 as the guaranteed midterm milestone,
RQ2 as the core contribution, and RQ3's LoRA fine-tune as a stretch goal.

Dates below are working targets, not hard deadlines except the two in bold.

## Phase 0 — Setup (now → Sun Oct 18)
- [x] Repo skeleton
- [x] Generation settings locked: temperature 0.7 (must be >0 or k=5 generations would be
      identical, breaking RQ3's diversity measurement), max tokens 1500 (same cap across
      every category/model), no custom system prompt — provider defaults otherwise
- [x] Finalize ~300 prompts + pull HC3/WritingPrompts/AESLC — `data/prompts/prompts.jsonl`
      generated via `src/prompts/build_prompts.py` (100 qa / 100 email / 100 story, each
      paired with a human reference). Caught and fixed a real bug along the way: HC3's
      reddit_eli5 answers were pre-tokenized the same way WritingPrompts is ("word ." /
      "do n't"), which would've handed the classifier a free, fake "human" signal
      (spacing artifacts) instead of genuine style — fixed by extending the existing
      WritingPrompts detokenizer to HC3 text too. Verified 0/100 qa and story rows show
      artifacts post-fix; 300 unique prompt_ids, no duplicates.
- [ ] Confirm API/account access for all 5 models (Claude, ChatGPT, DeepSeek, Gemini, Grok) —
      flag now if anyone's missing access to one, cheaper to fix early
- [ ] Skeleton collection script in `src/collection/` — not started (next real blocker:
      reads `data/prompts/prompts.jsonl`, needs API keys above to actually run)

## Phase 1 — Data collection (Oct 19 → Oct 25)
- [ ] Run all 300 prompts × 5 models × k=5 generations, log version/date per response
- [ ] Sanity-check a sample by hand (no refusals/garbage dominating any one model's set)
- [ ] Start RQ1 feature extraction pipeline (overused words, markdown, sentence-length
      variance, lexical diversity, hedging, Reinhart et al. grammatical features)

## Phase 2 — RQ1 analysis + midterm writeup (Oct 26 → Nov 1)
- [ ] Finish feature extraction across full dataset
- [ ] Train logistic-regression fingerprint classifier
- [ ] Compare each model's feature distribution to the human distribution → shared "AI voice"
- [ ] Draft midterm report + slides (RQ1 results are the core content; RQ2 can be
      "in progress, here's the setup" at this stage per the proposal's own milestone framing)

## **Mon Nov 2 — Midterm report + presentation due (Week 9)**

## Phase 3 — RQ2 setup / early runs (Nov 2 → Nov 8)
- [ ] Pull OLMo 2 base / SFT / DPO / instruct checkpoints (1B, free-GPU budget)
- [ ] Run the same 300 prompts through all 4 stages
- [ ] Incorporate any midterm feedback into scope before going further

## Phase 4 — RQ2 analysis (Nov 9 → Nov 15)
- [ ] Apply RQ1's feature pipeline to the OLMo stage outputs
- [ ] Identify which stage each feature first appears/sharpens at
- [ ] Cross-check against Tülu 3 post-training data for overrepresentation (scope this to a
      sample, not a full-corpus scan — flagged as a feasibility risk in the proposal)

## Phase 5 — RQ3 interventions (Nov 16 → Nov 22)
- [ ] Prompting interventions: style instructions, human few-shot examples, verbalized sampling
- [ ] If time allows: start LoRA fine-tune of a small open model on human-written responses
      (stretch goal — do not let this block RQ3's prompting-only results)

## Thanksgiving week (Nov 23 → Nov 29) — buffer, expect reduced capacity

## Phase 6 — RQ3 evaluation + consolidation (Nov 30 → Dec 6)
- [ ] Self-BLEU / Distinct-n across each model's k=5 generations (mode-collapse check)
- [ ] Pairwise LLM-as-judge comparisons, both answer orders
- [ ] Small human evaluation (team + maybe a few outside readers)
- [ ] Consolidate RQ1 + RQ2 + RQ3 results into one narrative

## Phase 7 — Final report + presentation (Dec 7 → Dec 13)
- [ ] Write final report
- [ ] Build final slides
- [ ] Rehearse presentation, assign speaking parts

## **Mon Dec 14 — Final report + presentation due (Week 15)**
