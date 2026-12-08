# Project Timeline

**Status: complete (December 2026).** Final presentation given Mon Dec 7; the final report (8 pages, NeurIPS
template) and slides are in `reports/final_report/`. This file is the project log: plans, decisions and every result
with its numbers.

Course meets Mondays. Key fixed dates: **midterm report + presentation — Mon Nov 9**
(moved from Nov 2 — confirmed via TA, as of 10/20), **final presentation — Mon Dec 7** (moved from Dec 14; partial results OK), **final report — Mon Dec 14**. Proposal (submitted 10/5) scoped RQ1 as the guaranteed midterm milestone,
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

- [x] Feature extraction v2 (Nov 1): subject lines, titles and closing offers stripped and
      kept as flags; placeholders, em-dash vs any-dash, markdown, Juzek/Kobak word rates, MATTR
      (window 25), typography; `exclude` flag (story-0005 + 8 refusals = 32 rows); 7,800 rows. Also
      `make_split.py` (80/20 prompt split, seed 5668), `rank_words.py` (log-odds word rankings) and
      `data/wordlists/`. Zero-words guard added in `per_100` (texts empty after stripping)
- [x] RQ1 classifier (`src/classifier/classify.py`, Nov 1): see "RQ1 results" below
- [x] Shared "AI voice" vs human: shorter, more uniform sentences, more em dashes (not Claude),
      fewer hedges in email (human-vs-AI AUC, effect sizes, length-matched check all done)
- [x] Commit `src/classifier/classify.py`
- [x] Grammatical features (`extract_biber.py`, `classify_grammar.py`); human-vs-AI uses the
      all-dashes column, not the true em dash (Nov 3)
- [x] Midterm report (4 pages, NeurIPS template; submitted)
- [x] Midterm presentation (presented)
- [x] Team meeting (Nov 6): owners set; RQ2 base format = plain `Request:` / `Response:` frame
      (chat template for the tuned stages)
- RQ2: Explorer GPU environment works (V100s need the `cu126` PyTorch build). Done: gen 0, k=5 (five
  answers per prompt per stage) and the one-frame control (`--scaffold-all`). Preference-data check done (see below). 7B and 13B size checks done (see below). Grammar features on the OLMo
  answers done (see "RQ2 grammar trace"). Top-p sensitivity run moved to future work
- Optional RQ1 extras if time (opener classifier now in Phase 5): opener features (strongest fingerprints seen: "The first" /
  "The last", "Imagine you"), a larger unpaired human baseline for the word rankings

## **Mon Nov 9 — Midterm report + presentation due**

## Phase 3 — RQ2 setup + early runs (Nov 10 → Nov 15)

- [x] Pull OLMo 2 base / SFT / DPO / instruct checkpoints (1B; cached on Explorer)
- [x] Run the 300 prompts through all 4 stages: gen 0, k=5, and the one-frame control (30 prompts per category)
- [x] Incorporate midterm feedback into scope: stage-by-stage charts for each habit (Figures 1 and 3), 7B and 13B
      size checks; the TA's shared-opening question is partly answered with the opener classifier (Phase 5),
      with the full shared-opening run as future work

## Phase 4 — RQ2 analysis (Nov 16 → Nov 22)

- [x] Apply RQ1's feature pipeline to the OLMo stage outputs (`stage_trace.py`)
- [x] Identify which stage each feature first appears/sharpens at (k=5 trace, control and intervals; see below)
- [x] Cross-check against the OLMo 2 1B preference data (36K-pair sample, not the full corpus; see below)

## Thanksgiving week (Nov 23 → Nov 29) — reduced capacity; RQ3 setup (prompts, metric code)

- [x] RQ3 scripts: `src/interventions/verbalized_sampling.py` and `diversity.py`

## Phase 5 — RQ3 interventions (Nov 30 → Dec 6)

- [x] Verbalized Sampling on DeepSeek Flash and Gemini 3.8 Flash, 59 held-out test prompts (Nov 30; see
      "RQ3 results")
- [x] RQ3 on-task audit (`audit_vs.py`; labels in `reports/tables/rq3_audit/`): 60 blind answers (DeepSeek and Gemini, 5
      held-out test prompts per category, one baseline and one VS answer each), three LLM labelers (Claude Opus 5.5 at max and
      medium effort, ChatGPT gpt-6), RQ2 rubric. On-task out of 30 (VS / baseline): claude1 30 / 30, claude2 30 / 29, gpt-6
      27 / 26; majority 30 / 29; none off-task, and the "partly" calls fall in both conditions. 53 of 60 unanimous, pairwise
      agreement 88-98%; kappa is uninformative (0.00-0.23) because claude1 marked all 60 on-task. Near ceiling: it rules out a
      big drop in task-following, nothing finer
- [x] RQ3 human-likeness (`src/interventions/ai_likeness_vs.py`): Verbalized Sampling answers scored with the RQ1
      human-vs-AI classifier (style features only, trained on the train-split prompts, applied to the test prompts). Paired
      change in P(AI), VS minus baseline [95% CI]: Q&A DeepSeek -0.06 [-0.11, -0.02], Gemini -0.08 [-0.17, -0.00] (VS 0.90
      and 0.55 vs baselines 0.97 and 0.63; humans 0.28); email DeepSeek +0.03 [-0.05, 0.10], Gemini +0.11 [0.03, 0.18];
      stories DeepSeek +0.14 [0.08, 0.21], Gemini -0.05 [-0.10, -0.00]. More varied but not clearly more human-like
- [x] Opener classifier (`src/classifier/classify_openers.py`; answers part of the TA's midterm question): names the
      model from the first 3 / 5 / 10 words of each answer (titles, subject lines and closing offers stripped; bag of words
      and word pairs; held-out split and 5-fold prompt-grouped CV). Stories: 48 / 53 / 58% held out (CV 49 / 52 / 56%)
      against 92% for the full features (chance 20%); Q&A and email 48-61%. Openers are a fingerprint, but most of it
      is in the rest of the text. Top openers: ChatGPT "The first" in 34% of its stories, across 62 of 99 prompts;
      DeepSeek 20%; Claude's "The last" (19% with titles) was its titles, and without them its top opener is "the first"
      at 3%; "Imagine..." opens 78% of Gemini's Q&A answers (the midterm's ~65% was a narrower count). Dropping the first sentence and rerunning the RQ1 classifier
      was skipped: the features are whole-text rates that ignore the opening words, so it could not change much
- Dropped for time: style instructions, human few-shot examples, LoRA fine-tune (future work)

- Presentation moved up a week: present RQ1 + RQ2 in full and RQ3 as partial results, full RQ3 in the report
- [x] Final presentation slides; presented Mon Dec 7

## **Mon Dec 7 — Final presentation**

## Phase 6 — RQ3 evaluation, consolidation + final report (Dec 7 → Dec 13)

- [x] Self-BLEU / Distinct-n across each model's five answers per prompt, also on the first 50 words (`diversity.py`)
- Pairwise LLM-as-judge comparisons moved to future work: LLM judges favor longer answers, and Verbalized
  Sampling answers are much shorter, so the comparison would be biased against it
- Small human evaluation dropped for time (future work)
- [x] Consolidate RQ1 + RQ2 + RQ3 into the final report (8 pages, NeurIPS template) and slides
- RQ3 + final report compressed into 2 weeks (was 3) to absorb the midterm date moving a
  week later — tightest part of the whole timeline, don't let Phase 5 slip

## **Mon Dec 14 — Final report due**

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
  prompt in 4 of 5 generations. Openers are partly prompt-driven: check how many prompts account for each model's top openers (done: final
  counts under the Phase 5 opener classifier).
- OLMo base answers never do the task and SFT answers often don't (on-task audit, see "RQ2 grammar trace"), so
  base is treated as a pretraining reference and style claims are for SFT -> DPO -> Instruct; the RQ2 trace is
  descriptive (checkpoints show when, not why)

## RQ1 results (cleaned v2 features, Nov 1; numbers for the report)

- Which model wrote it (AI texts only, held-out prompts, chance .20), Q&A / email / story / pooled:
  all features .86/.69/.92/.74; without typography .82/.63/.91/.70; rhythm + dashes + vocabulary
  only .61/.43/.76/.47; typography only .52/.33/.58/.45. 5-fold prompt-grouped CV agrees within 4
  points. Errors follow length (Claude-Gemini in Q&A, ChatGPT-Grok in Q&A/email, DeepSeek-Gemini in
  stories); emails are hardest
- Human vs AI (CV AUC, features a human reference can show): .90/.89/.73 (.91/.89/.85 with the
  true em dash); with length .96/.96/.85; length-matched .90/.89/.73. Closest to human: Claude
  (.78-.86). Easiest to spot: DeepSeek in Q&A (.995), ChatGPT in email (.95), Grok in stories (.94)
- With grammar: which model .73/.56/.95 (vs .61/.43/.76); human vs AI .95/.98/.94 (vs .90/.89/.73)
- Em dashes per 100 words (Q&A/email/story): human .00/.00/.01; Claude .00/.01/.03; ChatGPT
  .71/.07/.10; DeepSeek 1.67/.41/.15; Gemini .23/.07/.38; Grok .82/.22/1.11
- Sentence-length SD in email: human 8.6 vs AI 3.1-6.7; sentence length in Q&A: human 21.2 vs
  AI 13.7-18.8. Hedges in email: human .13 vs AI .01-.05. Kobak style words: AI emails use more
  (.96-1.45 vs .70), AI Q&A uses fewer (.33-.46 vs .71). Juzek focal words: at most .03 for every
  writer (the 2023-era tells have faded)
- Typography depends on category within a model (Gemini curly-quote share .10 in Q&A vs .62 in
  email); ChatGPT is ~1.0 curly everywhere, Claude 0; double spaces only from Grok
- Word rankings: few significant AI words (z>3: 3 Q&A, 14 email, 7 story), mostly task
  words and recurring character names that differ by model
- Caveats: AIs and humans got different instructions (part of the "shared voice" is task); the
  human test split is small (~20 per category), so quote the CV AUC; dash features are collinear

## RQ2 results (k=5: ~500 answers per category and stage, `stage_trace.py`; charts in `reports/figures/`)

- Email format. Subject lines .00 -> .28 -> .68 -> .67 (base -> SFT -> DPO -> Instruct; the 5 assistants average
  .98): d +0.86 [0.74, 0.97] at SFT and +0.87 [0.70, 1.06] at DPO, so they build at both steps. Placeholders per
  100 words .19 -> 1.37 -> 1.44 -> 1.51 (assistants 3.89) arrive at SFT (+0.60 [0.49, 0.72]) and are flat after
- The big step is DPO (SFT -> DPO; d [95% CI over prompts]). Dashes per 100 words in stories .20 -> 1.03, d +1.71
  [1.29, 2.17] (human .12, assistants .36), in Q&A .10 -> .33, d +0.65; bold in email .02 -> 1.29, d +1.36
  [1.14, 1.61], in Q&A .01 -> .54, d +0.85; story titles .03 -> .36, d +0.90 [0.76, 1.03]; length d +1.2 to +1.6
  (Q&A 202 -> 343 words, email 126 -> 306, stories 399 -> 622); Kobak style words in email 1.27 -> 2.74, d +0.98
  [0.81, 1.15], in stories .55 -> .94, d +0.66
- DPO -> Instruct (RLVR) adds no markers and slightly trims a few (Q&A length -0.45, story dashes -0.28, story
  titles -0.22, Q&A bold -0.29; all intervals exclude 0). Closing offers appear at no stage
- Token cap: base hit it in 20% of answers (Q&A 30%, email 17%, stories 14%), SFT 1.6%, DPO and Instruct 0. SFT
  refuses about 1% of prompts ("I'm sorry, but I can't...")
- Not reproduced: the assistants' uniform sentences and low hedging. OLMo's sentence-length spread stays above
  human (1B text, weak punctuation), so no sentence-level claims
- One-frame control (`--scaffold-all`: tuned stages on the base model's plain frame, same 30 prompts per category):
  dashes, length, style words and subject lines survive (training effects); bold and story titles mostly need the
  chat template (email bold d +1.44 [1.17, 1.82] on chat vs +0.47 [0.28, 0.72] plain; titles +1.04 vs -0.26).
  Tuned stages on the plain frame never hit the token cap, so base's rambling is a base-model trait, not a frame effect
- Caveats: one small model family, so descriptive (intervals are over prompts, not models or training runs);
  base -> SFT outside the control still mixes stage and frame; control intervals are wide and unreliable on
  sparse features (30 prompts per category)

## RQ2 preference-data check (`preference_check.py`; 36,215 pairs from allenai/olmo-2-0425-1b-preference-mix)

- Question: does the DPO preference data reward the habits that jump at DPO? Chosen and rejected answers come from
  22 different generator models (Qwen2.5, gemma-2, gpt-4, falcon, mpt, ...) and only ~0.01% of pairs share a model,
  so "chosen" is confounded with "written by a stronger model". Controls: within-generator fixed effects (21 of 22
  generators appear in both roles, 94% of answers), length-matched pairs, on-policy pairs (rejected = the SFT model's
  own answer, n=1,867), and a keyword guess at prompt type (prompts are mostly general chat: 32,727 other, 2,067
  explain, 1,050 story, 371 email)
- Length: chosen is longer in 55% of pairs, and on-policy chosen averages 279 words vs the SFT model's own 223
  (longer in 65% of pairs, d_z +0.18). Within a generator the shorter answer is slightly preferred (d_fe -0.05), so
  the push looks like "write like the chosen models", not "longer is better"
- Formatting: chosen has more bold (3.58 vs 2.31 per 100 words; more in 62% of differing pairs) and headers, but
  within a generator the effect is ~0 (bold +0.00 [-0.01, +0.02]). Only email prompts show a small within-generator
  bold preference (+0.11 [+0.04, +0.22], n=371)
- Style words: small push, within generator +0.03 [+0.02, +0.04], on-policy +0.12 [+0.07, +0.17]
- Dashes: not favored (chosen .38 vs rejected .89 per 100 words; within generator -0.02; story prompts -0.04
  [-0.09, +0.06], ns). Chosen answers on story prompts average .17 dashes per 100 words, while the DPO model writes
  ~1.0 in our stories, so the dash jump at DPO is not explained by this data. Hypothesis (untested): DPO amplifies
  a habit beyond what the data shows. Closing offers are not favored either (within generator -0.03)
- Em dashes only (`emdash_per100`, excludes "--" from code): same picture. Chosen .25 vs rejected .48 per 100
  words; within generator -0.02 [-0.03, -0.01]; story prompts -0.05 [-0.09, +0.03], ns; on-policy ns. The chosen
  answer has more in 56% of differing pairs, so the mean and the win share disagree (heavy tail in rejected)
- Caveats: 36K of 378K pairs; preference labels come from an LLM judge (Tülu 3 pipeline, Lambert et al. 2024);
  the prompts are general chat, not our stories/emails; the prompt-type guess is crude; correlational, and effects
  are small (quote effect sizes, not p-values)

## RQ2 size check: OLMo 2 7B (one pass, `generate.py --size 7b`, bfloat16; ~100 answers per category and stage)

- Run on an H200 in 26 minutes (all four stages, 300 prompts); `stage_trace.py --size 7b` analyses it. Chart: 1B vs 7B
  in `reports/figures/`
- The 1B pattern replicates at 7B (SFT -> DPO, d [95% CI]): length in Q&A +1.49 [1.16, 1.90], email +1.50 [1.26, 1.80],
  stories +2.11 [1.81, 2.49]; dashes in stories +1.86 [1.48, 2.34] (.14 -> .87 per 100 words) and Q&A +0.90 [0.65, 1.17],
  none in email; bold in email +1.12 [0.72, 1.56] and Q&A +0.83 [0.61, 1.10]; Kobak words in email +0.70 [0.49, 0.96]
  and stories +0.49 [0.21, 0.84]
- Email scaffolding is cleaner at 7B: subject lines .00 -> .61 -> 1.00 -> 1.00 (1B: .00 -> .28 -> .68 -> .67), arriving
  at SFT (+1.75 [1.45, 2.14]) and again at DPO (+1.13 [0.92, 1.35]); placeholders arrive at SFT (+0.72 [0.54, 1.17])
- Smaller at 7B: story titles (DPO .13 vs .36 at 1B; d +0.28 [0.07, 0.50])
- DPO -> Instruct again adds no markers and trims length (Q&A -0.22, email -0.38, stories -0.32); closing offers
  appear at no stage
- Less off-task: base hit the token cap in 13% of answers (1B: 20%; Q&A 23%, email 9%, stories 7%), while SFT, DPO and
  Instruct never did (SFT at 1B: 1.6%); one answer flagged as a refusal, a false positive
- Caveats: one answer per prompt (wider intervals than the 1B k=5 results), no control run at 7B, bfloat16 vs float16
  at 1B; the comparison is a robustness check within one model family

## RQ2 size check: OLMo 2 13B (one pass like 7B, `generate.py --size 13b`, bfloat16, H200; ~100 answers per category and stage)

- Four one-stage jobs on gpu-short, about 30 minutes of wall time. The three sizes are compared in the chart
  `reports/figures/rq2_by_size.png`
- The pattern holds at 13B (SFT -> DPO, d [95% CI]): length in Q&A +1.36 [1.08, 1.71], email +1.68 [1.39, 2.05],
  stories +1.27 [1.02, 1.57]; bold in email +1.24 [0.99, 1.54] and Q&A +0.84 [0.65, 1.04]; Kobak words in email
  +0.85 [0.62, 1.10] and stories +0.90 [0.67, 1.17]; subject lines .02 -> .58 -> 1.00 -> 1.00 (+1.54 at SFT, +1.20 at
  DPO); placeholders at SFT (+1.00) and again at DPO (+0.73)
- Weaker at larger sizes: the dash jump in stories (.17 -> .64 per 100 words, d +1.26 [0.87, 1.73]; 7B +1.86
  [1.48, 2.34]; 1B +1.71 [1.29, 2.17]) and in Q&A (+0.35 [0.07, 0.66]), and story titles are rarer (.14 at DPO vs .36
  at 1B). Cleaner at 7B and 13B: email subject lines reach 100% at DPO (1B: 68%)
- DPO -> Instruct: no large changes (all |d| <= 0.35); trims length by about 0.2 SD, with small rises in email style
  words (+0.29) and Q&A bold (+0.22). Closing offers appear at no stage
- Base still rambles: it hit the token cap in 13% of answers (Q&A 31%, email 3%, stories 6%), the same as 7B (13%) and
  below 1B (20%), so size does not remove it; SFT, DPO and Instruct almost never did (1 of 896)
- Caveats: as for 7B (one answer per prompt, no control, bfloat16 vs float16 at 1B); the sizes also differ in release
  and post-training recipe (1B: OLMo-2-0425, 7B/13B: OLMo-2-1124), so differences between sizes are not purely size
  effects

## RQ2 AI-likeness by stage (`ai_likeness.py`; the RQ1 human-vs-AI classifier applied to the OLMo answers)

- Same features and pipeline as RQ1, trained on the humans and the five assistants; it reproduces the held-out AUC
  (Q&A .90, email .89, stories .73). Each OLMo answer gets P(AI); humans score .26 / .27 / .44 and the assistants
  .75 / .76 / .59 (Q&A / email / stories, held out)
- Email rises step by step: 1B base .33, SFT .45, DPO .64, RLVR .65; 7B .41 -> .71; 13B .31 -> .77 (share classified AI
  87% vs 82% for the assistants)
- Q&A and stories do not rise: every stage and size scores .27-.43, below the assistants and closer to humans. The
  stage changes add up to an assistant-like profile only for email; this fits OLMo keeping long sentences and
  gaining hedges, which the assistants do not
- Caveats: the classifier learned the five assistants, so the score is relative (stage against stage); story
  separation is weak (AUC .73); we did not check which features drive the scores

## RQ2 grammar trace (`stage_grammar.py`, `plot_grammar.py`; 66 Biber features; 1B k=5, 7B and 13B one pass)

- DPO is where grammar shifts, at all three sizes. Stories, features significant after Benjamini-Hochberg (of 66) at
  base -> SFT / SFT -> DPO / DPO -> Instruct: 1B 29 / 51 / 6, 7B 6 / 31 / 2, 13B 10 / 32 / 6. Email splits between SFT
  and DPO (7B 12 / 15 / 1); Q&A changes mostly at SFT (7B 25 / 7 / 1). 1B detects more because it has 5x the answers
- Consistent story shifts at SFT -> DPO (d, 1B / 7B / 13B, all significant): word length +0.77 / +1.32 / +1.29,
  nominalizations +0.85 / +0.90 / +1.01, attributive adjectives +0.80 / +1.12 / +0.93, present tense -0.41 / -0.60 /
  -0.45, demonstrative pronouns -0.42 / -0.64 / -0.49. Email: word length +1.32 / +1.18 / +1.35, nominalizations
  +0.96 / +0.61 / +1.02, attributive adjectives +1.14 / +0.61 / +1.06, past tense -0.42 / -0.58 / -0.51
- Same direction as RQ1's AI-vs-human differences, except past tense; matches Reinhart et al.'s description of
  instruction-tuned models as "noun-heavy, informationally dense"
- After SFT, OLMo's story values sit mostly inside the five assistants' range; DPO pushes them past it (nominalizations
  about 2.1-2.4 per 100 tokens vs 0.49 (ChatGPT) to 1.04 (DeepSeek) for the assistants and 0.69 for humans)
- Robustness: story shifts hold when SFT and DPO answers are length-matched (7B: word length +1.35, attributive
  adjectives +1.33); email shrinks by about half (only word length holds); length-matched sets are small (5-38 prompts),
  so this is supporting evidence. The natural-ending check changes nothing at SFT -> DPO (tuned stages rarely hit the cap)
- Base -> SFT: "you" in email rises at all sizes (+0.49 / +0.89 / +0.61); Q&A word length and nominalizations drop at
  all sizes; story changes disagree across sizes (large at 1B only)
- Reading (7B, five story prompts): DPO prose is more ornate and description-heavy than SFT's (panoramic openings,
  stacked adjectives, abstract nouns); SFT is plainer and sometimes off-track
- On-task audit (120 blind answers, 1B and 7B, all four stages; three LLM labelers from two model families, majority
  vote, 92/120 unanimous, no three-way splits; an author reviewed 60 and agreed): on-task base 0/15 and 0/15, SFT 6/15
  and 11/15, DPO 12/15 and 15/15, Instruct 12/15 and 15/15 (1B and 7B). SFT stories are weakest (0/5 and 2/5). Base
  never does the task, so base -> SFT reflects the shift into task-following, not style; style claims are for SFT ->
  DPO -> Instruct. Part of the story SFT -> DPO shift may reflect task completion, but similar shifts appear in 7B Q&A
  and email, where SFT is already on-task. 13B not audited (same truncation rates as 7B)
- Caveats: base -> SFT mixes stage and prompt frame (control at 1B only); 1B k=5 vs 7B/13B one answer per prompt and a
  different release; the four trajectory-chart features were chosen after results (all 11 focus features are in the
  heatmap)

## RQ3 results (Verbalized Sampling; `verbalized_sampling.py`, `diversity.py`; tables in `reports/tables/rq3_diversity/`)

- Setup: one call asks for five responses with stated probabilities, using the authors' "tails" prompt (each probability
  below 0.10); DeepSeek Flash and Gemini 3.8 Flash, 59 held-out test prompts; output cap 12,000 tokens. Baseline: the five
  separate RQ1 samples on the same prompts
- Diversity (first 50 words, baseline -> VS). Self-BLEU: DeepSeek Q&A 37.7 -> 8.7, Gemini Q&A 36.6 -> 7.0, DeepSeek email
  65.4 -> 10.4, Gemini email 62.7 -> 7.3, DeepSeek story 28.1 -> 4.7, Gemini story 14.3 -> 2.5 (4-9x less repetitive).
  Distinct-2 rises in every cell (e.g. Gemini email .53 -> .93)
- Length (mean words, baseline -> VS; human): Q&A 308 -> 91 and 338 -> 131 (human 127); email 96 -> 57 and 140 -> 92
  (human 118); story 933 -> 161 and 900 -> 291 (human 404). 34-83% shorter; near human length for Q&A, below it for
  email and well below it for stories
- Caveats: the five VS answers come from one reply in which the model is told to vary them, the baseline from five
  separate calls; few VS emails reach 50 words (9 and 14 of 20 prompts), so the email rows cover different prompts;
  Gemini used ~350 hidden reasoning tokens per VS call vs at most 2 in the baseline; the measures count shared wording,
  not shared plots. Human-likeness and the on-task audit: see Phase 5.
- Overall: more varied and still on task, but much shorter and not clearly more human-like
