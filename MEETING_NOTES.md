# Meeting Notes

Running log — newest entry on top.

---

## 2026-10-14 — Proposal feedback review + Phase 0 planning

**Attendees:** Ishaan, Stephany, Shivam

### Proposal feedback (9/10) — reviewed, no resubmission needed
Scored critiques to keep in mind before the midterm report (not urgent, revisit when
writing RQ1/RQ2 methods):
- **Related Work:** gap statement overstates novelty — Sun et al. (2025) already
  classify across 5 closed assistants + 4 open families. Our RQ1 classifier mostly
  replicates/extends that; the real gap is (i) comparing LLM style to a *human*
  baseline, and (ii) tracing features through post-training *stages*, which no prior
  work does.
- **Methods (RQ2):** comparing base vs. SFT/DPO checkpoints directly may confound
  training effects with format effects (base models don't follow chat formatting).
  Possible fix: few-shot the base model so it's doing in-context completion, not
  guessing at an unfamiliar task format.
- **Methods (RQ2):** co-occurrence with training data isn't causation. Possible fix:
  a small controlled fine-tune ablation (with/without suspected data) on one or two
  features, as a proof-of-concept for the causal claim.

### Decisions made today
1. **Practical-writing human reference = AESLC** (Enron email corpus, body + subject
   line pairs — professional/workplace email). Chosen because the group wants
   practical-writing prompts to reflect real-world professional correspondence.
   `datasets.load_dataset("aeslc")`. Decided to use as-is, not write custom human
   examples — era/tone mismatch is a minor concern, what matters is genuine human
   professional writing, not exact scenario match.
2. **Classifier evaluation = GroupKFold / GroupShuffleSplit, grouped by `prompt_id`.**
   No prompt's k=5 generations may appear in both train and test — this directly
   answers the TA's question about held-out testing.
3. **Swapped Copilot → DeepSeek** as the 5th model. Reasoning:
   - GitHub Copilot has no standalone completions API (only IDE extensions, CLI, or a
     session-based SDK) — would have added real engineering friction to the uniform
     collection pipeline.
   - DeepSeek is OpenAI-compatible (`base_url="https://api.deepseek.com"`, reuse the
     `openai` client, no new SDK needed), cheap, and is a genuinely distinct model
     family (different lab, different training data/alignment approach) — arguably a
     *better* fit for the cross-family fingerprinting question than Copilot was.
   - **Trade-off to note in the midterm report:** the submitted proposal specifically
     picked Copilot to test whether "the product layer alone changes style" (since
     Copilot wraps OpenAI models). Swapping to DeepSeek drops that specific test.
     Frame this as a reasoned deviation, not a silent change, when writing up RQ1.

### Follow-up after the meeting — prompt script + remaining decisions
- Shivam's `src/prompts/build_prompts.py` covers prompt finalization + HC3/WritingPrompts
  pulls in one script (QA from HC3 reddit_eli5, story from WritingPrompts [WP] test set,
  email built from AESLC subject + annotator gist as the prompt, original email as the
  human reference — a genuinely paired comparison, not just a genre-level one).
  Reviewed, fixed two small gaps (missing deps, `.cache/` not gitignored) and randomized
  tie-breaking (which human answer / which story gets picked when there are multiple
  valid options) to remove an ordering bias. Not run yet.
- **QA domain confirmed as reddit_eli5-only** (not mixing in open_qa/wiki_csai) — decided
  not worth revisiting further.
- **Generation settings locked:**
  - Temperature = **0.7** for all models (must be >0 — at temp 0 all k=5 generations
    would be identical, breaking the RQ3 mode-collapse measurement entirely)
  - Max tokens = **1500** for every category and every model (same cap everywhere, so
    output-length limits don't become their own confound)
  - System prompt = **none** (provider default) — a custom system prompt would inject
    our own voice before measurement even starts
  - Everything else (top_p, etc.) left at provider defaults; note this in methods

### Action items (Phase 0, from TIMELINE.md)
- [x] Lock fixed temperature / generation settings — done, see above
- [ ] Ishaan: run `build_prompts.py` → produces `data/prompts/prompts.jsonl`
- [ ] Ishaan: API access (Claude, ChatGPT, DeepSeek, Gemini, Grok) — after Miami trip
- [ ] Stephany / Shivam: API access coverage for whichever of the 5 models Ishaan
      doesn't end up covering — still needs a round-robin confirm
- [ ] Collection script skeleton in `src/collection/` — not started
