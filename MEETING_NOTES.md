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

### Action items (Phase 0, from TIMELINE.md)
- [ ] Finalize ~300 prompts across the 3 genres
- [ ] Each teammate confirm personal API access to at least 1-2 of the 5 models
      (Claude, ChatGPT, DeepSeek, Gemini, Grok) — split coverage across the three of us
- [ ] Pull HC3 (Q&A), WritingPrompts (creative), AESLC (practical writing) subsets
- [ ] Lock fixed temperature / generation settings, write them down in `.env`/README
- [ ] Collection script skeleton in `src/collection/`
