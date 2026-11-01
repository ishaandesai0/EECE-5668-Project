RQ1 feature extraction (`extract_features.py`). Reads human references from
`data/prompts/prompts.jsonl`, plus AI responses under
`data/raw_responses/<model>/<prompt_id>/gen_<k>.json`, and writes one row per text
to `results/tables/features.csv` (7,800 rows: 7,500 AI + 300 human).

Run from the repo root: `python src/features/extract_features.py`

**Before measuring**, the wrapper parts an assistant adds are cut off (raw files are
never changed), and kept as yes/no columns:
- `has_subject_line` — first line like `Subject: X`, `**Subject: X**`, `**Subject:** X`
- `has_title` — stories only: short first paragraph (≤10 words) with no closing
  punctuation (a line ending in `,` `:` `;` doesn't count — human poems, log headings)
- `has_postscript` — closing offer to the user ("let me know if you'd like...",
  "I can adjust...", "if you share..."), either the last paragraph or everything
  after a final `---` divider. Plain "let me know if" doesn't count (real emails say it)

**Row flags:** `is_refusal` (refusal-like opening, same regex as `sanity_check.py`) and
`exclude` (refusals + prompt `story-0005`). Filter on `exclude == 0` for analysis.

**Features** (counts per 100 words, so longer texts don't mechanically score higher):
- `n_words`, `n_sentences`, `sent_len_mean`, `sent_len_sd` — sentences are counted in
  ordinary prose only: bullet points, headers, tables, dividers, all-bold heading
  lines, and short lines with no closing punctuation (greetings, sign-offs,
  `[Your Name]`) are skipped
- `bullets_per100` (incl. bullets that start with bold), `headers_per100`,
  `bold_per100`, `tables` (count)
- `placeholders_per100` — `[Your Name]` etc. (not markdown links, and not bracketed Reddit
  notes/tags such as `[edit: ...]` or `[WP]`; same rule for every text)
- `emdash_per100` — `—` only; `dash_per100` — any punctuation dash: `—`, `--`
  (not a `---` divider), spaced en dash ` – `. Spaced hyphens are ignored
- `juzek_words_per100` — the 21 "focal words" of Juzek & Ward (2025, COLING), Appendix A,
  matched exactly (list in `data/wordlists/juzek_focal_words.txt`). Counts in this data are tiny, so treat it as a historical marker
- `kobak_style_per100` — Kobak et al. (2025, Science Advances) excess words labelled "style"
  (407), minus function words (authors' preposition/pronoun/particle tags + stop words) →
  386 words. List in `data/wordlists/kobak_excess_words.csv`. Tests whether AIs carry
  academic-register vocabulary into informal writing
- A data-driven word list (learned from training prompts only) is planned
- `hedges_per100` — hedge words (perhaps, might, likely, etc.)
- `lexical_diversity` — MATTR (Covington & McFall, 2010): share of different words in a
  sliding 25-word window, averaged. Blank for texts under 25 words (72 of 7,768 analysed
  texts, mostly ChatGPT/Grok emails), so every value is computed the same way
- Typography, **compare AI vs AI only** (human references can't show it):
  `curly_quote_share` (curly / all quote marks; blank if none), `double_space_per100`

**Human text is not edited beyond `build_prompts.py`:** Reddit "Edit:" notes and `[WP]`
tags are kept as part of how people write (they appear in ~9 of 300 human texts and could
be a small human-only signal for a classifier).

**Known limitations:**
- qa (HC3) and email (AESLC) human references have no line breaks or markdown (the
  source data strips paragraph structure). Formatting columns (bullets, headers,
  bold, tables) are structurally zero for human qa/email: compare them on **story** only.
- The Reinhart et al. (2025) grammatical features are **not** implemented yet (planned).
