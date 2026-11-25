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
- Grammatical features: see "Grammatical features (`extract_biber.py`)" below.

## Grammatical features (`extract_biber.py`)

Run once from the repo root (about 20-45 minutes on a laptop):
`python src/features/extract_biber.py` → `results/tables/biber_features.csv`

For RQ2, parse only the OLMo answers (about 1.5 hours for all three sizes):
`python src/features/extract_biber.py --olmo` → `results/tables/biber_features_olmo.csv`
The default run skips the OLMo folders, so the RQ1 file stays human + assistant texts only.
Use `python -u` in Git Bash to see progress messages as they happen.

- 66 of the 67 grammatical features of Biber (1988), as used by Reinhart et al. (2025),
  counted by pybiber on spaCy's `en_core_web_sm` (3.8.0) parse. One row per text,
  matching `features.csv` on `prompt_id`, `model` and `gen`.
- Same texts and the same framing removal as `extract_features.py` (it imports
  `load_texts` and `strip_extras`).
- Markdown symbols (headers, bullet and number markers, `>` quotes, bold) are removed
  before parsing, keeping the words; table rows are dropped (they aren't sentences).
- Rates are per **100 tokens** (pybiber counts per 1,000; divided by 10). Tokens include
  punctuation, so rates run a little lower than per-word rates.
  `f_44_mean_word_length` is in letters.
- `f_43_type_token` is dropped: pybiber falls back to plain TTR on texts under 100
  words, and `lexical_diversity` (MATTR, window 25) already covers vocabulary variety.
- A separate script because spaCy parsing is slow; `extract_features.py` stays fast.
- Needs `pybiber==0.3.1` and `polars<2` (see requirements.txt), plus
  `python -m spacy download en_core_web_sm`.

**Known limitations:** bracket placeholders (`[Your Name]`) are parsed as ordinary text;
the tagger is less accurate on loosely punctuated text (human Q&A).

## Word rankings (`rank_words.py`) — descriptive, not a feature

Run from the repo root: `python src/features/rank_words.py` (after `make_split.py`).
Writes to `results/tables/word_rankings/`:
- `word_rankings.csv` — one long table (~78,000 rows). Columns: `comparison`
  (`ai_vs_human`, or a model name = that model vs the other four), `category`, `word`, `z`
  (positive = leans toward the first group), rates per 1,000 words for each group, and the
  number of prompts the word appears in for each group
- `robustness.csv` — overlap of the top 25 words under other settings (25 matches the
  size of the word tables we report; only this check uses the cutoff — the rankings file
  keeps every word that passes the 5-prompt rule)

**Trimming.** The full rankings had ~280,000 rows, mostly one-off names, typos and
word forms seen in only a few prompts. Kept: words that appear in at least 5 prompts on
either side (a word seen in fewer can't show a general habit, and its score is
unreliable). z-scores are computed before trimming, so trimming changes no score; the
robustness check uses the untrimmed scores. `MIN_PROMPTS` in the script sets the cutoff.

**Method.** Log-odds ratio with an informative Dirichlet prior (Monroe, Colaresi & Quinn,
2008); prior strength 0.1 × total word count. Text is measured after `strip_extras`; stop
words removed (`data/wordlists/stopwords_en.txt`); excluded rows and refusals left out;
training prompts only (`data/splits/split.json`). Each prompt counts equally: a prompt's AI
counts are averaged over its answers, so a topic word repeated in all 25 AI answers to one
prompt doesn't look like an AI habit. Antislop (Paech et al., ICLR 2026) uses a similar
frequency comparison against a human baseline.

**Result: few individually significant AI words.** Words with z > 3: Q&A 3, email 14,
story 7. The top-word rankings are stable (top-25 overlap 20–25 of 25 across prior
strengths 1 and 0.01 and minimum-spread rules of 5–20% of prompts), so they are reported
as descriptive findings:
- Q&A: like, imagine, big, super, tiny, kids — child-directed wording; the AIs take
  "explain like I'm five" literally, which the Reddit answers didn't (task difference)
- Email: hi, best, regards, title, team, date — greetings, sign-offs and placeholders
  (task difference: the AIs had only a subject line and a one-line summary)
- Story: recurring character names (Mara, Arthur, Leo, Julian, Marcus) and atmospheric
  words (quiet, silence, air, light). Per model, the names differ (e.g. DeepSeek: Elara,
  Elias; Gemini: Arthur, Julian, Vance; Grok: Lena, Mira) — a candidate fingerprint

**Why we found few AI words, and what to do after the midterm.** This is mainly a limit
of the source design, not evidence that AI vocabulary tells don't exist:
1. Too little human text: 80 paired human references per category (~4.7k–14.5k words
   after stop-word removal). Excess-vocabulary studies use far more (Kobak et al. used
   millions of abstracts).
2. Task differences: the ELI5 instruction and the minimal email prompts push the AIs
   toward vocabulary the humans had no reason to use.
3. Possibly real change: the 2023-era tells (e.g. "delve") have largely faded in these
   2026 models (see `juzek_words_per100`).

Planned extension: compare against a much larger, unpaired human baseline from the same
three sources (more ELI5 answers, WritingPrompts stories, Enron emails). Word comparisons
don't need pairing, and the build script has already downloaded these datasets
(`.cache/`). The 80/20 split would still apply to the AI side if the lists ever become
features.