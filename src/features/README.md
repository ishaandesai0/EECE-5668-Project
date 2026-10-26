RQ1 feature extraction (`extract_features.py`). Reads human references from
`data/prompts/prompts.jsonl`, plus any AI responses under
`data/raw_responses/<model>/<prompt_id>/gen_<k>.json`, and writes one row per text
to `results/tables/features.csv`.

Features (all count-based ones normalized per 100 words, so longer texts don't
mechanically score "more stylish"):

- `n_words`, `n_sentences`, `sent_len_mean`, `sent_len_sd`
- `bullets_per100`, `headers_per100`, `bold_per100` — markdown formatting
- `dash_per100` — em dashes / "--"
- `ai_words_per100` — starter list of LLM-overused words (delve, crucial, showcase,
  etc., per Kobak et al. 2024); refine against the literature later
- `hedges_per100` — hedge words (perhaps, might, likely, etc.)
- `lexical_diversity` — MATTR (moving-average type-token ratio, 50-word window),
  not plain TTR, so it's comparable across texts of different lengths

Also incorporates some of the grammatical/rhetorical features from Reinhart et al.
(2025) — see the script for specifics.

**Known limitation:** qa (HC3) and email (AESLC) human references have no line
breaks or markdown — the source data strips paragraph structure, it's not a pipeline
bug. This means `bullets_per100`, `headers_per100` and `bold_per100` are structurally
zero for every human qa/email row, not because humans don't format that way. Only
compare those columns on the **story** category; qa/email AI-vs-human comparisons on
them aren't meaningful.

Status: v1, works on human references now. Extend once AI responses land in
`data/raw_responses/`. The v2 plan (cleaning rules, new features) is in `TIMELINE.md`,
Phase 2.
