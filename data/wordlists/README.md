Word lists used by `src/features/extract_features.py`. Kept as files (not typed into the
script) so every external list is in one place, with its source, and can be checked or
updated without touching the code.

- `juzek_focal_words.txt` — the 21 "focal words", one per line, copied exactly from
  Appendix A (Table 2) of Juzek & Ward (2025), "Why Does ChatGPT 'Delve' So Much? Exploring
  the Sources of Lexical Overrepresentation in Large Language Models", *Proceedings of
  COLING 2025*, pp. 6397–6411. arXiv:2412.11385. Inflected forms, as in the paper.
- `kobak_excess_words.csv` — all 900 excess words (2013–2024) with the authors' labels, from
  Kobak, González-Márquez, Horvát & Lause (2025), "Delving into LLM-assisted writing in
  biomedical publications through excess vocabulary", *Science Advances* 11(27), eadt3813.
  Downloaded from github.com/berenslab/llm-excess-vocab (`results/excess_words.csv`),
  MIT license. Unmodified.
- `stopwords_en.txt` — scikit-learn's English stop-word list (318 words, scikit-learn
  1.8.0, `sklearn.feature_extraction.text.ENGLISH_STOP_WORDS`), one per line. BSD-3-Clause
  license. Used by `src/features/rank_words.py`.
