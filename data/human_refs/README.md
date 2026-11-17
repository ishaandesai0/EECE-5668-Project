# data/human_refs/ (not used by the pipeline)

Human references no longer live in this folder. Each of the 300 prompts in `data/prompts/prompts.jsonl`
carries its own `human_reference`, built by `src/prompts/build_prompts.py`:

| Category | Prompts | Human reference |
|---|---|---|
| Q&A | 100 | an answer to an ELI5 question, from the `reddit_eli5` portion of HC3 (Guo et al., 2023) |
| Email | 100 | the original work email from a "sent" folder, from the AESLC Enron corpus (Zhang & Tetreault, 2019) |
| Story | 100 | a story for a `[WP]` prompt, from the WritingPrompts test set (Fan et al., 2018) |

The source data is downloaded into `.cache/` (ignored) when the prompt set is built.

Caveats for anyone using the references:
- Q&A and email references have no line breaks or markdown in the source data, so formatting features are
  compared on stories only.
- The sample is small and period-specific (about 100 texts per category: 2010s Reddit, 2001 Enron email).
- The email prompt is rebuilt from a human summary of the email, so models write from a one-line gist while the
  human author had the full context.

This folder is kept so the layout matches the original plan. Git ignores anything here except this README and
`.gitkeep`.
