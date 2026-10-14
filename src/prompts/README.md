Builds the ~300-prompt set (`data/prompts/prompts.jsonl`) that every later step reads
from: qa (HC3 reddit_eli5), email (AESLC subject line + annotator gist as the prompt,
original email as the human reference), story (WritingPrompts [WP] test set, detokenized).

Run once, before any model collection starts:
```
python src/prompts/build_prompts.py --out data/prompts/prompts.jsonl
```

Seeded (`--seed`, default 13) for reproducible sampling. Don't re-run with a different
seed after collection has started — the fixed prompt set is load-bearing for the whole
pipeline. See the script's own docstring (`--help`) for the `--practical advice` fallback
and `--aeslc-dir` option.
