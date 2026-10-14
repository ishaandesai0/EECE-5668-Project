~300 fixed prompts, split into 3 categories: qa (HC3 reddit_eli5), email (AESLC subject +
annotator gist), story (WritingPrompts [WP] test set). Built by
`src/prompts/build_prompts.py` — regenerate with:

```
python src/prompts/build_prompts.py --out data/prompts/prompts.jsonl
```

Output is `prompts.jsonl`, one JSON object per line, with fields: `prompt_id`, `category`,
`source`, `source_id`, `prompt`, `human_reference`, `human_words`. The human reference is
bundled directly with each prompt, so `data/human_refs/` is not used by this pipeline.

Same prompt set is reused across every model and every OLMo checkpoint stage — do not
add/remove prompts mid-collection, it breaks the fixed-prompt design the proposal relies
on for controlling the length/topic confound. The script is seeded (`--seed`, default 13)
for reproducible sampling — don't regenerate with a different seed once collection starts.
