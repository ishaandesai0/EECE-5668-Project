Collects AI responses for every prompt in `data/prompts/prompts.jsonl` (RQ1 data).
One script: `collect.py`. Output: `data/raw_responses/<model>/<prompt_id>/gen_<k>.json`
(the layout `src/features/extract_features.py` reads). Each file logs the text plus model_id,
the model version the API reports, finish_reason, a `truncated` flag, input/output tokens,
`reasoning_tokens` (hidden thinking, when the API reports it), the temperature actually used,
and a `notes` field for any provider-specific setting.

## Locked settings (same for every model)
Temperature 1.0, max 4000 output tokens, no system prompt, k = 5 generations per prompt.
- Temperature is 1.0 because Claude's current models only accept their default (the script
  doesn't send it for Claude and logs 1.0). 1.0 for everyone keeps sampling identical.
- 4000 is a safety stop, not a target; you pay only for tokens generated. It is high because
  tokenizers differ (Claude ~2 tokens/word, others ~1.3-1.5), so a tight cap would give each
  model a different word budget.

## Models (Oct 2026; edit the MODELS block in collect.py if one is retired)
| label    | model_id           | notes |
|----------|--------------------|-------|
| claude   | claude-sonnet-5-5  | no temperature sent; thinking={"type":"between_tools"} (API's way to turn thinking off) |
| chatgpt  | gpt-6-sol          | reasoning_effort "none" |
| gemini   | gemini-3.8-flash   | thinking_level "low" (lowest allowed; thinking can't be off, it is measured as reason_tok) |
| deepseek | deepseek-flash     | thinking disabled via extra_body |
| grok     | grok-4.3           | reasoning_effort "none" |
Keys go in `.env` (see `.env.example`); models without a key are skipped.

## Commands (run from the repo root)
```
python src/collection/collect.py --list-models                    # real model IDs per provider
python src/collection/collect.py --dry-run                        # what would run, no API calls
python src/collection/collect.py --models claude --limit 2 --k 1  # smoke test: 6 calls
python src/collection/collect.py --audit --limit 2 --k 1          # check before a full run
python src/collection/collect.py --models claude                  # full run (1,500 calls)
python src/collection/collect.py --audit                          # coverage / truncation / tokens
python src/collection/collect.py --check-tokens --limit 2         # (claude) hidden-token check, free
```
Audit pass criteria: truncated 0, temp=null 0 (or an understood fallback), reason_tok 0 or small
and understood, sensible model version. Use `--workers N` (default 4); lower it on 429s.

## Behavior
- Safe to Ctrl+C and rerun: finished files are skipped, writes are atomic, and generation 0 is
  finished for ALL prompts before generation 1 starts.
- Transient errors (429 rate limit, 5xx, timeouts, 503 "high demand") are retried up to 8 times
  with waits of 2,4,8,16,32,60,60 s, and each retry is printed. A daily-quota 429, a bad key or a
  bad model ID fails immediately. Five failures in a row stops that model.
- Failures go to `data/raw_responses/_failures.jsonl` (cumulative; delete it after fixing a
  problem). Rerunning retries them. Safety-blocked responses keep failing and are gaps.
- Some models reject temperature or the token-limit argument name; the script retries once
  without temperature (logged as null) or with the other argument name.

## Gotchas
- Don't infer hidden thinking from tokens/word (tokenizers differ): use reason_tok / --check-tokens.
- Read saved files with `Get-Content -Encoding UTF8` in PowerShell, or curly quotes look garbled.
- `data/raw_responses/` is gitignored. Share per-model folders by zip/drive.
- Prepaid API credits are non-refundable and expire in a year; running out just pauses a run.
