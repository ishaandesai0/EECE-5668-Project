"""Collect AI responses for every prompt in data/prompts/prompts.jsonl (RQ1 data).

For each model, each prompt gets k generations, saved as
  data/raw_responses/<model>/<prompt_id>/gen_<k>.json
which is exactly what src/features/extract_features.py reads.

Locked settings (same for every model): temperature 1.0, max 4000 output tokens,
no system prompt. The prompt text is sent exactly as written in prompts.jsonl.

Usage (run from the repo root; API keys go in .env, see .env.example):
  python src/collection/collect.py --list-models            # real model IDs per provider
  python src/collection/collect.py --dry-run                # what would run, no API calls
  python src/collection/collect.py --models claude --limit 2 --k 1   # cheap smoke test
  python src/collection/collect.py --models claude chatgpt           # real run
  python src/collection/collect.py --audit                  # coverage / truncation / tokens
  python src/collection/collect.py --check-tokens --limit 2 # (claude) hidden-token check, free

Safe to stop (Ctrl+C) and rerun: finished files are skipped, files are written
atomically, and generation 0 is finished for ALL prompts before generation 1 starts,
so a half-finished run is still usable. Models without an API key are skipped.
"""
import argparse
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

PROMPTS = Path("data/prompts/prompts.jsonl")
OUT_DIR = Path("data/raw_responses")
FAILURES = OUT_DIR / "_failures.jsonl"

# ---- locked generation settings (see README) --------------------------------
# 1.0 because Claude's current models only accept their default temperature (1.0), and the
# Anthropic SDK 1.x no longer even has a temperature argument. Using 1.0 for every model
# keeps the sampling identical across models. It must stay > 0 so the k generations differ.
TEMPERATURE = 1.0
# 4000 is a safety stop, not a target: you are billed for tokens actually generated. It is high
# because tokenizers differ (Claude's newer one needs ~2 tokens/word vs ~1.3 elsewhere), so a
# tight cap would silently give each model a different word budget and truncate long stories.
MAX_TOKENS = 4000

# ---- models -------------------------------------------------------------------
# label = folder name under data/raw_responses (and the "model" column in features.csv).
# Only the Claude ID is verified. Confirm the others with --list-models before the
# first real run, and pick ONE non-reasoning chat model per provider (reasoning models
# spend the token cap on hidden thinking and may return nothing).
MODELS = {
    "claude":   {"provider": "anthropic", "model_id": "claude-sonnet-5-5",           "key": "ANTHROPIC_API_KEY"},
    # gpt-6-sol = OpenAI's everyday tier ($2/$10, same tier as Sonnet 5.5). It is a reasoning model
    # (default effort: medium), so reasoning is switched off with "extra". chat-latest is a moving
    # alias listed at $5/$30; gpt-6-luna is the $0.10/$0.50 volume tier.
    "chatgpt":  {"provider": "openai",    "model_id": "gpt-6-sol",                   "key": "OPENAI_API_KEY",
                 "extra": {"reasoning_effort": "none"}},
    # deepseek-chat/-reasoner were retired Jul 24 2026; --list-models (Oct 2026) shows deepseek-flash
    # (V4.1 Flash) and deepseek-v4-pro. V4 models THINK BY DEFAULT (billed as output, and temperature is
    # ignored while thinking); thinking is switched off through extra_body. Check reason_tok in --audit.
    "deepseek": {"provider": "deepseek",  "model_id": "deepseek-flash",            "key": "DEEPSEEK_API_KEY",
                 "extra": {"extra_body": {"thinking": {"type": "disabled"}}}},
    "gemini":   {"provider": "gemini",    "model_id": "gemini-3.8-flash",            "key": "GOOGLE_API_KEY"},
    # grok-4-1-fast-non-reasoning was retired May 15 2026 (it redirects to grok-4.3, effort none).
    # grok-4.3 supports reasoning_effort none..xhigh. Newer flagship: grok-4.7 ($2/$6).
    "grok":     {"provider": "grok",      "model_id": "grok-4.3",                    "key": "XAI_API_KEY",
                 "extra": {"reasoning_effort": "none"}},
}

TRUNCATED = {"length", "max_tokens", "MAX_TOKENS"}


class EmptyResponse(Exception):
    """The model answered but returned no text (blocked, or all tokens spent thinking)."""


# ---------------------------------------------------------------- setup helpers

def load_env(path=".env"):
    """Tiny .env reader (KEY=value lines) so we don't need python-dotenv."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip().strip('"').strip("'")
        if value:
            os.environ.setdefault(key.strip(), value)


def load_prompts(limit=None):
    """All prompts, or the first `limit` of each category (for smoke tests)."""
    rows, seen = [], {}
    with open(PROMPTS, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            seen[row["category"]] = seen.get(row["category"], 0) + 1
            if limit is None or seen[row["category"]] <= limit:
                rows.append(row)
    return rows


def out_path(label, prompt_id, gen):
    return OUT_DIR / label / prompt_id / f"gen_{gen}.json"


# ---------------------------------------------------------------- clients

_clients, _client_lock = {}, threading.Lock()


def make_client(provider):
    if provider == "anthropic":
        import anthropic
        return anthropic.Anthropic(max_retries=0, timeout=120)
    if provider == "openai":
        import openai
        return openai.OpenAI(max_retries=0, timeout=120)
    if provider == "deepseek":
        import openai
        return openai.OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com",
                             max_retries=0, timeout=120)
    if provider == "grok":
        import openai
        return openai.OpenAI(api_key=os.environ["XAI_API_KEY"], base_url="https://api.x.ai/v1",
                             max_retries=0, timeout=120)
    if provider == "gemini":
        from google import genai
        from google.genai import types
        return genai.Client(api_key=os.environ["GOOGLE_API_KEY"],
                            http_options=types.HttpOptions(timeout=120_000))   # 120 s, in ms
    raise ValueError(provider)


def get_client(provider):
    with _client_lock:
        if provider not in _clients:
            _clients[provider] = make_client(provider)
        return _clients[provider]


# ---------------------------------------------------------------- one API call per provider
# Each returns: text, model_version (what the API says actually ran), finish_reason,
# input_tokens, output_tokens, temperature (None if the model refused the setting).

ANTHROPIC_DEFAULT_TEMPERATURE = 1.0

# Sonnet 5.5 rejects {"type": "disabled"}; its API error says to send "between_tools" to turn
# thinking off. Set to None to send no thinking setting at all (model default).
# Run --check-tokens after a smoke test to see whether hidden tokens remain.
CLAUDE_THINKING = {"type": "between_tools"}


def call_anthropic(client, model_id, prompt, extra=None):
    # temperature is deliberately NOT sent: SDK 1.x removed the argument and current Claude
    # models only accept their default (1.0). We record the default that was actually used.
    kwargs = {"model": model_id, "max_tokens": MAX_TOKENS,
              "messages": [{"role": "user", "content": prompt}]}
    if CLAUDE_THINKING:
        kwargs["thinking"] = CLAUDE_THINKING
    r = client.messages.create(**kwargs)
    text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
    return {"text": text, "model_version": r.model, "finish_reason": r.stop_reason,
            "input_tokens": r.usage.input_tokens, "output_tokens": r.usage.output_tokens,
            "temperature": ANTHROPIC_DEFAULT_TEMPERATURE,
            "notes": f"temperature not sent (provider default); thinking={CLAUDE_THINKING}"}


_warned = set()


def call_openai_style(client, model_id, prompt, token_arg, extra=None):
    """OpenAI, DeepSeek and xAI all speak the OpenAI chat API; they differ in the name of the
    token-limit argument. Two one-time fallbacks, both recorded in `notes`/`temperature`:
      - a 400 about 'temperature' -> retry without it (temperature logged as null)
      - a 400 about the token argument -> retry with the other name (max_tokens <-> max_completion_tokens)"""
    temp, notes = TEMPERATURE, []
    tok_arg = token_arg
    for _ in range(3):
        kwargs = {"model": model_id, "messages": [{"role": "user", "content": prompt}],
                  tok_arg: MAX_TOKENS, **(extra or {})}
        if temp is not None:
            kwargs["temperature"] = temp
        try:
            r = client.chat.completions.create(**kwargs)
            break
        except Exception as exc:
            msg, code = str(exc).lower(), getattr(exc, "status_code", None)
            if code == 400 and temp is not None and "temperature" in msg:
                if model_id not in _warned:
                    _warned.add(model_id)
                    print(f"WARNING: {model_id} rejected temperature={TEMPERATURE}; "
                          f"collecting WITHOUT it (logged as temperature=null)", file=sys.stderr)
                temp = None
                continue
            other = "max_completion_tokens" if tok_arg == "max_tokens" else "max_tokens"
            if code == 400 and tok_arg in msg and other not in notes:
                notes.append(other)
                tok_arg = other
                continue
            raise
    else:
        raise RuntimeError("OpenAI-style call failed after fallbacks")
    choice = r.choices[0]
    usage = getattr(r, "usage", None)
    details = getattr(usage, "completion_tokens_details", None)
    note = []
    if extra:
        note.append(f"extra request args: {extra}")
    if notes:
        note.append(f"token arg swapped to {tok_arg}")
    return {"text": choice.message.content or "", "model_version": r.model,
            "finish_reason": choice.finish_reason,
            "input_tokens": getattr(usage, "prompt_tokens", None),
            "output_tokens": getattr(usage, "completion_tokens", None),
            "reasoning_tokens": getattr(details, "reasoning_tokens", None),
            "temperature": temp, "notes": "; ".join(note) or None}


# gemini-3.8-flash accepts thinking levels low / medium (default) / high. "minimal" is REJECTED, so
# "low" is the lowest possible: thinking cannot be switched off, only minimized. Thinking tokens are
# billed as output and count against max_output_tokens; they are recorded as reasoning_tokens.
GEMINI_THINKING_LEVEL = "low"


def call_gemini(client, model_id, prompt, extra=None):
    from google.genai import types
    thinking = types.ThinkingConfig(thinking_level=GEMINI_THINKING_LEVEL)   # no fallback: fail loudly

    def run(with_temperature):
        cfg = {"max_output_tokens": MAX_TOKENS}
        if with_temperature:
            cfg["temperature"] = TEMPERATURE
        return client.models.generate_content(
            model=model_id, contents=prompt,
            config=types.GenerateContentConfig(thinking_config=thinking, **cfg))

    temp = TEMPERATURE
    try:
        r = run(True)
    except Exception as exc:
        code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
        if code == 400 and "temperature" in str(exc).lower():
            if model_id not in _warned:
                _warned.add(model_id)
                print(f"WARNING: {model_id} rejected temperature={TEMPERATURE}; "
                      f"collecting WITHOUT it (logged as temperature=null)", file=sys.stderr)
            temp = None
            r = run(False)
        else:
            raise
    cand = r.candidates[0] if r.candidates else None
    finish = getattr(getattr(cand, "finish_reason", None), "name", None) or str(getattr(cand, "finish_reason", None))
    usage = getattr(r, "usage_metadata", None)
    prompt_t = getattr(usage, "prompt_token_count", None)
    cand_t = getattr(usage, "candidates_token_count", None)
    total_t = getattr(usage, "total_token_count", None)
    thoughts = getattr(usage, "thoughts_token_count", None)
    if thoughts is None and None not in (prompt_t, cand_t, total_t):
        thoughts = max(0, total_t - prompt_t - cand_t)   # field can be omitted; derive from the total
    return {"text": r.text or "", "model_version": getattr(r, "model_version", None),
            "finish_reason": finish, "input_tokens": prompt_t, "output_tokens": cand_t,
            "reasoning_tokens": thoughts,
            "temperature": temp, "notes": f"thinking_level={GEMINI_THINKING_LEVEL}"}


CALLERS = {
    "anthropic": call_anthropic,
    "openai":    lambda c, m, p, e=None: call_openai_style(c, m, p, "max_completion_tokens", e),
    "deepseek":  lambda c, m, p, e=None: call_openai_style(c, m, p, "max_tokens", e),
    "grok":      lambda c, m, p, e=None: call_openai_style(c, m, p, "max_tokens", e),
    "gemini":    call_gemini,
}


# ---------------------------------------------------------------- retries + saving

RETRY_NAMES = {"RateLimitError", "APIConnectionError", "APITimeoutError", "InternalServerError",
               "ServerError", "ServiceUnavailable", "ReadTimeout", "ConnectTimeout",
               "ConnectError", "RemoteProtocolError"}


def is_retryable(exc):
    """Rate limits, timeouts and 5xx are worth retrying; bad key / bad model ID /
    bad request are not (retrying them just burns time)."""
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    msg = str(exc)
    if status == 429 and ("PerDay" in msg or "per day" in msg.lower()):
        return False      # daily quota: waiting minutes won't help, and retries just use up more requests
    if isinstance(status, int) and (status in (408, 409, 429) or status >= 500):
        return True
    return type(exc).__name__ in RETRY_NAMES or isinstance(exc, (TimeoutError, ConnectionError))


def generate(cfg, prompt, attempts=8):    # waits: 2,4,8,16,32,60,60s = ~3 min before giving up on a call
    caller, client = CALLERS[cfg["provider"]], get_client(cfg["provider"])
    for attempt in range(attempts):
        try:
            return caller(client, cfg["model_id"], prompt, cfg.get("extra"))
        except Exception as exc:
            if attempt == attempts - 1 or not is_retryable(exc):
                raise
            wait = min(60, 2 ** (attempt + 1)) + random.random()          # 2,4,8,16,32s + jitter
            print(f"  [{cfg['model_id']}] {type(exc).__name__}: {str(exc)[:400]} -> retry "
                  f"{attempt + 1}/{attempts - 1} in {wait:.0f}s", flush=True)
            time.sleep(wait)


_failure_lock = threading.Lock()


def log_failure(label, row, gen, err):
    FAILURES.parent.mkdir(parents=True, exist_ok=True)
    entry = {"model": label, "prompt_id": row["prompt_id"], "gen": gen, "error": err,
             "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    with _failure_lock, open(FAILURES, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def collect_one(label, cfg, row, gen):
    res = generate(cfg, row["prompt"])
    if not res["text"].strip():
        raise EmptyResponse(f"empty text (finish_reason={res['finish_reason']})")
    record = {"prompt_id": row["prompt_id"], "category": row["category"], "model": label,
              "model_id": cfg["model_id"], "model_version": res["model_version"], "gen": gen,
              "temperature": res["temperature"], "max_tokens": MAX_TOKENS, "system_prompt": None,
              "collected_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "finish_reason": res["finish_reason"],
              "truncated": res["finish_reason"] in TRUNCATED,
              "input_tokens": res["input_tokens"], "output_tokens": res["output_tokens"],
              "reasoning_tokens": res.get("reasoning_tokens"),
              "notes": res.get("notes"), "text": res["text"]}
    path = out_path(label, row["prompt_id"], gen)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")          # write-then-rename: an interrupted run can't
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)                   # leave a half-written gen file behind


# ---------------------------------------------------------------- running a model

def pending(label, prompts, k):
    """Missing (row, gen) pairs, generation-major: gen 0 for every prompt first."""
    return [(row, gen) for gen in range(k) for row in prompts
            if not out_path(label, row["prompt_id"], gen).exists()]


def run_model(label, cfg, prompts, k, workers):
    todo, total = pending(label, prompts, k), len(prompts) * k
    print(f"[{label}] {total - len(todo)}/{total} already done, {len(todo)} to collect "
          f"(model_id={cfg['model_id']})")
    if not todo:
        return
    stop, lock = threading.Event(), threading.Lock()
    state = {"done": 0, "failed": 0, "streak": 0}
    start = time.time()
    verbose = len(todo) <= 30            # smoke tests: show every call as it finishes

    def work(item):
        if stop.is_set():
            return
        row, gen = item
        err, t0 = None, time.time()
        try:
            collect_one(label, cfg, row, gen)
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            log_failure(label, row, gen, err)
        if verbose:
            print(f"[{label}] {row['prompt_id']} gen {gen}: "
                  + ("ok" if err is None else f"FAILED - {err[:200]}") + f" ({time.time() - t0:.1f}s)",
                  flush=True)
        with lock:
            if err is None:
                state["done"] += 1
                state["streak"] = 0
            else:
                state["failed"] += 1
                state["streak"] += 1
                if state["streak"] >= 5 and not stop.is_set():
                    stop.set()
                    print(f"[{label}] 5 failures in a row - stopping this model. Last error: {err}")
            n = state["done"] + state["failed"]
            if n % 25 == 0 or n == len(todo):
                print(f"[{label}] {n}/{len(todo)} attempted, {state['failed']} failed, "
                      f"{time.time() - start:.0f}s")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        try:
            list(pool.map(work, todo))
        except KeyboardInterrupt:
            stop.set()
            print(f"[{label}] interrupted - finishing in-flight calls; rerun to resume")
            raise
    print(f"[{label}] finished: {state['done']} collected, {state['failed']} failed"
          + (f" (see {FAILURES})" if state["failed"] else ""))


# ---------------------------------------------------------------- audit / list-models

def audit(prompts, k):
    expected = len(prompts) * k
    fails = {}
    if FAILURES.exists():
        for line in open(FAILURES, encoding="utf-8"):
            m = json.loads(line)["model"]
            fails[m] = fails.get(m, 0) + 1
    print(f"expected per model: {expected} ({len(prompts)} prompts x k={k})\n")
    print(f"{'model':10}{'files':>7}{'missing':>9}{'truncated':>11}{'temp=null':>11}{'corrupt':>9}"
          f"{'avg_out_tok':>13}{'failures':>10}  versions")
    for label in MODELS:
        files = sorted((OUT_DIR / label).glob("*/gen_*.json"))
        ids = {r["prompt_id"] for r in prompts}
        recs, corrupt = [], 0
        for p in files:
            if p.parent.name not in ids:
                continue
            try:
                recs.append(json.loads(p.read_text(encoding="utf-8")))
            except Exception:
                corrupt += 1
        toks = [r["output_tokens"] for r in recs if r.get("output_tokens") is not None]
        versions = sorted({str(r.get("model_version")) for r in recs})
        print(f"{label:10}{len(recs):>7}{expected - len(recs) - corrupt:>9}"
              f"{sum(1 for r in recs if r.get('truncated')):>11}"
              f"{sum(1 for r in recs if r.get('temperature') is None):>11}{corrupt:>9}"
              f"{(sum(toks) / len(toks) if toks else 0):>13.0f}{fails.get(label, 0):>10}  {', '.join(versions)}")
    print("\nTruncated = hit the token cap. A high count means the model is long-winded or spends the "
          "cap on hidden thinking; fix before the full run (truncation distorts length features).")
    if fails:
        print("failures = lines in _failures.jsonl, cumulative over ALL runs. After fixing a problem, "
              "delete that file to reset the count.")

    # per-category breakdown: tokens per word separates "writes long" from "hidden thinking tokens"
    print(f"\n{'model':10}{'category':9}{'n':>4}{'truncated':>11}{'avg_out_tok':>13}{'avg_words':>11}"
          f"{'tok/word':>10}{'reason_tok':>12}")
    for label in MODELS:
        recs = []
        for p in sorted((OUT_DIR / label).glob("*/gen_*.json")):
            try:
                recs.append(json.loads(p.read_text(encoding="utf-8")))
            except Exception:
                pass
        for cat in ("qa", "email", "story"):
            rs = [r for r in recs if r.get("category") == cat and r.get("output_tokens")]
            if not rs:
                continue
            tok = sum(r["output_tokens"] for r in rs) / len(rs)
            words = sum(len(r["text"].split()) for r in rs) / len(rs)
            rt = [r["reasoning_tokens"] for r in rs if r.get("reasoning_tokens") is not None]
            rts = f"{sum(rt) / len(rt):>12.0f}" if rt else f"{'-':>12}"
            print(f"{label:10}{cat:9}{len(rs):>4}{sum(1 for r in rs if r.get('truncated')):>11}"
                  f"{tok:>13.0f}{words:>11.0f}{tok / max(words, 1):>10.2f}{rts}")
    print("tok/word depends on the tokenizer (Claude's newer one runs ~1.9-2.2 on plain English; "
          "markdown symbols add more).\nreason_tok = hidden reasoning tokens the API reported (should be 0 or "
          "'-'); for claude use --check-tokens.")


def check_tokens(prompts):
    """Free check (Anthropic's count_tokens costs nothing): compare the output tokens we were
    billed with the token count of the visible text. A big gap = hidden (thinking) tokens."""
    cfg = MODELS["claude"]
    if not os.environ.get(cfg["key"]):
        return print(f"{cfg['key']} not set")
    ids = {r["prompt_id"] for r in prompts}
    files = [p for p in sorted((OUT_DIR / "claude").glob("*/gen_*.json")) if p.parent.name in ids]
    if not files:
        return print("no claude files yet - run the smoke test first")
    client = get_client("anthropic")
    print(f"{'file':22}{'billed_out':>11}{'text_tok':>10}{'extra':>7}{'words':>7}{'text_tok/word':>15}")
    for p in files:
        rec = json.loads(p.read_text(encoding="utf-8"))
        n = client.messages.count_tokens(model=cfg["model_id"],
                                         messages=[{"role": "user", "content": rec["text"]}]).input_tokens
        words = len(rec["text"].split())
        print(f"{p.parent.name + '/' + p.stem:22}{rec['output_tokens']:>11}{n:>10}"
              f"{rec['output_tokens'] - n:>7}{words:>7}{n / max(words, 1):>15.2f}")
    print("extra = billed output tokens minus tokens in the visible text (about +/-10 is just overhead).")
    print("extra near 0 and text_tok/word high -> no hidden tokens; it's this model's tokenizer/format.")
    print("extra in the hundreds -> hidden thinking tokens are still being generated and billed.")


def list_models():
    for label, cfg in MODELS.items():
        if not os.environ.get(cfg["key"]):
            print(f"[{label}] {cfg['key']} not set - skipped")
            continue
        try:
            client = get_client(cfg["provider"])
            if cfg["provider"] == "anthropic":
                ids = [m.id for m in client.models.list(limit=100)]
            elif cfg["provider"] == "gemini":
                ids = [m.name for m in client.models.list()]
            else:
                ids = [m.id for m in client.models.list()]
            print(f"[{label}] currently configured: {cfg['model_id']}")
            print("   " + "\n   ".join(sorted(ids)))
        except Exception as exc:
            print(f"[{label}] could not list models: {type(exc).__name__}: {exc}")


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", choices=list(MODELS), help="default: every model that has a key")
    ap.add_argument("--k", type=int, default=5, help="generations per prompt (default 5)")
    ap.add_argument("--limit", type=int, help="only the first N prompts of each category (smoke test)")
    ap.add_argument("--workers", type=int, default=4, help="parallel calls per model; lower it on 429s")
    ap.add_argument("--dry-run", action="store_true", help="show what would run, make no API calls")
    ap.add_argument("--audit", action="store_true", help="summarize what has been collected")
    ap.add_argument("--list-models", action="store_true", help="list model IDs available to your keys")
    ap.add_argument("--check-tokens", action="store_true",
                    help="(claude) free check: billed output tokens vs tokens in the visible text")
    args = ap.parse_args()

    load_env()
    if args.list_models:
        return list_models()
    prompts = load_prompts(args.limit)
    if args.check_tokens:
        return check_tokens(prompts)
    if args.audit:
        return audit(prompts, args.k)

    for label in args.models or MODELS:
        cfg = MODELS[label]
        if not os.environ.get(cfg["key"]) and not args.dry_run:
            print(f"[{label}] {cfg['key']} not set - skipping")
            continue
        if args.dry_run:
            todo = pending(label, prompts, args.k)
            note = "" if os.environ.get(cfg["key"]) else f"  ({cfg['key']} not set)"
            print(f"[{label}] {len(todo)} of {len(prompts) * args.k} calls to make "
                  f"(model_id={cfg['model_id']}){note}")
        else:
            run_model(label, cfg, prompts, args.k, args.workers)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
