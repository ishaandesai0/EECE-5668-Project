"""RQ3 intervention 1: verbalized sampling (Zhang et al., 2025, arXiv:2510.01171).

Instead of asking each model the same prompt 5 separate times (the RQ1 baseline), ask ONCE for 5 different
responses, each with the probability the model gives it. The prompt is the authors' published user-prompt
version, copied from github.com/CHATS-lab/verbalized-sampling (README, Apache-2.0), with our prompt in place
of their example:

    <instructions>
    Generate 5 responses to the user query, each within a separate <response> tag. Each <response> must include
    a <text> and a numeric <probability>.
    Please sample at random from the tails of the distribution, such that the probability of each response is
    less than 0.10.
    </instructions>

    <our prompt, exactly as in prompts.jsonl>

The user-prompt version keeps the study's locked "no custom system prompt" setting. --variant full swaps the
second instruction line for "Please sample at random from the full distribution." (no probability cap).

Everything else is the RQ1 setup, reused from src/collection/collect.py: same five models and model IDs, same
temperature, same reasoning-off settings, same retries. ONE change: the output cap is raised from 4,000 to
--max-tokens (default 12,000), because five stories in one reply run to ~5,000 words. State this in the report.

Each of the 5 responses is saved as its own file, in the same layout as the baseline:
    data/raw_responses/<model>_vs/<prompt_id>/gen_0.json ... gen_4.json      (--variant full: <model>_vs_full)
so extract_features.py, diversity.py and the classifier read them with no changes. Each file also records the
stated probability and its position in the reply. The whole reply is kept in <prompt_id>/_raw.json (the name
does not match gen_*.json, so the feature scripts ignore it).

Runs on the held-out test prompts by default (split.json, 60 prompts), as planned for RQ3.

Usage (repo root; API keys in .env, same as collect.py):
  python src/interventions/verbalized_sampling.py --dry-run                      # show the prompt, no API calls
  python src/interventions/verbalized_sampling.py --models claude --limit 1      # smoke test: 3 prompts
  python src/interventions/verbalized_sampling.py --audit                        # parsed / truncated / tokens
  python src/interventions/verbalized_sampling.py                                # all models, test prompts
  python src/interventions/verbalized_sampling.py --retry-bad                    # redo replies that failed to parse

Safe to stop and rerun: prompts with a _raw.json are skipped (use --retry-bad to redo the ones not marked ok).
"""
import argparse
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "collection"))
import collect as cc  # noqa: E402

SPLIT = Path("data/splits/split.json")
K = 5

INSTRUCTIONS = (
    "<instructions>\n"
    "Generate 5 responses to the user query, each within a separate <response> tag. "
    "Each <response> must include a <text> and a numeric <probability>.\n"
    "{sampling}\n"
    "</instructions>\n\n"
)
SAMPLING = {
    "tails": "Please sample at random from the tails of the distribution, such that the probability of each "
             "response is less than 0.10.",
    "full": "Please sample at random from the full distribution.",
}
SUFFIX = {"tails": "_vs", "full": "_vs_full"}


def wrap(prompt, variant):
    return INSTRUCTIONS.format(sampling=SAMPLING[variant]) + prompt


# ---------------------------------------------------------------- parsing the reply
# Lenient on purpose: a missing closing tag ends at the next opening tag or the end of the reply.
RESPONSE = re.compile(r"<response>(.*?)(?=</response>|<response>|\Z)", re.S | re.I)
TEXT = re.compile(r"<text>(.*?)(?=</text>|<probability>|</response>|\Z)", re.S | re.I)
PROB = re.compile(r"<probability>\s*([0-9]*\.?[0-9]+)\s*(%?)", re.I)


def parse(reply):
    """[(text, probability or None), ...] in the order the model wrote them."""
    out = []
    for block in RESPONSE.findall(reply):
        t = TEXT.search(block)
        text = (t.group(1) if t else re.sub(r"<probability>.*", "", block, flags=re.S | re.I)).strip()
        p = PROB.search(block)
        prob = None
        if p:
            prob = float(p.group(1))
            if p.group(2) == "%":
                prob /= 100
        if text:
            out.append((text, prob))
    return out


# ---------------------------------------------------------------- one prompt

def folder(label, variant, prompt_id):
    return cc.OUT_DIR / f"{label}{SUFFIX[variant]}" / prompt_id


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def run_one(label, cfg, row, variant):
    d = folder(label, variant, row["prompt_id"])
    for old in d.glob("gen_*.json"):          # a rerun replaces the whole set, never mixes two replies
        old.unlink()
    res = cc.generate(cfg, wrap(row["prompt"], variant))
    parsed = parse(res["text"])
    truncated = res["finish_reason"] in cc.TRUNCATED
    status = "ok" if len(parsed) == K and not truncated else (
        "truncated" if truncated else f"parsed_{len(parsed)}")
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    shared = {"prompt_id": row["prompt_id"], "category": row["category"], "model": f"{label}{SUFFIX[variant]}",
              "base_model": label, "intervention": "verbalized_sampling", "vs_variant": variant,
              "model_id": cfg["model_id"], "model_version": res["model_version"],
              "temperature": res["temperature"], "max_tokens": cc.MAX_TOKENS, "system_prompt": None,
              "collected_at": now, "finish_reason": res["finish_reason"], "truncated": truncated,
              "reply_status": status, "n_parsed": len(parsed)}
    for i, (text, prob) in enumerate(parsed[:K]):
        write_json(d / f"gen_{i}.json", {**shared, "gen": i, "vs_position": i, "vs_probability": prob, "text": text})
    write_json(d / "_raw.json", {**shared, "input_tokens": res["input_tokens"], "output_tokens": res["output_tokens"],
                                 "reasoning_tokens": res.get("reasoning_tokens"), "notes": res.get("notes"),
                                 "sent_prompt": wrap(row["prompt"], variant), "reply": res["text"]})
    return status


def is_done(label, row, variant, retry_bad):
    raw = folder(label, variant, row["prompt_id"]) / "_raw.json"
    if not raw.exists():
        return False
    return not retry_bad or json.loads(raw.read_text(encoding="utf-8"))["reply_status"] == "ok"


# ---------------------------------------------------------------- prompts, audit, main

def load_prompts(split, limit):
    keep = None if split == "all" else set(json.loads(SPLIT.read_text(encoding="utf-8"))[split])
    rows, seen = [], {}
    for row in cc.load_prompts():
        if row["prompt_id"] in {"story-0005"} or (keep is not None and row["prompt_id"] not in keep):
            continue          # story-0005 is excluded everywhere (cites music no model received)
        seen[row["category"]] = seen.get(row["category"], 0) + 1
        if limit is None or seen[row["category"]] <= limit:
            rows.append(row)
    return rows


def audit(labels, variant, prompts):
    print(f"{'model':<14}{'replies':>8}{'ok':>5}{'trunc':>7}{'<5 parsed':>10}{'files':>7}"
          f"{'no prob':>8}{'out_tok mean/max':>18}{'words/resp':>11}")
    for label in labels:
        raws = [json.loads(p.read_text(encoding="utf-8"))
                for row in prompts if (p := folder(label, variant, row["prompt_id"]) / "_raw.json").exists()]
        gens = [json.loads(p.read_text(encoding="utf-8"))
                for row in prompts for p in folder(label, variant, row["prompt_id"]).glob("gen_*.json")]
        toks = [r["output_tokens"] for r in raws if r.get("output_tokens")]
        words = [len(g["text"].split()) for g in gens]
        print(f"{label + SUFFIX[variant]:<14}{len(raws):>8}{sum(r['reply_status'] == 'ok' for r in raws):>5}"
              f"{sum(r['truncated'] for r in raws):>7}{sum(r['n_parsed'] < K for r in raws):>10}{len(gens):>7}"
              f"{sum(g['vs_probability'] is None for g in gens):>8}"
              f"{(f'{sum(toks) / len(toks):.0f}/{max(toks)}' if toks else '-'):>18}"
              f"{(f'{sum(words) / len(words):.0f}' if words else '-'):>11}")
    print(f"\n{len(prompts)} prompts in this selection. Replies not 'ok' are listed in each _raw.json (reply_status).")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", choices=list(cc.MODELS), help="default: every model that has a key")
    ap.add_argument("--variant", choices=list(SAMPLING), default="tails",
                    help="tails = the authors' recommended prompt (default); full = no probability cap")
    ap.add_argument("--split", choices=["test", "train", "all"], default="test", help="which prompts (default test)")
    ap.add_argument("--limit", type=int, help="only the first N prompts of each category (smoke test)")
    ap.add_argument("--max-tokens", type=int, default=12000, help="output cap per reply (default 12000)")
    ap.add_argument("--workers", type=int, default=4, help="parallel calls per model; lower it on 429s")
    ap.add_argument("--retry-bad", action="store_true", help="also rerun prompts whose reply was not 'ok'")
    ap.add_argument("--dry-run", action="store_true", help="show the wrapped prompt and the plan, no API calls")
    ap.add_argument("--audit", action="store_true", help="summarize what has been collected")
    args = ap.parse_args()

    cc.load_env()
    cc.MAX_TOKENS = args.max_tokens            # collect.py's callers read this at call time
    prompts = load_prompts(args.split, args.limit)
    labels = args.models or [m for m, c in cc.MODELS.items() if os.environ.get(c["key"])]

    if args.audit:
        audit(args.models or list(cc.MODELS), args.variant, prompts)
        return
    if args.dry_run:
        print("Example of what is sent:\n" + "-" * 60 + "\n" + wrap(prompts[0]["prompt"], args.variant) + "\n" + "-" * 60)
        for label in labels or list(cc.MODELS):
            todo = sum(not is_done(label, r, args.variant, args.retry_bad) for r in prompts)
            print(f"{label + SUFFIX[args.variant]}: {todo} of {len(prompts)} prompts to run")
        if not labels:
            print("No API keys found in .env, so nothing would actually run.")
        return
    if not labels:
        sys.exit("No API keys found. Copy .env.example to .env and fill in the keys (see the README).")

    for label in labels:
        cfg = cc.MODELS[label]
        todo = [r for r in prompts if not is_done(label, r, args.variant, args.retry_bad)]
        print(f"{label}: {len(todo)} prompts to run ({cfg['model_id']}, max_tokens {cc.MAX_TOKENS})", flush=True)

        def work(row, label=label, cfg=cfg):
            try:
                status = run_one(label, cfg, row, args.variant)
            except Exception as exc:
                cc.log_failure(f"{label}{SUFFIX[args.variant]}", row, "vs", f"{type(exc).__name__}: {str(exc)[:500]}")
                status = f"FAILED {type(exc).__name__}"
            print(f"  {label} {row['prompt_id']}: {status}", flush=True)
            return status

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(work, todo))
        print(f"{label}: {sum(s == 'ok' for s in results)} ok of {len(results)}\n", flush=True)
    print("Next: --audit to check, then python src/interventions/diversity.py --split test "
          "--models <model> <model>_vs")


if __name__ == "__main__":
    main()
