"""RQ2: generate responses from the OLMo 2 1B base / SFT / DPO / instruct checkpoints.

Sends the same 300 prompts as the five assistants (data/prompts/prompts.jsonl) and writes
  data/raw_responses/olmo2_<stage>/<prompt_id>/gen_<k>.json
in the same layout and fields as collect.py, so extract_features.py and sanity_check.py read them
unchanged (the folder name becomes the "model"). Keep these four labels out of the RQ1 classifier.

Prompting:
  sft / dpo / instruct  the model's chat template, prompt verbatim, no system prompt
  base                  a neutral scaffold "### Request ... ### Response" (no examples, so no human style
                        is injected), stopping when the model starts a new "###" section
  --scaffold-all        control for the format confound: sft / dpo / instruct get the base scaffold instead of
                        their chat template, saved as olmo2_<stage>_scaffold (base already uses the scaffold,
                        so it is skipped; compare it with olmo2_base). Use with --limit for a subset
Sampling matches the API runs as far as HF allows: temperature 1.0, top_p 1.0, top_k OFF (HF defaults
to top_k=50), no repetition penalty.

Resumable: finished files are skipped, writes are atomic, and generation 0 of every prompt is done
before generation 1. Needs a GPU. Volta (V100) has no bfloat16, so the default dtype is float16.

Usage (repo root, on a GPU node, venv active):
  python src/olmo_tracing/generate.py --dry-run
  python src/olmo_tracing/generate.py --stages instruct --limit 2 --k 1 --batch-size 6    # smoke test
  python src/olmo_tracing/generate.py --stages instruct --limit 20 --k 1 --batch-size 64  # throughput
  python src/olmo_tracing/generate.py --stages base sft dpo instruct --k 5                # full run
  python src/olmo_tracing/generate.py --stages sft dpo instruct --scaffold-all --limit 30 --k 1   # one-frame control
  python src/olmo_tracing/generate.py --size 7b --stages instruct --limit 20 --k 1 --batch-size 8  # 7B benchmark

--size picks the OLMo 2 model size (1b is the default and keeps the original olmo2_<stage> labels; 7b and 13b are
saved as olmo2_7b_<stage> and olmo2_13b_<stage>). Bigger models need a smaller batch: the weights take about 15 GB
(7B) in float16 and every answer in a batch adds attention memory, so on a 32 GB V100 use about 8 for 7B; the
default is 32 for 1b, 8 for 7b and 4 for 13b (13B needs a bigger GPU than a V100).
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROMPTS = Path("data/prompts/prompts.jsonl")
OUT_DIR = Path("data/raw_responses")

FORMATS = {"base": "scaffold", "sft": "chat", "dpo": "chat", "instruct": "chat"}
SIZE_REPOS = {   # size: (label prefix, {stage: Hugging Face repo})
    "1b":  ("olmo2",     {"base": "allenai/OLMo-2-0425-1B", "sft": "allenai/OLMo-2-0425-1B-SFT",
                          "dpo": "allenai/OLMo-2-0425-1B-DPO", "instruct": "allenai/OLMo-2-0425-1B-Instruct"}),
    "7b":  ("olmo2_7b",  {"base": "allenai/OLMo-2-1124-7B", "sft": "allenai/OLMo-2-1124-7B-SFT",
                          "dpo": "allenai/OLMo-2-1124-7B-DPO", "instruct": "allenai/OLMo-2-1124-7B-Instruct"}),
    "13b": ("olmo2_13b", {"base": "allenai/OLMo-2-1124-13B", "sft": "allenai/OLMo-2-1124-13B-SFT",
                          "dpo": "allenai/OLMo-2-1124-13B-DPO", "instruct": "allenai/OLMo-2-1124-13B-Instruct"}),
}
DEFAULT_BATCH = {"1b": 32, "7b": 8, "13b": 4}


def make_stages(size):
    prefix, repos = SIZE_REPOS[size]
    return {st: {"label": f"{prefix}_{st}", "repo": repo, "format": FORMATS[st]} for st, repo in repos.items()}


STAGES = make_stages("1b")
TEMPERATURE = 1.0
SCAFFOLD = "Request:\n{prompt}\n\nResponse:\n"
STOP = "\nRequest:"


def load_prompts(limit=None):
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


def pending(label, prompts, k):
    """Missing (row, gen) pairs: generation-major, and within a generation shortest prompt first
    (similar lengths batch together with little padding)."""
    todo = [(row, gen) for gen in range(k) for row in prompts
            if not out_path(label, row["prompt_id"], gen).exists()]
    todo.sort(key=lambda t: (t[1], len(t[0]["prompt"])))
    return todo


def save(stage, cfg, row, gen, res, max_new_tokens, dtype):
    record = {"prompt_id": row["prompt_id"], "category": row["category"], "model": cfg["label"],
              "model_id": cfg["repo"], "model_version": cfg["repo"], "gen": gen,
              "temperature": TEMPERATURE, "max_tokens": max_new_tokens, "system_prompt": None,
              "collected_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "finish_reason": res["finish_reason"], "truncated": res["finish_reason"] == "length",
              "input_tokens": res["input_tokens"], "output_tokens": res["output_tokens"],
              "reasoning_tokens": None,
              "notes": f"{cfg['format']} format; {dtype}; top_k off, top_p 1.0",
              "text": res["text"]}
    path = out_path(cfg["label"], row["prompt_id"], gen)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def run_stage(stage, cfg, prompts, k, batch_size, generate_batch, max_new_tokens, dtype):
    """generate_batch(list of prompt strings) -> list of dicts: text, finish_reason, input_tokens,
    output_tokens. Kept separate from the model code so the loop can be tested without a GPU."""
    todo, total = pending(cfg["label"], prompts, k), len(prompts) * k
    print(f"[{stage}] {total - len(todo)}/{total} already done, {len(todo)} to generate ({cfg['repo']})")
    start, done_tokens = time.time(), 0
    for i in range(0, len(todo), batch_size):
        chunk = todo[i:i + batch_size]
        t0 = time.time()
        results = generate_batch([row["prompt"] for row, _ in chunk])
        for (row, gen), res in zip(chunk, results):
            save(stage, cfg, row, gen, res, max_new_tokens, dtype)
            done_tokens += res["output_tokens"]
        n = min(i + batch_size, len(todo))
        rate = n / (time.time() - start)
        print(f"[{stage}] {n}/{len(todo)} done | batch {time.time() - t0:.0f}s | "
              f"{sum(r['output_tokens'] for r in results) / max(time.time() - t0, 1e-9):.0f} tok/s | "
              f"ETA {(len(todo) - n) / max(rate, 1e-9) / 60:.0f} min", flush=True)
    print(f"[{stage}] finished: {len(todo)} generated in {(time.time() - start) / 60:.1f} min, "
          f"{done_tokens} tokens")


def make_generator(cfg, dtype, max_new_tokens):
    """Load one checkpoint on the GPU and return generate_batch(prompts)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg["repo"])
    tok.padding_side = "left"                       # required for batched decoder-only generation
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(cfg["repo"], dtype=getattr(torch, dtype)).to("cuda").eval()
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, (list, tuple)) else [eos if eos is not None else tok.eos_token_id])
    chat = cfg["format"] == "chat"

    def build(prompt):
        if chat:
            return tok.apply_chat_template([{"role": "user", "content": prompt}],
                                           add_generation_prompt=True, tokenize=False)
        return SCAFFOLD.format(prompt=prompt)

    @torch.inference_mode()
    def generate_batch(prompts):
        # the chat template already contains the special tokens; the base scaffold needs them added
        enc = tok([build(p) for p in prompts], return_tensors="pt", padding=True,
                  add_special_tokens=not chat).to("cuda")
        kwargs = dict(max_new_tokens=max_new_tokens, do_sample=True, temperature=TEMPERATURE,
                      top_k=0, top_p=1.0, pad_token_id=tok.pad_token_id)
        if not chat:
            kwargs.update(stop_strings=[STOP], tokenizer=tok)
        out = model.generate(**enc, **kwargs)
        new = out[:, enc["input_ids"].shape[1]:].tolist()
        n_in = enc["attention_mask"].sum(dim=1).tolist()
        results = []
        for ids, n_prompt in zip(new, n_in):
            ended = False
            for j, t in enumerate(ids):
                if t in eos or t == tok.pad_token_id:      # EOS, or padding after a stop string
                    ids, ended = ids[:j], t in eos
                    break
            text = tok.decode(ids, skip_special_tokens=True)
            if not chat and STOP in text:
                text, ended = text.split(STOP)[0], True
            results.append({"text": text.strip(), "finish_reason": "stop" if ended else "length",
                            "input_tokens": int(n_prompt), "output_tokens": len(ids)})
        return results

    return generate_batch


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", nargs="+", choices=list(STAGES), default=list(STAGES))
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--limit", type=int, help="only the first N prompts of each category")
    ap.add_argument("--size", default="1b", choices=list(SIZE_REPOS), help="OLMo 2 model size (default 1b)")
    ap.add_argument("--batch-size", type=int, help="default depends on --size (32 for 1b, 8 for 7b, 4 for 13b)")
    ap.add_argument("--max-new-tokens", type=int, default=1500)
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    ap.add_argument("--scaffold-all", action="store_true",
                    help="control: give sft/dpo/instruct the base scaffold instead of their chat template "
                         "(saved as olmo2_<stage>_scaffold; base already uses it, so it is skipped)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    prompts = load_prompts(args.limit)
    stages = make_stages(args.size)
    batch_size = args.batch_size or DEFAULT_BATCH[args.size]
    for stage in args.stages:
        cfg = stages[stage]
        if args.scaffold_all:
            if cfg["format"] == "scaffold":
                print(f"[{stage}] already uses the scaffold: nothing to do (compare with {cfg['label']})")
                continue
            cfg = {**cfg, "label": cfg["label"] + "_scaffold", "format": "scaffold"}
        if args.dry_run:
            print(f"[{stage}] {len(pending(cfg['label'], prompts, args.k))} of {len(prompts) * args.k} "
                  f"generations to make ({cfg['repo']}, {cfg['format']} format)")
            continue
        gen = make_generator(cfg, args.dtype, args.max_new_tokens)
        run_stage(stage, cfg, prompts, args.k, batch_size, gen, args.max_new_tokens, args.dtype)
        del gen
        try:
            import gc, torch
            gc.collect()
            torch.cuda.empty_cache()
        except Exception:
            pass


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
