"""Build the prompt set for the "AI voice" project.

Writes one JSONL file with ~300 prompts (100 per category), each paired with
one human-written reference answer. Every later step (API collection, feature
extraction, analysis) reads from this file.

Categories and sources
  qa      HC3 reddit_eli5 subset   (questions answered by Reddit users)
  email   AESLC (Enron emails)     (work emails from people's "sent" folders)
  story   WritingPrompts test set  (Reddit r/WritingPrompts stories)

  The practical-writing slot is email by default. `--practical advice` swaps
  in HC3 finance + medicine answers instead (the earlier plan, kept as a fallback).

Usage (needs internet access to huggingface.co and github.com):
  pip install -r requirements.txt   # pandas, pyarrow, huggingface_hub
  python src/prompts/build_prompts.py --out data/prompts/prompts.jsonl

  If you've already cloned https://github.com/ryanzhumich/AESLC, point at it
  with --aeslc-dir path/to/AESLC instead of downloading it again.

Output fields per line
  prompt_id        stable ID, e.g. "qa-0007"
  category         qa | email | story   (or advice, with --practical advice)
  source           dataset and subset the prompt came from
  source_id        row ID in that dataset (for tracing back)
  prompt           exact text to send to every model
  human_reference  one human-written answer or story, cleaned
  human_words      word count of human_reference
"""

import argparse
import io
import json
import random
import re
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

HC3_REPO = "Hello-SimpleAI/HC3"
WP_REPO = "euclaise/writingprompts"
AESLC_ZIP = "https://github.com/ryanzhumich/AESLC/archive/refs/heads/master.zip"

# Human references outside these word ranges are dropped, so very short
# one-liners and very long posts don't dominate the comparison.
WORD_RANGE = {"qa": (60, 400), "advice": (60, 400), "email": (60, 400),
              "story": (150, 800)}

# HC3 replaced links in Reddit posts with placeholders like "URL_0". The models
# can't see those links, and no AI answer would contain the token, so any
# row that has one (in the question or the human answer) is dropped.
URL_TOKEN = re.compile(r"URL_\d+")

STORY_INSTRUCTION = "Write a short story based on this prompt: "
EMAIL_INSTRUCTION = 'Write a work email with the subject line "{subject}". It should be about: {gist}.'


# ---------------------------------------------------------------- cleaning

def word_count(text):
    return len(text.split())


def clean_whitespace(text):
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def detokenize(text):
    """Undo NLTK-style pre-tokenization ("do n't" , "word ." , "<newline>").

    Both WritingPrompts AND HC3's reddit_eli5 answers (sourced from the
    classic ELI5 dataset) ship pre-tokenized this way. Skipping this for
    either one leaves a dead-giveaway artifact (space before every period/
    comma/contraction) that no LLM output would ever produce — the "human"
    class would be trivially separable on spacing alone, not genuine style.
    Used on HC3 question/answer text and WritingPrompts prompt/story text."""
    text = text.replace("<newline>", "\n")
    text = text.replace("``", '"').replace("''", '"')
    text = re.sub(r" (n't|'s|'re|'ve|'ll|'m|'d)\b", r"\1", text)   # do n't -> don't
    text = re.sub(r" ([.,!?;:%)\]])", r"\1", text)                  # word . -> word.
    text = re.sub(r"([(\[$]) ", r"\1", text)                         # ( word -> (word
    text = re.sub(r'" (.*?) "', r'"\1"', text)                       # " hi " -> "hi"
    text = re.sub(r" *\n *", "\n", text)
    text = fix_curly_quotes(text)
    return clean_whitespace(text)


def clean_wp_prompt(text):
    """Strip the [ WP ] tag and fix tokenization in the prompt itself."""
    text = re.sub(r"^\s*\[\s*\w+\s*\]\s*", "", text)
    return detokenize(text)


# Curly quote marks (hard to type, so we use their codes)
OPEN_DOUBLE = "\u201c"   # “
CLOSE_DOUBLE = "\u201d"  # ”
OPEN_SINGLE = "\u2018"   # ‘
APOSTROPHE = "\u2019"    # ’


def fix_curly_quotes(text):
    """detokenize() only handles straight quotes; WritingPrompts (and a few
    HC3 answers) also have spaced-out curly quotes: "It ’ s", "“ Hi ”"."""
    text = text.replace(OPEN_DOUBLE + " ", OPEN_DOUBLE)
    text = text.replace(" " + CLOSE_DOUBLE, CLOSE_DOUBLE)
    text = text.replace(OPEN_SINGLE + " ", OPEN_SINGLE)
    # "It ’ s" -> "It’s"
    text = re.sub(" " + APOSTROPHE + r" ?(s|t|d|ll|re|ve|m)\b", APOSTROPHE + r"\1", text)
    # "‘sorry ’" -> "‘sorry’"
    text = text.replace(" " + APOSTROPHE, APOSTROPHE)
    return text


def fix_email_encoding(text):
    """A few AESLC emails still contain old email-encoding codes
    ("Than= ks=20"). Only touches emails that contain "=20"."""
    if "=20" not in text:
        return text
    text = text.replace("=01)", "-").replace("=01,", "'")
    text = text.replace("=20", "").replace("= ", "")
    return re.sub(" {2,}", " ", text)


# ---------------------------------------------------------------- loading

def find_file(repo, wanted):
    """Find a file in a Hugging Face dataset repo whose name matches `wanted`."""
    files = HfApi().list_repo_files(repo, repo_type="dataset")
    hits = [f for f in files if wanted(f)]
    if not hits:
        raise FileNotFoundError(f"No matching file in {repo}. Files: {files}")
    return hf_hub_download(repo, hits[0], repo_type="dataset")


def load_hc3(subset):
    """One HC3 subset as a DataFrame with columns id, question, human_answers."""
    path = find_file(HC3_REPO, lambda f: Path(f).name == f"{subset}.jsonl")
    df = pd.read_json(path, lines=True)
    missing = {"question", "human_answers"} - set(df.columns)
    if missing:
        raise KeyError(f"HC3 {subset} is missing columns {missing}; has {list(df.columns)}")
    if "id" not in df.columns:
        df["id"] = df.index
    df["subset"] = subset
    return df


def load_wp_test():
    """WritingPrompts test split as a DataFrame with columns prompt, story."""
    path = find_file(WP_REPO, lambda f: "test" in Path(f).name
                     and f.endswith((".parquet", ".jsonl", ".csv")))
    if path.endswith(".parquet"):
        df = pd.read_parquet(path)
    elif path.endswith(".jsonl"):
        df = pd.read_json(path, lines=True)
    else:
        df = pd.read_csv(path)
    missing = {"prompt", "story"} - set(df.columns)
    if missing:
        raise KeyError(f"WritingPrompts is missing columns {missing}; has {list(df.columns)}")
    df["row"] = df.index
    return df


def load_aeslc(aeslc_dir=None, cache_dir=".cache"):
    """AESLC dev + test emails as a DataFrame with columns
    file, body, subject, annotations. Downloads the GitHub repo once if needed."""
    if aeslc_dir is None:
        root = Path(cache_dir) / "AESLC-master"
        if not root.exists():
            print("Downloading AESLC from GitHub ...")
            data = urllib.request.urlopen(AESLC_ZIP, timeout=120).read()
            zipfile.ZipFile(io.BytesIO(data)).extractall(cache_dir)
        aeslc_dir = root
    base = Path(aeslc_dir) / "enron_subject_line"
    rows = []
    for split in ("dev", "test"):          # only dev/test carry human annotations
        for path in sorted((base / split).glob("*.subject")):
            text = path.read_text(encoding="utf-8", errors="replace")
            parts = re.split(r"^@(subject|ann\d)\s*$", text, flags=re.M)
            body, fields = parts[0], dict(zip(parts[1::2], parts[2::2]))
            rows.append({"file": f"{split}/{path.name}",
                         "body": body,
                         "subject": fields.get("subject", "").strip(),
                         "annotations": [fields[k].strip() for k in ("ann0", "ann1", "ann2")
                                         if fields.get(k, "").strip()]})
    if not rows:
        raise FileNotFoundError(f"No AESLC emails found under {base}")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- building

def hc3_candidates(df, category, rng):
    """One candidate per question: a random human answer (among that question's
    own answers) that fits the length range. Shuffled per-question so we don't
    always land on whichever answer happened to be listed first.
    Questions containing a URL_n placeholder are skipped entirely, and answers
    containing one are skipped in favor of another answer to the same question."""
    lo, hi = WORD_RANGE[category]
    rows = []
    for _, r in df.iterrows():
        answers = list(r["human_answers"]) if isinstance(r["human_answers"], list) else []
        rng.shuffle(answers)
        question = detokenize(str(r["question"]))
        if not question or URL_TOKEN.search(question):
            continue
        for a in answers:
            a = detokenize(str(a))
            if URL_TOKEN.search(a):
                continue
            if lo <= word_count(a) <= hi:
                rows.append({"category": category,
                             "source": f"HC3/{r['subset']}",
                             "source_id": str(r["id"]),
                             "prompt": question,
                             "human_reference": a})
                break
    return rows


def clean_email(body):
    """AESLC stores one sentence per line, so original paragraph breaks are lost.
    Join the sentences into running text; paragraph features can't be compared."""
    return clean_whitespace(" ".join(line.strip() for line in body.splitlines()))


def email_candidates(df):
    """Emails from people's own "sent" folders only (written by that person,
    not mass announcements). The prompt uses the subject line plus the longest
    of the three human-written summaries of what the email is for."""
    lo, hi = WORD_RANGE["email"]
    rows = []
    for _, r in df.iterrows():
        if "_sent" not in r["file"]:
            continue
        body = clean_email(r["body"])
        body = fix_email_encoding(body)
        if not (lo <= word_count(body) <= hi) or not r["subject"] or not r["annotations"]:
            continue
        gist = max(r["annotations"], key=len).rstrip(".")
        rows.append({"category": "email",
                     "source": "AESLC/" + r["file"].split("/")[0],
                     "source_id": r["file"],
                     "prompt": EMAIL_INSTRUCTION.format(subject=r["subject"], gist=gist),
                     "human_reference": body})
    return rows


def wp_candidates(df, rng):
    """Only [ WP ] prompts (plain writing prompts), one story per prompt.
    Row order is shuffled first so that when a prompt has multiple submitted
    stories, which one we keep is random rather than whichever came first in
    the original (likely upvote-sorted) dataset order."""
    lo, hi = WORD_RANGE["story"]
    df = df[df["prompt"].str.match(r"^\s*\[\s*WP\s*\]", na=False)]
    row_list = list(df.iterrows())
    rng.shuffle(row_list)
    rows, seen = [], set()
    for _, r in row_list:
        prompt = clean_wp_prompt(r["prompt"])
        if prompt in seen:
            continue
        story = detokenize(str(r["story"]))
        if lo <= word_count(story) <= hi:
            seen.add(prompt)
            rows.append({"category": "story",
                         "source": "WritingPrompts/test",
                         "source_id": str(r["row"]),
                         "prompt": STORY_INSTRUCTION + prompt,
                         "human_reference": story})
    return rows


def sample(rows, n, rng, label):
    if len(rows) < n:
        print(f"WARNING: only {len(rows)} usable {label} prompts; using all of them")
        n = len(rows)
    return rng.sample(rows, n)


def build(per_category, seed, loaders, practical="email"):
    rng = random.Random(seed)
    qa = hc3_candidates(loaders["hc3"]("reddit_eli5"), "qa", rng)
    story = wp_candidates(loaders["wp"](), rng)

    if practical == "email":
        email = email_candidates(loaders["aeslc"]())
        print(f"Usable after filtering: qa={len(qa)}, email={len(email)}, story={len(story)}")
        middle = sample(email, per_category, rng, "email")
    else:
        advice_fin = hc3_candidates(loaders["hc3"]("finance"), "advice", rng)
        advice_med = hc3_candidates(loaders["hc3"]("medicine"), "advice", rng)
        print(f"Usable after filtering: qa={len(qa)}, advice finance={len(advice_fin)}, "
              f"advice medicine={len(advice_med)}, story={len(story)}")
        half = per_category // 2
        middle = (sample(advice_fin, half, rng, "finance advice")
                  + sample(advice_med, per_category - half, rng, "medicine advice"))

    picked = (sample(qa, per_category, rng, "qa")
              + middle
              + sample(story, per_category, rng, "story"))

    counters = {}
    for row in picked:
        c = row["category"]
        counters[c] = counters.get(c, 0) + 1
        row["prompt_id"] = f"{c}-{counters[c]:04d}"
        row["human_words"] = word_count(row["human_reference"])
    keys = ["prompt_id", "category", "source", "source_id", "prompt",
            "human_reference", "human_words"]
    return [{k: r[k] for k in keys} for r in picked]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/prompts/prompts.jsonl")
    ap.add_argument("--per-category", type=int, default=100)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--practical", choices=["email", "advice"], default="email",
                    help="which source fills the practical-writing category")
    ap.add_argument("--aeslc-dir", default=None,
                    help="path to an existing AESLC clone (skips the download)")
    args = ap.parse_args()

    loaders = {"hc3": load_hc3, "wp": load_wp_test,
               "aeslc": lambda: load_aeslc(args.aeslc_dir)}
    rows = build(args.per_category, args.seed, loaders, args.practical)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = pd.DataFrame(rows).groupby(["category", "source"])["human_words"] \
        .agg(["count", "median", "min", "max"])
    print(f"\nWrote {len(rows)} prompts to {args.out}\n")
    print(summary.to_string())


if __name__ == "__main__":
    main()
