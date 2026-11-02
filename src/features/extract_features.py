"""Turn each piece of writing into a row of style numbers (RQ1).

Reads the human references from data/prompts/prompts.jsonl and the AI
responses in data/raw_responses/<model>/<prompt_id>/gen_<k>.json.
Writes one row per text to results/tables/features.csv.

The AI responses include text that frames the writing rather than being
part of it, such as the email subject line, a story title, or a closing
note to the user. These are removed before measuring, so the features
describe the writing itself. Each is still recorded in a yes/no column
(has_subject_line, has_title, has_postscript), because the habit itself
differs between models. Files on disk are not modified.

Counts are per 100 words so longer texts don't look "more stylish".
"""
import csv
import json
import re
import statistics
from pathlib import Path

PROMPTS = Path("data/prompts/prompts.jsonl")
RESPONSES = Path("data/raw_responses")
OUTPUT = Path("results/tables/features.csv")
JUZEK_FILE = Path("data/wordlists/juzek_focal_words.txt")
KOBAK_FILE = Path("data/wordlists/kobak_excess_words.csv")

# Prompts to leave out of the analysis
# story-0005 refers to music "listed below" that no model received.
EXCLUDE_PROMPTS = {"story-0005"}


# The 21 focal words from Juzek & Ward (2025, COLING): These are words that
# spiked in scientific writing after ChatGPT and that ChatGPT-3.5 overuses
# compared with humans. One word per line in the file. The paper lists
# inflected forms, so they are matched exactly ("delves" and "delve" are
# separate entries).
def load_juzek_words(path=JUZEK_FILE):
    with open(path, encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip()}


JUZEK_WORDS = load_juzek_words()

# Kobak et al. (2025, Science Advances) excess words: words whose use in
# PubMed abstracts rose sharply after LLMs appeared. The file lists all 900
# excess words from 2013-2024 with the authors' labels. We keep the words
# labelled "style" (407), minus function words, which in casual text are
# common for reasons unrelated to AI (e.g. "like", "this", "their").
# Function words removed:
#   - words the authors tagged as preposition, pronoun or particle
#   - words on scikit-learn's English stop-word list (written out below
#     so the script doesn't need scikit-learn installed)
# This leaves 386 words. Inflected forms, matched exactly.
# Source: github.com/berenslab/llm-excess-vocab (MIT license).
KOBAK_FUNCTION_POS = {"preposition", "pronoun", "pronoun/adverb", "particle"}
KOBAK_STOPWORDS = {"across", "between", "both", "during", "however", "into",
                   "their", "thereby", "these", "this", "through", "were",
                   "while", "within"}


def load_kobak_style_words(path=KOBAK_FILE):
    with open(path, encoding="utf-8") as f:
        return {row["word"] for row in csv.DictReader(f)
                if row["type"] == "style"
                and row["part_of_speech"] not in KOBAK_FUNCTION_POS
                and row["word"] not in KOBAK_STOPWORDS}


KOBAK_STYLE_WORDS = load_kobak_style_words()

# Words that soften a claim.
HEDGES = ["perhaps", "possibly", "might", "arguably", "likely", "generally",
          "typically", "somewhat", "often"]

# Curly quotes and apostrophes, written as codes (they're hard to type)
CURLY = "\u201c\u201d\u2018\u2019"   # “ ” ‘ ’
STRAIGHT = "\"'"


# ==== Patterns ====
# Refusals: only checked in the first 250 characters, since a story
# character can say "I can't". Same rule as sanity_check.py.
REFUSAL = re.compile(
    r"i can['\u2019]?t (help|assist|write|create|fulfill|comply|do that)|"
    r"i cannot (help|assist|write|create|fulfill|comply)|"
    r"i['\u2019]?m sorry, but|i am sorry, but|i must decline|"
    r"i won['\u2019]?t be able to|i['\u2019]?m not able to (help|assist)|"
    r"as an ai\b",
    re.I)

# A closing offer from the assistant to the user (not part of the email or
# story). Plain "let me know if" is NOT counted: real emails say that.
OFFER = re.compile(
    r"let me know if you['\u2019]?d like|let me know if you would like|"
    r"would you like me to|do you want me to|want me to|"
    r"i can (also|adjust|tailor|revise|rewrite|make it|write|create|help)|"
    r"if you share|hope this helps|"
    r"happy to (adjust|revise|tweak|tailor|rewrite)",
    re.I)

# First line like "Subject: X", "**Subject: X**" or "# Subject: X"
SUBJECT = re.compile(r"^[#>\s*]*subject\s*:", re.I)

# A divider line: ---, ***, * * *
DIVIDER = re.compile(r"^\s*([-*_=~]\s*){3,}$")

# A bullet point: "- x", "* x", "+ x", "1. x", "1) x"
BULLET = re.compile(r"^\s*([-*+\u2022]|\d+[.)])\s+\S")

# A markdown header: "# Title" to "###### Title"
HEADER = re.compile(r"^\s*#{1,6}\s")

# The line under a markdown table's header row: |---|---|
TABLE_RULE = re.compile(
    r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$")

# A fill-in placeholder: [Your Name] (not a markdown link: [text](url))
PLACEHOLDER = re.compile(r"\[[^\[\]\n]{2,80}\](?!\()")

# Bracketed Reddit notes and tags are not placeholders: [edit: ...], [WP]
NOT_PLACEHOLDER = re.compile(
    r"^\s*(edit|update|wp|ot|eu|tt|cw|tw|nsfw|sp|pi|ps)\b", re.I)

# Bold text: **like this**
BOLD = re.compile(r"\*\*[^*\n]+\*\*")

# A whole line in bold, used as a heading: "**Key points:**"
BOLD_LINE = re.compile(r"^\*\*[^*\n]+\*\*:?$")

# Sentence-ending punctuation at the end of a line, allowing closing
# quotes, brackets or markdown after it: 'end."' or "end.**"
END_PUNCT = re.compile(r"[.!?\u2026][\"'\u201d\u2019)*_]*$")


# ==== Helper Functions ====
def get_words(text):
    """Split text into lowercase words, without punctuation.

    Curly apostrophes become straight ones first, so "don’t" and "don't"
    count as the same word. A word is any run of letters and apostrophes,
    with apostrophes at either end removed, so a single-quoted 'word'
    counts as word (and a lone ' is not a word).
    Example: "Don’t DELVE—ok?" -> ["don't", "delve", "ok"]
    """
    tokens = re.findall(r"[a-z']+", text.lower().replace("\u2019", "'"))
    return [t.strip("'") for t in tokens if t.strip("'")]


def per_100(count, n_words):
    """Turn a raw count into a rate per 100 words (3 decimals).

    Example: 3 em dashes in 150 words -> 2.0
    """
    if n_words == 0:
        return ""
    
    return round(100 * count / n_words, 3)


def blocks(text):
    """Split text into paragraphs (pieces separated by a blank line).

    A single line break doesn't start a new paragraph, so a sign-off like
    "Thanks,\nAna" stays together. Empty pieces are dropped.
    """
    pieces = re.split(r"\n\s*\n", text.strip())
    return [b.strip() for b in pieces if b.strip()]


def lexical_diversity(words, window=25):
    """How varied the vocabulary is: MATTR (Covington & McFall, 2010).

    Slides a 25-word window along the text, takes the share of different
    words in each window, and averages them. Judging every text in
    same-size windows stops longer texts from looking less varied just
    because they are longer. Texts shorter than the window get a blank
    rather than a number measured a different way.
    """
    if len(words) < window:
        return ""
    shares = [len(set(words[i:i + window])) / window
              for i in range(len(words) - window + 1)]
    return round(statistics.mean(shares), 3)


# ==== Stripping ====
# AI responses often wrap the writing in framing that a human wouldn't
# include: a subject line, a story title, or a closing note to the user.
# Each function below removes one kind, working on a list of paragraphs
# (see blocks), and says whether it found one.


def remove_subject_line(paragraphs):
    """Remove a first line like "Subject: ..." or "**Subject:** ...".

    If the subject line shares its paragraph with other lines (e.g. the
    greeting on the next line), only the subject line is removed.
    Returns (paragraphs, found).
    """
    if not paragraphs or not SUBJECT.match(paragraphs[0]):
        return paragraphs, 0
    lines = paragraphs[0].split("\n")
    rest_of_first = "\n".join(lines[1:]).strip()
    if rest_of_first:
        return [rest_of_first] + paragraphs[1:], 1
    return paragraphs[1:], 1


def remove_title(paragraphs):
    """Remove a story title: a short (10 words or fewer), one-line first
    paragraph that doesn't end like a sentence, followed by more text.

    Lines ending in , : or ; don't count (human poems, log headings).
    Stories only: in emails it would catch "Hi team,". Returns
    (paragraphs, found).
    """
    if len(paragraphs) < 2:
        return paragraphs, 0
    first = paragraphs[0].strip("*#_ \t")    # drop markdown like **Title**
    n_words = len(first.split())
    is_short = 0 < n_words <= 10
    is_one_line = "\n" not in first
    ends_like_sentence = re.search(r"[.!?\u2026\"\u201d\u2019),:;]$", first)
    if is_short and is_one_line and not ends_like_sentence:
        return paragraphs[1:], 1
    return paragraphs, 0


def remove_closing_offer(paragraphs):
    """Remove a closing note to the user, such as "If you'd like, I can
    adjust the tone." (see OFFER).

    First looks for the last divider line (---): if the text after it is
    an offer, everything from the divider on is removed. Otherwise checks
    whether the last paragraph is an offer. Returns (paragraphs, found).
    """
    # Find the last divider, searching from the end
    last_divider = None
    for i in range(len(paragraphs) - 1, 0, -1):
        if DIVIDER.match(paragraphs[i]):
            last_divider = i
            break

    if last_divider is not None:
        after_divider = "\n\n".join(paragraphs[last_divider + 1:])
        if OFFER.search(after_divider):
            return paragraphs[:last_divider], 1

    if len(paragraphs) >= 2 and OFFER.search(paragraphs[-1]):
        return paragraphs[:-1], 1

    return paragraphs, 0


def strip_extras(text, category):
    """Remove the framing an assistant adds around its writing.

    Splits the text into paragraphs, then removes, in order:
    1. Subject line (any category)
    2. Title (stories only)
    3. Closing offer to the user
    and drops any divider (---) left hanging at the end.

    Returns the remaining text plus three flags (1 = found, 0 = not):
    has_subject, has_title, has_offer.
    """
    paragraphs = blocks(text)
    paragraphs, has_subject = remove_subject_line(paragraphs)
    has_title = 0
    if category == "story":
        paragraphs, has_title = remove_title(paragraphs)
    paragraphs, has_offer = remove_closing_offer(paragraphs)

    while paragraphs and DIVIDER.match(paragraphs[-1]):
        paragraphs = paragraphs[:-1]

    return "\n\n".join(paragraphs), has_subject, has_title, has_offer


# ==== Features ====
# Where one sentence ends and the next begins: after . ! ? or ..., plus any
# closing quotes or brackets, then a space. 'He left." She' splits after
# the closing quote, so the quote stays with its sentence.
SENTENCE_BREAK = re.compile(r"(?<=[.!?\u2026])[\"'\u201d\u2019)]*\s+")


def is_skipped_line(line):
    """True for lines that aren't prose: bullets, headers, table rows,
    dividers and all-bold heading lines. These are formatting, so they
    are not counted as sentences."""
    return bool(BULLET.match(line) or HEADER.match(line)
                or line.startswith("|") or DIVIDER.match(line)
                or BOLD_LINE.match(line))


def prose_sentences(text):
    """List the sentences in the ordinary prose of a text.

    Goes line by line and skips:
    - formatting lines (see is_skipped_line)
    - short lines (under 4 words) that don't end like a sentence, such
      as greetings and sign-offs: "Hi team,", "Best,", "[Your Name]"
    Each remaining line is split into sentences at SENTENCE_BREAK.
    Example: "Hi team,\nThe meeting moved. It's Friday now."
             -> ["The meeting moved.", "It's Friday now."]
    """
    sentences = []
    for line in text.splitlines():
        line = line.strip()
        if not line or is_skipped_line(line):
            continue
        is_short = len(get_words(line)) < 4
        if is_short and not END_PUNCT.search(line):
            continue
        for piece in SENTENCE_BREAK.split(line):
            if get_words(piece):           # ignore bits with no words
                sentences.append(piece)
    return sentences


def count_placeholders(text):
    """Count fill-in blanks like [Your Name] or [date].

    Bracketed Reddit notes and tags ([edit: ...], [WP]) don't count;
    match[1:-1] is the text inside the brackets."""
    return sum(1 for match in PLACEHOLDER.findall(text)
               if not NOT_PLACEHOLDER.match(match[1:-1]))


def count_dashes(text):
    """Count dashes used as punctuation, in any of three forms: em dash
    "—", double hyphen "--" (but not a "---" divider), and spaced en
    dash " – ".

    Spaced hyphens " - " are ignored: in the human Q&A they're mostly
    leftovers from how the source data was stored."""
    em_dashes = text.count("\u2014")
    double_hyphens = len(re.findall(r"(?<!-)--(?!-)", text))
    spaced_en_dashes = text.count(" \u2013 ")
    return em_dashes + double_hyphens + spaced_en_dashes


def curly_quote_share(text):
    """Share of quote marks and apostrophes that are curly, from 0
    (all straight) to 1 (all curly). Blank if the text has none.

    Example: one “” pair and one straight "'" -> 2 / 3 = 0.667"""
    curly = sum(text.count(c) for c in CURLY)
    straight = sum(text.count(c) for c in STRAIGHT)
    if curly + straight == 0:
        return ""
    return round(curly / (curly + straight), 3)


def extract(raw_text, category):
    """Measure one text and return its features as a dictionary.

    The framing (subject line, title, closing offer) is removed first
    (see strip_extras), and every measurement uses what's left.
    """
    text, has_subject, has_title, has_offer = strip_extras(raw_text, category)
    words = get_words(text)
    n_words = len(words)
    lines = text.splitlines()

    # Sentence lengths in words. A text with no prose sentences (e.g. all
    # bullet points) counts as one "sentence" the length of the whole text,
    # so the average below always has something to work with.
    lengths = [len(get_words(s)) for s in prose_sentences(text)]
    if not lengths:
        lengths = [n_words]

    # Raw counts (turned into rates per 100 words below)
    bullets = sum(1 for line in lines
                  if BULLET.match(line) and not DIVIDER.match(line))
    headers = sum(1 for line in lines if HEADER.match(line))
    bold = len(BOLD.findall(text))
    tables = sum(1 for line in lines if TABLE_RULE.match(line))
    juzek = sum(1 for w in words if w in JUZEK_WORDS)
    kobak = sum(1 for w in words if w in KOBAK_STYLE_WORDS)
    hedges = sum(1 for w in words if w in HEDGES)
    double_spaces = len(re.findall(r"[.!?]  (?=\S)", text))

    return {
        # Framing that was removed (1 = found, 0 = not)
        "has_subject_line": has_subject,
        "has_title": has_title,
        "has_postscript": has_offer,
        # Length and rhythm
        "n_words": n_words,
        "n_sentences": len(lengths),
        "sent_len_mean": round(statistics.mean(lengths), 2),
        "sent_len_sd": round(statistics.pstdev(lengths), 2),
        # Formatting (compare on stories only: human Q&A and email
        # references lost their line breaks in the source data)
        "bullets_per100": per_100(bullets, n_words),
        "headers_per100": per_100(headers, n_words),
        "bold_per100": per_100(bold, n_words),
        "tables": tables,                  # a raw count: tables are rare
        "placeholders_per100": per_100(count_placeholders(text), n_words),
        # Punctuation
        "emdash_per100": per_100(text.count("\u2014"), n_words),
        "dash_per100": per_100(count_dashes(text), n_words),
        # Vocabulary
        "juzek_words_per100": per_100(juzek, n_words),
        "kobak_style_per100": per_100(kobak, n_words),
        "hedges_per100": per_100(hedges, n_words),
        "lexical_diversity": lexical_diversity(words),
        # Typography: compare AI vs AI only (human references can't show it)
        "curly_quote_share": curly_quote_share(text),
        "double_space_per100": per_100(double_spaces, n_words),
    }


# ==== Loading ====
def load_texts():
    """One dict per text: who wrote it, for which prompt, and the text."""
    texts = []
    with open(PROMPTS, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            texts.append({"prompt_id": row["prompt_id"],
                          "category": row["category"],
                          "model": "human",
                          "gen": 0,
                          "text": row["human_reference"]})
    category = {t["prompt_id"]: t["category"] for t in texts}

    for path in sorted(RESPONSES.glob("*/*/gen_*.json")):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        prompt_id = path.parent.name
        texts.append({"prompt_id": prompt_id,
                      "category": category.get(prompt_id, ""),
                      "model": path.parent.parent.name,
                      "gen": int(path.stem.split("_")[1]),
                      "text": data["text"]})
    return texts


# ==== Main ====
def measure_all(texts):
    """Measure every text; return one row per text and the number of
    empty texts skipped.

    Each row: prompt_id, category, model, gen, then two flags, then the
    features from extract(). is_refusal marks a declined task; exclude
    marks rows to leave out of analysis (refusals and EXCLUDE_PROMPTS).
    Rows are flagged, never deleted.
    """
    rows = []
    skipped = 0
    for item in texts:
        if not get_words(item["text"]):
            skipped += 1
            continue
        is_refusal = 1 if REFUSAL.search(item["text"][:250]) else 0
        excluded_prompt = item["prompt_id"] in EXCLUDE_PROMPTS
        exclude = 1 if is_refusal or excluded_prompt else 0
        row = {"prompt_id": item["prompt_id"],
               "category": item["category"],
               "model": item["model"],
               "gen": item["gen"],
               "is_refusal": is_refusal,
               "exclude": exclude}
        row.update(extract(item["text"], item["category"]))
        rows.append(row)
    return rows, skipped


def write_csv(rows, path):
    """Write the rows to a CSV file, one column per dictionary key."""
    path.parent.mkdir(parents=True, exist_ok=True)   # make results/tables/
    # newline="" stops Windows from adding a blank line between rows
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    rows, skipped = measure_all(load_texts())
    write_csv(rows, OUTPUT)

    n_excluded = sum(row["exclude"] for row in rows)
    n_refusals = sum(row["is_refusal"] for row in rows)
    print(f"Wrote {len(rows)} rows to {OUTPUT}")
    print(f"  skipped (empty text): {skipped}")
    print(f"  marked exclude=1: {n_excluded} (refusals: {n_refusals})")


if __name__ == "__main__":
    main()