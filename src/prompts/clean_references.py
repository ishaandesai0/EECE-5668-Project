"""Clean leftover formatting artifacts in the human references. 
Prompts stay identical.
"""

import json
import re

PATH = "data/prompts/prompts.jsonl"

# Curly quote marks 
OPEN_DOUBLE = "\u201c"   # “
CLOSE_DOUBLE = "\u201d"  # ”
OPEN_SINGLE = "\u2018"   # ‘
APOSTROPHE = "\u2019"    # ’

def fix_quotes(text):
    text = text.replace(OPEN_DOUBLE + " ", OPEN_DOUBLE)
    text = text.replace(" " + CLOSE_DOUBLE, CLOSE_DOUBLE)
    text = text.replace(OPEN_SINGLE + " ", OPEN_SINGLE)
    # "It ’ s" -> "It’s"
    text = re.sub(" " + APOSTROPHE + r" ?(s|t|d|ll|re|ve|m)\b", APOSTROPHE + r"\1", text)
    # "‘sorry ’" -> "‘sorry’"
    text = text.replace(" " + APOSTROPHE, APOSTROPHE)
    return text


def fix_email(text):
    if "=20" not in text:
        return text
    text = text.replace("=01)", "-").replace("=01,", "'")
    text = text.replace("=20", "").replace("= ", "")
    return re.sub(" {2,}", " ", text)


rows = []
with open(PATH, encoding="utf-8") as f:
    for line in f:
        rows.append(json.loads(line))

changed = 0
for row in rows:
    old = row["human_reference"]
    if row["category"] == "email":
        row["human_reference"] = fix_email(old)
    else:
        row["human_reference"] = fix_quotes(old)
    if row["human_reference"] != old:
        row["human_words"] = len(row["human_reference"].split())
        changed += 1

with open(PATH, "w", encoding="utf-8") as f:
    for row in rows:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

print("Cleaned", changed, "references")