"""Build the v3 training data: everything in data_chat (v2), plus

  * DailyDialog (Li et al., 2017; CC BY-NC-SA 4.0): ~11k everyday conversations between two people.
    Each conversation is used twice, once from each speaker's side, since only one side is trained.
  * "I don't know" mid-conversation: a few turns of a TinyDialogues conversation followed by an
    out-of-scope question and a refusal. v2 only saw refusals as the first message, and in the browser
    it stopped refusing once a conversation was under way.

The v2 tokenizer is reused, so the data stays comparable with v2.

Usage: python prepare_v3.py   (needs data_chat/ from prepare_chat.py)
"""
import json
import random
import re
import shutil
import urllib.request
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from prepare_chat import dialogues, encode_conversation
from refusals import refusal_examples

HERE = Path(__file__).parent
SRC, OUT = HERE / "data_chat", HERE / "data_v3"
DD_DIR = HERE / "data" / "dailydialog"
DD_URL = ("https://huggingface.co/datasets/li2017dailydialog/daily_dialog/resolve/"
          "refs%2Fconvert%2Fparquet/default/{}/0000.parquet")
SOURCES = {"dialogue": 0, "story": 1, "refusal": 2, "dailydialog": 3}


def detok(text: str) -> str:
    """DailyDialog is stored pre-tokenized ("Say , Jim , how about it ?"); undo that."""
    t = " " + text.strip() + " "
    t = re.sub(r" ([,.?!;:%)])", r"\1", t)
    t = re.sub(r"([($]) ", r"\1", t)
    t = re.sub(r" ([’']) ?(s|t|re|ve|m|ll|d) ", r"'\2 ", t)  # "it ' s" -> "it's"
    t = re.sub(r" (n't) ", r"\1 ", t)
    t = t.replace("’", "'")
    return re.sub(r"\s+", " ", t).strip()


def dailydialog(split: str):
    from datasets import Dataset  # parquet reader

    DD_DIR.mkdir(parents=True, exist_ok=True)
    path = DD_DIR / f"{split}.parquet"
    if not path.exists():
        urllib.request.urlretrieve(DD_URL.format(split), path)
    for row in Dataset.from_parquet(str(path)):
        turns = [detok(t) for t in row["dialog"] if t.strip()]
        if len(turns) < 2:
            continue
        for first in ("user", "assistant"):  # both perspectives
            other = "assistant" if first == "user" else "user"
            convo = [(first if i % 2 == 0 else other, t) for i, t in enumerate(turns)]
            if convo[0][0] == "assistant":
                convo = convo[1:]  # conversations start with the visitor
            if len(convo) >= 2:
                yield convo


def refusals_in_conversation(n: int, rng: random.Random):
    """1-3 exchanges of a TinyDialogues conversation, then an out-of-scope question and a refusal."""
    convs = [t for t in dialogues("train") if t[0][0] == "user" and len(t) >= 2]
    out = []
    for qa in refusal_examples(n, rng):
        turns = rng.choice(convs)
        keep = 2 * rng.randint(1, min(3, len(turns) // 2))
        out.append(turns[:keep] + qa)
    return out


def append(split: str, convs, tok):
    old = {k: np.fromfile(SRC / f"{split}.{k}", dtype=t)
           for k, t in [("bin", np.uint16), ("mask", np.uint8), ("starts", np.uint32), ("source", np.uint8)]}
    ids, mask, starts, source, n = [], [], [], [], len(old["bin"])
    for src, turns in convs:
        i, m = encode_conversation(turns, tok)
        starts.append(n)
        source.append(src)
        ids.extend(i)
        mask.extend(m)
        n += len(i)
    np.concatenate([old["bin"], np.array(ids, dtype=np.uint16)]).tofile(OUT / f"{split}.bin")
    np.concatenate([old["mask"], np.array(mask, dtype=np.uint8)]).tofile(OUT / f"{split}.mask")
    np.concatenate([old["starts"], np.array(starts, dtype=np.uint32)]).tofile(OUT / f"{split}.starts")
    np.concatenate([old["source"], np.array(source, dtype=np.uint8)]).tofile(OUT / f"{split}.source")
    return n


def main():
    OUT.mkdir(exist_ok=True)
    shutil.copy(SRC / "tokenizer.json", OUT / "tokenizer.json")
    tok = Tokenizer.from_file(str(OUT / "tokenizer.json"))
    rng = random.Random(11)

    new = {"train": [], "val": []}
    for split, key in [("train", "train"), ("validation", "val")]:
        new[key] += [(SOURCES["dailydialog"], t) for t in dailydialog(split)]
    mid = refusals_in_conversation(8000, rng)
    new["val"] += [(SOURCES["refusal"], t) for t in mid[:200]]
    new["train"] += [(SOURCES["refusal"], t) for t in mid[200:]]
    print("example:", new["train"][0][1][:3])

    for split in ("train", "val"):
        rng.shuffle(new[split])
        print(f"{split}: {append(split, new[split], tok):,} tokens ({len(new[split]):,} new conversations)")
    (OUT / "sources.json").write_text(json.dumps(SOURCES))


if __name__ == "__main__":
    main()
