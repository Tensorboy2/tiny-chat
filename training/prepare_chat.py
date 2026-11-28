"""Build the v2 (conversational) training data.

Sources, all mapped to the same chat format:
  * TinyDialogues (Feng et al., 2024; MIT): child-directed conversations. The visitor plays the
    child (user), everyone else is the assistant.
  * TinyStoriesInstruct: "tell me a story about ..." -> story (reuses prepare.py).
  * Templated out-of-scope questions -> a polite "I don't know", plus a few identity answers.

Format:  <|user|> u1 <|assistant|> a1 <|user|> u2 <|assistant|> a2 ... <|endoftext|>
Loss is on assistant tokens plus the token that ends the turn (<|user|> or <|endoftext|>), so the
model learns when to stop talking.

Usage: python prepare_chat.py
"""
import argparse
import json
import random
import re
import urllib.request
from pathlib import Path

import numpy as np

from prepare import make_prompt, records, train_tokenizer
from refusals import identity_examples, refusal_examples

HERE = Path(__file__).parent
OUT = HERE / "data_chat"
TD_DIR = HERE / "data" / "tinydialogues"
TD_URL = "https://huggingface.co/datasets/styfeng/TinyDialogues/resolve/main/tinydialogue_{}_ordered.txt"
EOS, USER, ASSISTANT = 0, 1, 2

TURN = re.compile(r"^\*\*(?P<who>[^*]+)\*\*\s*(?:\([^)]*\))?\s*:\s*(?P<text>.*)$", re.S)


def clean(text: str) -> str:
    text = re.sub(r"^\([^)]*\)\s*", "", text.strip())  # leading stage direction
    if len(text) > 1 and text[0] == '"' and text[-1] == '"' and text.count('"') == 2:
        text = text[1:-1]
    return re.sub(r"\s+", " ", text).strip()


def dialogues(split: str):
    """Yield conversations as [(role, text), ...] with consecutive same-role turns merged."""
    path = TD_DIR / f"{split}.txt"
    if not path.exists():
        TD_DIR.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(TD_URL.format(split), path)
    for line in open(path, encoding="utf-8"):
        line = line.replace("<|endoftext|>", "").strip()
        if not line:
            continue
        turns = []
        for raw in line.split(" \\n\\n "):
            m = TURN.match(raw.strip())
            if not m:
                continue  # narration such as "---" or "(Later at home)"
            text = clean(m.group("text"))
            if not text:
                continue
            role = "user" if m.group("who").strip() == "Child" else "assistant"
            if turns and turns[-1][0] == role:
                turns[-1] = (role, turns[-1][1] + " " + text)
            else:
                turns.append((role, text))
        if sum(r == "user" for r, _ in turns) and sum(r == "assistant" for r, _ in turns):
            yield turns


def encode_conversation(turns, tok):
    """-> (ids, mask). mask[i] == 1 means predicting ids[i] is trained."""
    ids, mask, prev = [], [], None
    for role, text in turns:
        # Roles alternate, so a <|user|> marker after an assistant turn is what ends that turn:
        # train it. The <|assistant|> marker is inserted at inference time: don't.
        ids.append(USER if role == "user" else ASSISTANT)
        mask.append(1 if prev == "assistant" else 0)
        body = tok.encode(text).ids
        ids.extend(body)
        mask.extend([1 if role == "assistant" else 0] * len(body))
        prev = role
    ids.append(EOS)
    mask.append(1 if prev == "assistant" else 0)
    return ids, mask


def write(name, convs, tok):
    ids, mask, starts, source = [], [], [], []
    for src, turns in convs:
        i, m = encode_conversation(turns, tok)
        starts.append(len(ids))
        source.append(src)
        ids.extend(i)
        mask.extend(m)
    np.array(ids, dtype=np.uint16).tofile(OUT / f"{name}.bin")
    np.array(mask, dtype=np.uint8).tofile(OUT / f"{name}.mask")
    np.array(starts, dtype=np.uint32).tofile(OUT / f"{name}.starts")
    np.array(source, dtype=np.uint8).tofile(OUT / f"{name}.source")
    return len(ids)


SOURCES = {"dialogue": 0, "story": 1, "refusal": 2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stories", type=int, default=300_000)
    ap.add_argument("--refusals", type=int, default=12_000)
    ap.add_argument("--vocab", type=int, default=8192)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    rng = random.Random(7)

    data = {"train": [], "val": []}
    for split, key in [("train", "train"), ("val", "val")]:
        data[key] += [(SOURCES["dialogue"], t) for t in dialogues(split)]
    n_dialogue = len(data["train"])
    for split, key, n in [("train", "train", args.stories), ("validation", "val", 3000)]:
        data[key] += [(SOURCES["story"], [("user", make_prompt(r, rng)), ("assistant", r["story"])])
                      for r in records(split, n)]
    refusals = refusal_examples(args.refusals, rng) + identity_examples(rng)
    rng.shuffle(refusals)
    cut = len(refusals) // 50
    data["val"] += [(SOURCES["refusal"], t) for t in refusals[:cut]]
    data["train"] += [(SOURCES["refusal"], t) for t in refusals[cut:]]
    print(f"train: {n_dialogue:,} dialogues, {args.stories:,} stories, {len(refusals) - cut:,} refusal/identity")

    sample = [text for _, turns in rng.sample(data["train"], 150_000) for _, text in turns]
    tok = train_tokenizer(sample, args.vocab)
    tok.save(str(OUT / "tokenizer.json"))

    for name in ("train", "val"):
        rng.shuffle(data[name])
        print(f"{name}: {write(name, data[name], tok):,} tokens")
    (OUT / "sources.json").write_text(json.dumps(SOURCES))


if __name__ == "__main__":
    main()
