"""Download TinyStoriesInstruct, turn each record into a (prompt, story) pair,
train a byte-level BPE tokenizer, and write packed token streams.

Each example is encoded as
    <|user|> prompt <|assistant|> story <|endoftext|>
and a parallel mask marks which *targets* count towards the loss (story + EOS only).

Usage: python prepare.py --stories 300000
"""
import argparse
import json
import random
import re
from pathlib import Path

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

OUT = Path(__file__).parent / "data"
SPECIALS = ["<|endoftext|>", "<|user|>", "<|assistant|>"]
EOS, USER, ASSISTANT = 0, 1, 2

FEATURES = {
    "Dialogue": "with dialogue",
    "BadEnding": "with a sad ending",
    "MoralValue": "with a moral",
    "Twist": "with a plot twist",
    "Foreshadowing": "with foreshadowing",
    "Conflict": "with a conflict",
}


METADATA = ("Summary:", "Words:", "Features:", "Random sentence:")


def records(split: str, limit: int):
    """Yield dicts with summary/words/features/story from the line-based dataset.

    Fields come in any order, and ~30% of records put metadata *after* the story,
    so a metadata line always ends the story section.
    """
    ds = load_dataset("roneneldan/TinyStoriesInstruct", split=split, streaming=True)
    rec, story_lines, in_story, n = {}, [], False, 0
    for row in ds:
        line = row["text"]
        if line.strip() == "<|endoftext|>":
            story = "\n".join(l.strip() for l in story_lines if l.strip())
            if story and rec.get("words"):
                rec["story"] = story
                yield rec
                n += 1
                if n >= limit:
                    return
            rec, story_lines, in_story = {}, [], False
        elif in_story and not line.startswith(METADATA):
            story_lines.append(line)
        elif line.startswith("Story:"):
            in_story = True
            story_lines.append(line[len("Story:"):])
        elif line.startswith("Summary:"):
            rec["summary"] = line[len("Summary:"):].strip()
        elif line.startswith("Words:"):
            rec["words"] = [w.strip() for w in line[len("Words:"):].split(",") if w.strip()]
        elif line.startswith("Features:"):
            rec["features"] = [f.strip() for f in line[len("Features:"):].split(",") if f.strip()]


def article(noun: str) -> str:
    return ("an " if noun[0].lower() in "aeiou" else "a ") + noun


def join_words(ws):
    return ws[0] if len(ws) == 1 else ", ".join(ws[:-1]) + " and " + ws[-1]


def make_prompt(r: dict, rng: random.Random) -> str:
    words = r["words"]  # TinyStories gives (verb, noun, adjective)
    noun = words[1] if len(words) > 1 else words[0]
    feats = [FEATURES[f] for f in r.get("features", []) if f in FEATURES]
    feat = rng.choice(feats) if feats else ""
    summary = r.get("summary", "")
    opener = rng.choice(["Tell me a story", "Write a story", "Can you tell me a story", "I want a story"])

    choice = rng.random()
    if choice < 0.25:
        p = f"{opener} about {article(noun)}"
        if feat and rng.random() < 0.4:
            p += f" {feat}"
    elif choice < 0.45:
        p = f"{opener} using the words {join_words(words)}"
    elif choice < 0.55 and feat:
        p = f"{opener} {feat}"
    elif choice < 0.85 and summary:
        s = summary.rstrip(".")
        p = rng.choice([
            f"{opener} where {s[0].lower() + s[1:]}",
            f"Write a story based on this summary: {s}",
            s,
        ])
    elif choice < 0.92:
        p = f"{opener} about {article(r['words'][2] + ' ' + noun) if len(words) > 2 else article(noun)}"
    else:
        p = rng.choice(["Tell me a story", "Write a story", "Tell me a bedtime story", "Story please"])

    if not p.endswith("?") and rng.random() < 0.6:
        p += "?" if p.startswith("Can you") else "."
    if rng.random() < 0.25:
        p = p.lower()
    return re.sub(r"\s+", " ", p).strip()


def train_tokenizer(texts, vocab_size: int) -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIALS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(texts, trainer)
    return tok


def encode_split(pairs, tok, path: Path):
    ids, mask = [], []
    for prompt, story in pairs:
        p = tok.encode(prompt).ids
        s = tok.encode(story).ids
        seq = [USER, *p, ASSISTANT, *s, EOS]
        # mask[i] == 1 means "predicting seq[i] is trained"; targets are seq shifted by one
        m = [0] * (len(p) + 2) + [1] * (len(s) + 1)
        ids.extend(seq)
        mask.extend(m)
    np.array(ids, dtype=np.uint16).tofile(path.with_suffix(".bin"))
    np.array(mask, dtype=np.uint8).tofile(path.with_suffix(".mask"))
    starts = np.flatnonzero(np.array(ids, dtype=np.uint16) == USER).astype(np.uint32)
    starts.tofile(path.with_suffix(".starts"))
    return len(ids), len(starts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stories", type=int, default=300_000)
    ap.add_argument("--val", type=int, default=3_000)
    ap.add_argument("--vocab", type=int, default=4096)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    rng = random.Random(1234)

    train = [(make_prompt(r, rng), r["story"]) for r in records("train", args.stories)]
    val = [(make_prompt(r, rng), r["story"]) for r in records("validation", args.val)]
    print(f"parsed {len(train)} train / {len(val)} val records")

    sample = train[: min(len(train), 100_000)]
    tok = train_tokenizer((t for pair in sample for t in pair), args.vocab)
    tok.save(str(OUT / "tokenizer.json"))

    for name, pairs in [("train", train), ("val", val)]:
        n_tok, n_ex = encode_split(pairs, tok, OUT / name)
        print(f"{name}: {n_tok:,} tokens, {n_ex:,} examples, {n_tok / n_ex:.0f} tokens/example")

    with open(OUT / "prompt_examples.json", "w") as f:
        json.dump([p for p, _ in train[:200]], f, indent=1)


if __name__ == "__main__":
    main()
