"""Export a checkpoint for the browser.

Writes to ../public/model/ (or --out):
  weights.bin     all tensors as little-endian float16, concatenated
  manifest.json   config + {name: [offset, shape]} (offset in float16 elements)
  tokenizer.json  {vocab: [token strings by id], merges: [[a, b], ...], specials}
and to ../test/fixtures.json (fixtures-<out name>.json for other outputs): tokenizer + logits reference
values for the JS parity test.

Usage: python export.py [--ckpt checkpoints/best.pt] [--data data] [--out public/model]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from model import GPT, Config

HERE = Path(__file__).parent
TEST = HERE.parent / "test"
USER, ASSISTANT = 1, 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(HERE / "checkpoints" / "best.pt"))
    ap.add_argument("--data", default="data", help="directory (under training/) holding tokenizer.json")
    ap.add_argument("--out", default=str(HERE.parent / "public" / "model"))
    args = ap.parse_args()
    OUT = Path(args.out)
    ckpt = torch.load(args.ckpt)
    cfg = Config(**ckpt["config"])
    model = GPT(cfg)
    model.load_state_dict(ckpt["model"])
    model.eval()
    OUT.mkdir(parents=True, exist_ok=True)
    FIXTURES = TEST / ("fixtures.json" if OUT.name == "model" else f"fixtures-{OUT.name}.json")
    TEST.mkdir(exist_ok=True)

    # Round weights to fp16 *in the model too*, so the fixtures match what the browser sees.
    tensors, offset, chunks = {}, 0, []
    with torch.no_grad():
        for name, p in model.state_dict().items():
            half = p.to(torch.float16)
            p.copy_(half.to(torch.float32))
            arr = half.numpy().astype("<f2").ravel()
            tensors[name] = [offset, list(p.shape)]
            offset += arr.size
            chunks.append(arr)
    np.concatenate(chunks).tofile(OUT / "weights.bin")
    manifest = {"config": cfg.to_dict(), "tensors": tensors,
                "val_loss": ckpt.get("val_loss"), "step": ckpt.get("step")}
    (OUT / "manifest.json").write_text(json.dumps(manifest))

    tok_json = json.loads((HERE / args.data / "tokenizer.json").read_text())
    vocab = tok_json["model"]["vocab"]
    by_id = [None] * len(vocab)
    for t, i in vocab.items():
        by_id[i] = t
    merges = [m.split(" ") if isinstance(m, str) else m for m in tok_json["model"]["merges"]]
    specials = {t["content"]: t["id"] for t in tok_json["added_tokens"]}
    (OUT / "tokenizer.json").write_text(json.dumps({"vocab": by_id, "merges": merges, "specials": specials},
                                                   ensure_ascii=False, separators=(",", ":")))

    tok = Tokenizer.from_file(str(HERE / args.data / "tokenizer.json"))
    texts = ["Tell me a story about a dragon.", "Once upon a time, Lily's dog \"Max\" ran 123 miles!!",
             "  spaces   and\nnewlines\n\n", "Ünïcödé café — naïve 😀 emoji", "it's they're we've I'm you'll he'd"]
    tok_cases = [{"text": t, "ids": tok.encode(t).ids} for t in texts]

    logit_cases = []
    with torch.no_grad():
        for prompt in ["Tell me a story about a cat.", "Write a story with dialogue."]:
            ids = [USER, *tok.encode(prompt).ids, ASSISTANT]
            ids += tok.encode("Once upon a time").ids
            logits = model(torch.tensor([ids]))[0]
            logit_cases.append({"ids": ids, "last_logits": logits[-1].tolist(),
                                "first_logits": logits[0].tolist()})
    FIXTURES.write_text(json.dumps({"tokenizer": tok_cases, "logits": logit_cases}))

    size = (OUT / "weights.bin").stat().st_size / 1e6
    print(f"exported step {ckpt.get('step')} (val loss {ckpt.get('val_loss')}) -> {size:.1f} MB")


if __name__ == "__main__":
    main()
