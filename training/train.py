"""Train the tiny story model on CPU (or GPU if available).

Every batch row starts at the beginning of an example (so positions always match
inference, which starts at <|user|>), and only story tokens + EOS are trained.

Usage: python train.py --steps 7000
"""
import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from model import GPT, Config

DATA = Path(__file__).parent / "data"
CKPT = Path(__file__).parent / "checkpoints"
EOS, USER, ASSISTANT = 0, 1, 2


class Loader:
    def __init__(self, split: str, ctx: int, seed: int):
        self.ids = np.fromfile(DATA / f"{split}.bin", dtype=np.uint16)
        self.mask = np.fromfile(DATA / f"{split}.mask", dtype=np.uint8)
        starts = np.fromfile(DATA / f"{split}.starts", dtype=np.uint32).astype(np.int64)
        lengths = np.diff(np.append(starts, len(self.ids)))
        keep = (lengths <= ctx) & (starts + ctx + 1 <= len(self.ids))
        self.starts = starts[keep]
        self.ctx = ctx
        self.rng = np.random.default_rng(seed)
        print(f"{split}: {len(self.starts):,} of {len(starts):,} examples fit in ctx={ctx}")

    def batch(self, bs: int, idx=None):
        if idx is None:
            idx = self.rng.integers(0, len(self.starts), bs)
        rows = self.starts[idx][:, None] + np.arange(self.ctx + 1)
        tok = torch.from_numpy(self.ids[rows].astype(np.int64))
        m = torch.from_numpy(self.mask[rows][:, 1:].astype(np.bool_))
        # ignore anything after the first EOS target (that's the next, unrelated example)
        after_eos = torch.cumsum((tok[:, 1:] == EOS).int(), dim=1) - (tok[:, 1:] == EOS).int()
        m &= after_eos == 0
        y = tok[:, 1:].masked_fill(~m, -100)
        return tok[:, :-1], y


@torch.no_grad()
def evaluate(model, loader, n_batches=20, bs=32):
    model.eval()
    losses = []
    for i in range(n_batches):
        idx = np.arange(i * bs, (i + 1) * bs) % len(loader.starts)
        x, y = loader.batch(bs, idx)
        losses.append(F.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=-100).item())
    model.train()
    return sum(losses) / len(losses)


@torch.no_grad()
def sample(model, tok, prompt, max_new=200, temperature=0.8, top_k=40):
    model.eval()
    ids = [USER, *tok.encode(prompt).ids, ASSISTANT]
    start = len(ids)
    while len(ids) < model.config.ctx:
        logits = model(torch.tensor([ids]))[0, -1] / temperature
        v, i = torch.topk(logits, top_k)
        nxt = i[torch.multinomial(F.softmax(v, -1), 1)].item()
        if nxt == EOS or len(ids) - start >= max_new:
            break
        ids.append(nxt)
    model.train()
    return tok.decode(ids[start:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=7000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--min_lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--d_model", type=int, default=192)
    ap.add_argument("--n_layers", type=int, default=6)
    ap.add_argument("--n_heads", type=int, default=6)
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(0)
    torch.set_num_threads(args.threads)
    CKPT.mkdir(exist_ok=True)
    tok = Tokenizer.from_file(str(DATA / "tokenizer.json"))
    cfg = Config(vocab_size=tok.get_vocab_size(), ctx=args.ctx, d_model=args.d_model,
                 n_layers=args.n_layers, n_heads=args.n_heads)
    model = GPT(cfg)
    print(f"{model.num_params() / 1e6:.2f}M parameters, config {cfg}")

    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95))
    step, best = 0, float("inf")
    if args.resume and (CKPT / "last.pt").exists():
        ck = torch.load(CKPT / "last.pt")
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        step, best = ck["step"], ck["best"]
        print(f"resumed at step {step}")

    fwd = torch.compile(model) if args.compile else model
    train, val = Loader("train", args.ctx, seed=step), Loader("val", args.ctx, seed=0)

    def lr_at(s):
        if s < args.warmup:
            return args.lr * (s + 1) / args.warmup
        p = (s - args.warmup) / max(1, args.steps - args.warmup)
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * min(p, 1.0)))

    t0, tokens = time.time(), 0
    while step < args.steps:
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        x, y = train.batch(args.bs)
        loss = F.cross_entropy(fwd(x).flatten(0, 1), y.flatten(), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        tokens += x.numel()

        if step % 50 == 0:
            dt = time.time() - t0
            print(f"step {step:5d} | loss {loss.item():.3f} | lr {lr_at(step):.2e} | "
                  f"{tokens / dt:,.0f} tok/s | {dt / 60:.1f} min", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            vl = evaluate(model, val)
            print(f"== step {step} val loss {vl:.3f}", flush=True)
            state = {"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                     "best": min(best, vl), "config": cfg.to_dict()}
            torch.save(state, CKPT / "last.pt")
            if vl < best:
                best = vl
                torch.save({"model": model.state_dict(), "config": cfg.to_dict(), "val_loss": vl,
                            "step": step}, CKPT / "best.pt")
            for p in ["Tell me a story about a dragon.", "Write a story using the words jump, ball and happy."]:
                print(f"  > {p}\n  {sample(model, tok, p)!r}", flush=True)


if __name__ == "__main__":
    main()
