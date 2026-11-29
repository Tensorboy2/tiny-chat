"""Train the tiny model on CPU (or GPU if available).

Two learning-rate schedules:
  cosine  fixed-length run that decays to min_lr at --steps (used for v1)
  wsd     warmup-stable-decay: warm up, then hold the learning rate constant for as long as you
          like ("the gym"). Ship a model with --release N, which branches off the latest
          checkpoint, decays the learning rate over N steps and saves release.pt without
          touching the main run.

Examples
  v1:       python train.py --steps 7000 --compile
  v2 gym:   python train.py --data data_chat --ckpt checkpoints_chat --schedule wsd --steps 0 \
                --d_model 256 --n_layers 8 --n_heads 8 --ctx 512 --threads 12 --nice 10 --compile --resume
  release:  python train.py --data data_chat --ckpt checkpoints_chat --schedule wsd --release 400 ... (same model args)
  v3:       ./gym.sh start (mixture of experts, data_v3 from prepare_v3.py; see gym.sh)
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from model import GPT, Config

HERE = Path(__file__).parent
EOS, USER, ASSISTANT = 0, 1, 2

SAMPLE_PROMPTS = {
    "story": ["Tell me a story about a dragon.", "Write a story using the words jump, ball and happy."],
    "chat": ["Tell me a story about a dragon.", "Hi! I got a new puppy today!",
             "Why is the sky blue?", "What is the capital of France?"],
}


class Loader:
    """Samples training windows of ctx + 1 tokens.

    Story data (no .source file): windows start at the beginning of an example, and examples
    longer than ctx are skipped, so the model always sees the whole request.
    Chat data: windows start at a conversation start or at any user turn, and each row's source
    (dialogue / story / refusal) is drawn according to `mix`.
    """

    def __init__(self, data_dir: Path, split: str, ctx: int, seed: int, mix: dict | None = None):
        self.ids = np.fromfile(data_dir / f"{split}.bin", dtype=np.uint16)
        self.mask = np.fromfile(data_dir / f"{split}.mask", dtype=np.uint8)
        conv = np.fromfile(data_dir / f"{split}.starts", dtype=np.uint32).astype(np.int64)
        self.ctx = ctx
        self.rng = np.random.default_rng(seed)
        fits = conv + ctx + 1 <= len(self.ids)

        source_file = data_dir / f"{split}.source"
        if not source_file.exists():
            lengths = np.diff(np.append(conv, len(self.ids)))
            self.groups = {"all": conv[fits & (lengths <= ctx)]}
        else:
            sources = json.loads((data_dir / "sources.json").read_text())
            conv_src = np.fromfile(source_file, dtype=np.uint8)
            cand = np.union1d(conv, np.flatnonzero(self.ids == USER))
            cand = cand[cand + ctx + 1 <= len(self.ids)]
            cand_src = conv_src[np.searchsorted(conv, cand, side="right") - 1]
            self.groups = {name: cand[cand_src == i] for name, i in sources.items()}

        self.names = [n for n in self.groups if len(self.groups[n])]
        w = np.array([(mix or {}).get(n, 1.0) for n in self.names], dtype=np.float64)
        self.weights = w / w.sum()
        sizes = ", ".join(f"{n}: {len(self.groups[n]):,}" for n in self.names)
        print(f"{split} windows ({sizes})")

    def batch(self, bs: int, group: str | None = None, idx=None):
        if group is not None:
            starts = self.groups[group][idx]
        else:
            which = self.rng.choice(len(self.names), size=bs, p=self.weights)
            starts = np.array([self.rng.choice(self.groups[self.names[g]]) for g in which])
        rows = starts[:, None] + np.arange(self.ctx + 1)
        tok = torch.from_numpy(self.ids[rows].astype(np.int64))
        m = torch.from_numpy(self.mask[rows][:, 1:].astype(np.bool_))
        # ignore anything after the first EOS target (that's the next, unrelated example)
        is_eos = (tok[:, 1:] == EOS).int()
        m &= (torch.cumsum(is_eos, dim=1) - is_eos) == 0
        return tok[:, :-1], tok[:, 1:].masked_fill(~m, -100)


@torch.no_grad()
def evaluate(model, loader: Loader, n_batches=20, bs=32):
    """Validation loss per source on a fixed set of windows, plus their mix-weighted mean."""
    model.eval()
    out = {}
    for name in loader.names:
        n = len(loader.groups[name])
        losses = []
        for i in range(min(n_batches, math.ceil(n / bs))):
            x, y = loader.batch(bs, name, np.arange(i * bs, (i + 1) * bs) % n)
            losses.append(F.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=-100).item())
        out[name] = sum(losses) / len(losses)
    out["mean"] = float(sum(w * out[n] for n, w in zip(loader.names, loader.weights)))
    model.train()
    return out


@torch.no_grad()
def sample(model, tok, prompt, max_new=200, temperature=0.8, top_k=40):
    model.eval()
    ids = [USER, *tok.encode(prompt).ids, ASSISTANT]
    start = len(ids)
    while len(ids) < model.config.ctx and len(ids) - start < max_new:
        logits = model(torch.tensor([ids]))[0, -1] / temperature
        v, i = torch.topk(logits, top_k)
        nxt = i[torch.multinomial(F.softmax(v, -1), 1)].item()
        if nxt in (EOS, USER):
            break
        ids.append(nxt)
    model.train()
    return tok.decode(ids[start:])


def save(obj, path: Path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)  # atomic, so a killed run never leaves a corrupt checkpoint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--ckpt", default="checkpoints")
    ap.add_argument("--mix", default="dialogue=0.5,story=0.45,refusal=0.05",
                    help="sampling weights per source (chat data only)")
    ap.add_argument("--schedule", choices=["cosine", "wsd"], default="cosine")
    ap.add_argument("--steps", type=int, default=7000, help="0 = run until stopped (wsd only)")
    ap.add_argument("--release", type=int, default=0, help="wsd: decay for N steps from last.pt, save release.pt")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--min_lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--d_model", type=int, default=192)
    ap.add_argument("--n_layers", type=int, default=6)
    ap.add_argument("--n_heads", type=int, default=6)
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--n_experts", type=int, default=0, help="v3: mixture of experts in every MLP (0 = dense)")
    ap.add_argument("--aux", type=float, default=0.01, help="load-balancing loss weight (MoE only)")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--nice", type=int, default=0, help="lower CPU priority so the machine stays usable")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if args.schedule == "cosine" and (args.steps == 0 or args.release):
        ap.error("--steps 0 and --release need --schedule wsd")

    if args.nice:
        os.nice(args.nice)
    torch.manual_seed(0)
    torch.set_num_threads(args.threads)
    data_dir, ckpt_dir = HERE / args.data, HERE / args.ckpt
    ckpt_dir.mkdir(exist_ok=True)
    tok = Tokenizer.from_file(str(data_dir / "tokenizer.json"))
    cfg = Config(vocab_size=tok.get_vocab_size(), ctx=args.ctx, d_model=args.d_model,
                 n_layers=args.n_layers, n_heads=args.n_heads, n_experts=args.n_experts)
    model = GPT(cfg)
    print(f"{model.num_params() / 1e6:.2f}M parameters ({model.active_params() / 1e6:.2f}M per token), config {cfg}")

    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95))
    step, best = 0, float("inf")
    if (args.resume or args.release) and (ckpt_dir / "last.pt").exists():
        ck = torch.load(ckpt_dir / "last.pt")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step, best = ck["step"], ck["best"]
        print(f"resumed at step {step}")
    elif args.release:
        ap.error(f"--release needs {ckpt_dir / 'last.pt'}")

    mix = dict((k, float(v)) for k, v in (kv.split("=") for kv in args.mix.split(",")))
    fwd = torch.compile(model) if args.compile else model
    train = Loader(data_dir, "train", args.ctx, seed=step, mix=mix)
    val = Loader(data_dir, "val", args.ctx, seed=0, mix=mix)
    prompts = SAMPLE_PROMPTS["chat" if "dialogue" in train.names else "story"]

    release_start = step
    end = step + args.release if args.release else (args.steps or math.inf)

    def lr_at(s):
        if s < args.warmup:
            return args.lr * (s + 1) / args.warmup
        if args.release:  # linear cool-down from the constant rate
            return args.lr + (args.min_lr - args.lr) * (s - release_start) / args.release
        if args.schedule == "wsd":
            return args.lr
        p = (s - args.warmup) / max(1, args.steps - args.warmup)
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * min(p, 1.0)))

    metrics = open(ckpt_dir / "metrics.jsonl", "a")
    t0, tokens = time.time(), 0
    while step < end:
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        x, y = train.batch(args.bs)
        logits, aux = fwd(x, return_aux=True)
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        (loss + args.aux * aux).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        tokens += x.numel()

        if step % 50 == 0:
            dt = time.time() - t0
            moe = f" | balance {aux.item():.3f}" if cfg.n_experts else ""
            print(f"step {step:6d} | loss {loss.item():.3f}{moe} | lr {lr_at(step):.2e} | "
                  f"{tokens / dt:,.0f} tok/s | {dt / 60:.1f} min", flush=True)

        if step % args.eval_every == 0 or step == end:
            vl = evaluate(model, val)
            print(f"== step {step} val " + " ".join(f"{k} {v:.3f}" for k, v in vl.items()), flush=True)
            if not args.release:
                metrics.write(json.dumps({"step": step, "train": loss.item(), "lr": lr_at(step),
                                          "val": vl, "time": time.time()}) + "\n")
                metrics.flush()
                save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                      "best": min(best, vl["mean"]), "config": cfg.to_dict()}, ckpt_dir / "last.pt")
                if vl["mean"] < best:
                    best = vl["mean"]
                    save({"model": model.state_dict(), "config": cfg.to_dict(), "val_loss": vl["mean"],
                          "val": vl, "step": step}, ckpt_dir / "best.pt")
            for p in prompts:
                print(f"  > {p}\n  {sample(model, tok, p)!r}", flush=True)

    if args.release:
        save({"model": model.state_dict(), "config": cfg.to_dict(), "val_loss": vl["mean"], "val": vl,
              "step": step, "branched_from": release_start}, ckpt_dir / "release.pt")
        print(f"saved release from step {release_start} (+{args.release} cool-down steps)")


if __name__ == "__main__":
    main()
