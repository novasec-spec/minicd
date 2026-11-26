#!/usr/bin/env python3
"""
train.py - training loop (file 3 of 4)

Reads the shards made by prepare.py and trains the model from model.py.

First run (quick smoke test, a few minutes on CPU):
    python train.py --preset tiny --steps 50
Real tiny run - set the length in STEPS or in TOKENS (--steps wins if both given):
    python train.py --preset tiny --steps 1200
    python train.py --preset tiny --tokens 5M
Continue later (same weights, optimizer, and data bookkeeping):
    python train.py --preset tiny --steps 1200 --resume

Watching the loss: a line prints every --log-every steps (raw loss, smoothed
loss, progress, speed, time left); validation loss prints every --eval-every
steps. Everything is also written to <out>/log.csv, and a chart is saved to
<out>/loss.png when the run ends (needs: pip install matplotlib). Re-draw it
any time without training:
    python train.py --plot-only --out checkpoints/tiny
After adding NEW data with prepare.py, just --resume again: batches are mixed
from the new shards (70%) and the shards the model already learned from (30%),
so it learns the new data without forgetting the old.

Ctrl-C is safe: it saves a checkpoint and you can --resume where you stopped.
On Kaggle/Colab use --max-hours 11 so a run stops cleanly before the session ends.
"""
import argparse
import contextlib
import csv
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from model import GPT, GPTConfig, PRESETS

# per-preset defaults: micro-batch, gradient-accumulation steps, peak LR, warmup steps
# (tokens per optimizer step = batch * accum * ctx; lower --batch-size if you run out of memory
#  and raise --accum by the same factor to keep the same effective batch)
DEFAULTS = {
    "tiny": dict(batch=16, accum=1, lr=1e-3, warmup=50),
    "small": dict(batch=16, accum=2, lr=8e-4, warmup=100),
    "100m": dict(batch=8, accum=32, lr=6e-4, warmup=200),
}


def parse_tokens(s):
    s = str(s).strip().lower()
    mult = {"k": 1e3, "m": 1e6, "b": 1e9}
    return int(float(s[:-1]) * mult[s[-1]]) if s[-1] in mult else int(float(s))


# ----------------------------------------------------------------------------
# data: random windows out of memory-mapped shards
# ----------------------------------------------------------------------------
class Sampler:
    """Draws random (x, y) windows from a list of shards; y is x shifted by one token."""

    def __init__(self, shard_dir, files, ctx, seed):
        self.ctx = ctx
        self.arrs = [np.memmap(shard_dir / f, dtype=np.uint16, mode="r") for f in files]
        usable = np.array([max(len(a) - ctx - 1, 0) for a in self.arrs], dtype=np.float64)
        if usable.sum() == 0:
            raise ValueError(f"not enough tokens for context length {ctx}")
        self.p = usable / usable.sum()  # shards chosen in proportion to their size
        self.rng = np.random.default_rng(seed)

    def batch(self, B):
        x = np.empty((B, self.ctx), dtype=np.int64)
        y = np.empty((B, self.ctx), dtype=np.int64)
        for r, si in enumerate(self.rng.choice(len(self.arrs), size=B, p=self.p)):
            a = self.arrs[si]
            i = int(self.rng.integers(0, len(a) - self.ctx - 1 + 1))
            x[r] = a[i : i + self.ctx]
            y[r] = a[i + 1 : i + 1 + self.ctx]
        return torch.from_numpy(x), torch.from_numpy(y)


class MixedData:
    """Mixes samples from 'new' shards and 'old' (already-learned) shards."""

    def __init__(self, shard_dir, new, old, new_frac, ctx, seed):
        self.new = Sampler(shard_dir, new, ctx, seed) if new else None
        self.old = Sampler(shard_dir, old, ctx, seed + 1) if old else None
        self.new_frac = new_frac
        self.rng = np.random.default_rng(seed + 2)

    def batch(self, B):
        if self.new and self.old:
            n_new = int(self.rng.binomial(B, self.new_frac))
        else:
            n_new = B if self.new else 0
        parts = []
        if n_new:
            parts.append(self.new.batch(n_new))
        if B - n_new:
            parts.append(self.old.batch(B - n_new))
        return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])


# ----------------------------------------------------------------------------
# checkpoints
# ----------------------------------------------------------------------------
def save_ckpt(path, raw_model, opt, cfg, state, run, seen):
    tmp = path.with_suffix(".tmp")
    torch.save(
        {"model": raw_model.state_dict(), "opt": opt.state_dict(), "config": asdict(cfg),
         "state": state, "run": run, "seen": seen},
        tmp,
    )
    os.replace(tmp, path)  # atomic: a crash never leaves a half-written checkpoint


def lr_at(step, run):
    if step < run["warmup"]:
        return run["lr"] * (step + 1) / run["warmup"]
    prog = min(1.0, (step - run["warmup"]) / max(1, run["total"] - run["warmup"]))
    return run["min_lr"] + 0.5 * (run["lr"] - run["min_lr"]) * (1 + math.cos(math.pi * prog))


@torch.no_grad()
def evaluate(model, shard_dir, val_files, ctx, B, batches, device, autocast):
    if not val_files:
        return float("nan")
    try:
        s = Sampler(shard_dir, val_files, ctx, seed=1234)  # same windows every time
    except ValueError:
        return float("nan")
    model.eval()
    total = 0.0
    for _ in range(batches):
        x, y = s.batch(B)
        with autocast():
            _, loss = model(x.to(device), y.to(device))
        total += loss.item()
    model.train()
    return total / batches


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def fmt_time(sec):
    sec = int(max(0, sec))
    if sec >= 3600:
        return f"{sec // 3600}h{(sec % 3600) // 60:02d}m"
    if sec >= 60:
        return f"{sec // 60}m{sec % 60:02d}s"
    return f"{sec}s"


def plot_log(out):
    """Draw <out>/log.csv as <out>/loss.png (train raw + smoothed, validation points)."""
    path = Path(out) / "log.csv"
    if not path.exists():
        print(f"No {path} yet - train first.")
        return
    steps, train, vsteps, vals = [], [], [], []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            try:
                steps.append(int(row["step"]))
                train.append(float(row["train_loss"]))
            except (ValueError, KeyError, TypeError):
                continue
            v = (row.get("val_loss") or "").strip().lower()
            if v and v != "nan":
                vsteps.append(steps[-1])
                vals.append(float(v))
    if not steps:
        print(f"{path} has no data yet.")
        return
    try:
        import matplotlib
        matplotlib.use("Agg")  # draw to a file, no window needed
        import matplotlib.pyplot as plt
    except ImportError:
        print(f"(pip install matplotlib to get a loss chart.) Latest train loss {train[-1]:.4f}"
              + (f", latest val loss {vals[-1]:.4f}" if vals else ""))
        return
    w = max(1, min(20, len(train) // 10))  # moving-average window: ~10% of the points, at most 20
    smooth = [sum(train[max(0, i - w + 1) : i + 1]) / len(train[max(0, i - w + 1) : i + 1]) for i in range(len(train))]
    plt.figure(figsize=(8, 4.5))
    plt.plot(steps, train, alpha=0.25, label="train (raw)")
    plt.plot(steps, smooth, label="train (smoothed)")
    if vals:
        plt.plot(vsteps, vals, "o-", label="validation")
    plt.xlabel("global step")
    plt.ylabel("loss")
    plt.title(f"Loss - latest train {train[-1]:.3f}" + (f", latest val {vals[-1]:.3f}" if vals else ""))
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    png = Path(out) / "loss.png"
    plt.savefig(png, dpi=130)
    plt.close()
    print(f"Loss chart saved to {png}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", default="tiny", choices=list(PRESETS))
    ap.add_argument("--data", default="data", help="folder made by prepare.py")
    ap.add_argument("--out", default=None, help="checkpoint folder (default checkpoints/<preset>)")
    ap.add_argument("--steps", type=int, default=None, help="number of optimizer steps to run in THIS run (overrides --tokens)")
    ap.add_argument("--tokens", default=None, help="alternative to --steps: tokens to train on in THIS run, e.g. 200k, 5M, 2B (default 5M)")
    ap.add_argument("--no-plot", action="store_true", help="do not draw loss.png at the end of a run")
    ap.add_argument("--plot-only", action="store_true", help="just redraw <out>/loss.png from log.csv and exit")
    ap.add_argument("--resume", action="store_true", help="continue from <out>/latest.pt")
    ap.add_argument("--new-run", action="store_true", help="with --resume: start a fresh LR schedule even if the last run was unfinished")
    ap.add_argument("--new-frac", type=float, default=0.7, help="share of each batch drawn from new shards when old ones exist")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--accum", type=int, default=None)
    ap.add_argument("--ctx", type=int, default=None, help="context length (only when starting a new model)")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--min-lr", type=float, default=None)
    ap.add_argument("--warmup", type=int, default=None)
    ap.add_argument("--eval-every", type=int, default=100, help="steps between validation checks")
    ap.add_argument("--eval-batches", type=int, default=20)
    ap.add_argument("--save-every", type=int, default=100, help="steps between checkpoints")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--max-hours", type=float, default=0, help="stop cleanly after this many hours (0 = no limit)")
    ap.add_argument("--device", default=None, help="cpu or cuda (default: cuda if available)")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0 = all)")
    ap.add_argument("--compile", action="store_true", help="torch.compile (GPU only, faster)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.plot_only:
        plot_log(args.out or f"checkpoints/{args.preset}")
        return

    data_dir = Path(args.data)
    shard_dir = data_dir / "shards"
    manifest = json.loads((data_dir / "manifest.json").read_text())
    vocab = manifest["tokenizer"]["vocab_size"]
    train_files = [s["file"] for s in manifest["shards"] if s["split"] == "train"]
    val_files = [s["file"] for s in manifest["shards"] if s["split"] == "val"]
    if not train_files:
        sys.exit("No training shards found. Run prepare.py build first.")

    out = Path(args.out or f"checkpoints/{args.preset}")
    out.mkdir(parents=True, exist_ok=True)
    latest = out / "latest.pt"
    if latest.exists() and not args.resume:
        sys.exit(f"{latest} already exists. Use --resume to continue it, or --out <other folder> for a new model.")

    # ---- device / precision ----
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    scaler = None
    if device.startswith("cuda"):
        amp_dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        autocast = lambda: torch.autocast("cuda", dtype=amp_dtype)
        if amp_dtype == torch.float16:  # fp16 needs loss scaling
            try:
                scaler = torch.amp.GradScaler("cuda")
            except (AttributeError, TypeError):
                scaler = torch.cuda.amp.GradScaler()
        precision = str(amp_dtype).replace("torch.", "")
    else:
        autocast = contextlib.nullcontext
        precision = "float32"
        torch.set_num_threads(args.threads or os.cpu_count() or 1)

    # ---- model (fresh, or restored) ----
    ckpt = None
    if args.resume and latest.exists():
        ckpt = torch.load(latest, map_location="cpu", weights_only=False)
        cfg = GPTConfig(**ckpt["config"])
        if cfg.vocab_size != vocab:
            sys.exit(f"Checkpoint vocab {cfg.vocab_size} != tokenizer vocab {vocab}. The tokenizer must stay frozen.")
        print(f"Resuming {latest} (global step {ckpt['state']['step']}, {ckpt['state']['tokens'] / 1e6:.1f}M tokens seen)")
    else:
        if args.resume:
            print("No checkpoint found - starting a fresh model.")
        cfg = GPTConfig(vocab_size=vocab, **PRESETS[args.preset])
        if args.ctx:
            cfg.ctx = args.ctx

    model = GPT(cfg)
    if ckpt:
        model.load_state_dict(ckpt["model"])
    model.to(device)
    raw_model = model
    if args.compile and device.startswith("cuda"):
        model = torch.compile(model)
    print(f"Model: {model_name(args.preset, cfg)} | {raw_model.num_params() / 1e6:.1f}M params | {device} ({precision})")

    d = DEFAULTS[args.preset]
    B = args.batch_size or d["batch"]
    A = args.accum or d["accum"]
    tokens_per_step = B * A * cfg.ctx

    decay = [p for p in raw_model.parameters() if p.dim() >= 2]
    no_decay = [p for p in raw_model.parameters() if p.dim() < 2]
    opt_kwargs = {"fused": True} if device.startswith("cuda") else {}
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
        lr=d["lr"], betas=(0.9, 0.95), **opt_kwargs,
    )
    if ckpt:
        opt.load_state_dict(ckpt["opt"])

    state = ckpt["state"] if ckpt else {"step": 0, "tokens": 0, "runs": 0}
    seen = list(ckpt["seen"]) if ckpt else []

    # ---- this run's settings: continue an unfinished run, or start a new one ----
    prev = ckpt["run"] if ckpt else None
    if prev and prev["step"] < prev["total"] and not args.new_run:
        run = prev
        print(f"Continuing unfinished run #{run['id']} at step {run['step']}/{run['total']}")
        if args.steps or args.tokens:
            print("  (--steps/--tokens ignored: finishing the saved run first. Add --new-run to start a fresh one instead.)")
    else:
        resumed = ckpt is not None
        lr = args.lr or (d["lr"] * 0.5 if resumed else d["lr"])  # gentler restart on resume
        warmup = args.warmup if args.warmup is not None else (max(10, d["warmup"] // 4) if resumed else d["warmup"])
        if args.steps:
            total = max(1, args.steps)
        else:
            total = max(1, parse_tokens(args.tokens or "5M") // tokens_per_step)
        seen_set = set(seen)
        run = {
            "id": state["runs"] + 1, "step": 0, "total": total, "lr": lr,
            "min_lr": args.min_lr if args.min_lr is not None else lr / 10, "warmup": min(warmup, max(1, total // 2)),
            "new_shards": [f for f in train_files if f not in seen_set],
            "old_shards": [f for f in train_files if f in seen_set],
        }
        state["runs"] = run["id"]
        print(f"Starting run #{run['id']}: {total} steps x {tokens_per_step:,} tokens = {total * tokens_per_step / 1e6:.1f}M tokens")
    print(f"Data: {len(run['new_shards'])} new shard(s), {len(run['old_shards'])} previously-seen shard(s), "
          f"{len(val_files)} validation shard(s)")

    data = MixedData(shard_dir, run["new_shards"], run["old_shards"], args.new_frac, cfg.ctx, args.seed + state["step"])
    log_path = out / "log.csv"
    if not log_path.exists():
        log_path.write_text("step,tokens,train_loss,val_loss,lr\n")

    # ---- training loop ----
    start = time.time()
    t_mark, tok_mark = start, 0
    loss_val = float("nan")
    ema = None  # smoothed training loss
    best_val = float("inf")
    stopped_early = False
    model.train()
    try:
        while run["step"] < run["total"]:
            lr = lr_at(run["step"], run)
            for g in opt.param_groups:
                g["lr"] = lr
            loss_val = 0.0
            for _ in range(A):
                x, y = data.batch(B)
                with autocast():
                    _, loss = model(x.to(device), y.to(device))
                loss = loss / A
                (scaler.scale(loss) if scaler else loss).backward()
                loss_val += loss.item()
            if scaler:
                scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
            if scaler:
                scaler.step(opt)
                scaler.update()
            else:
                opt.step()
            opt.zero_grad(set_to_none=True)

            run["step"] += 1
            state["step"] += 1
            state["tokens"] += tokens_per_step
            tok_mark += tokens_per_step

            ema = loss_val if ema is None else 0.9 * ema + 0.1 * loss_val
            do_log = run["step"] % args.log_every == 0 or run["step"] == run["total"]
            do_eval = run["step"] % args.eval_every == 0 or run["step"] == run["total"]

            if do_log:
                now = time.time()
                rate = tok_mark / max(1e-9, now - t_mark)
                eta = (run["total"] - run["step"]) * tokens_per_step / max(1e-9, rate)
                print(f"step {run['step']}/{run['total']} ({100 * run['step'] / run['total']:.0f}%) | "
                      f"loss {loss_val:.4f} | avg {ema:.4f} | lr {lr:.2e} | {rate:,.0f} tok/s | "
                      f"elapsed {fmt_time(now - start)} | eta {fmt_time(eta)}", flush=True)
                t_mark, tok_mark = now, 0

            val = None
            if do_eval:
                val = evaluate(raw_model, shard_dir, val_files, cfg.ctx, B, args.eval_batches, device, autocast)
                ppl = math.exp(val) if val == val and val < 50 else float("nan")
                best = ""
                if val == val and val < best_val:
                    best_val, best = val, "  (best so far)"
                print(f"  >> val loss {val:.4f} | perplexity {ppl:.1f}{best}", flush=True)
                t_mark, tok_mark = time.time(), 0  # keep eval time out of the tok/s figure

            if do_log or do_eval:  # one CSV row per printed line; val_loss is blank between evals
                with open(log_path, "a", newline="") as f:
                    csv.writer(f).writerow([state["step"], state["tokens"], f"{loss_val:.4f}",
                                            "" if val is None else f"{val:.4f}", f"{lr:.3e}"])

            if run["step"] % args.save_every == 0:
                save_ckpt(latest, raw_model, opt, cfg, state, run, seen)

            if args.max_hours and (time.time() - start) > args.max_hours * 3600 and run["step"] < run["total"]:
                print(f"Reached --max-hours {args.max_hours}; stopping cleanly.")
                stopped_early = True
                break
    except KeyboardInterrupt:
        print("\nInterrupted - saving checkpoint.")
        stopped_early = True

    # ---- wrap up ----
    if run["step"] >= run["total"]:
        seen = sorted(set(seen) | set(run["new_shards"]) | set(run["old_shards"]))
        save_ckpt(latest, raw_model, opt, cfg, state, run, seen)
        final = out / f"v{run['id']:03d}.pt"  # weights-only snapshot for this run
        torch.save({"model": raw_model.state_dict(), "config": asdict(cfg), "state": state}, final)
        print(f"Run #{run['id']} finished. Saved {latest} and {final}")
        print(f"Try it:  python generate.py --ckpt {final} --prompt \"Once upon a time\"")
    else:
        save_ckpt(latest, raw_model, opt, cfg, state, run, seen)
        print(f"Saved {latest} at step {run['step']}/{run['total']}. Continue with:  "
              f"python train.py --preset {args.preset} --out {out} --resume")
    if not args.no_plot:
        plot_log(out)


def model_name(preset, cfg):
    return f"{preset} (layers {cfg.n_layer}, d_model {cfg.d_model}, heads {cfg.n_head}, ctx {cfg.ctx}, vocab {cfg.vocab_size})"


if __name__ == "__main__":
    main()
