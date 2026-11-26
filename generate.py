#!/usr/bin/env python3
"""
generate.py - sample text from a trained model (file 4 of 4)

    python generate.py --ckpt checkpoints/tiny/latest.pt --prompt "Once upon a time"
    python generate.py --ckpt checkpoints/tiny/v001.pt --n 3 --max-new 200
    python generate.py --ckpt checkpoints/tiny/latest.pt --interactive

Runs fine on a CPU. Works with both latest.pt and the vNNN.pt snapshots.
Lower --temperature (0.5-0.7) for safer text, raise it (1.0+) for wilder text.
"""
import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

from model import GPT, GPTConfig

EOS = "<|endoftext|>"


def load_model(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = GPT(GPTConfig(**ck["config"]))
    model.load_state_dict(ck["model"])
    state = ck.get("state", {})
    print(f"Loaded {path}  ({model.num_params() / 1e6:.1f}M params, "
          f"{state.get('tokens', 0) / 1e6:.1f}M tokens trained)")
    return model.to(device).eval()


def complete(model, tok, prompt, args, device):
    eos = tok.token_to_id(EOS)
    ids = [eos] + (tok.encode(prompt).ids if prompt else [])  # documents start after EOS in training
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(idx, args.max_new, args.temperature, args.top_k, args.top_p, eos_id=eos)
    return tok.decode(out[0].tolist()[1:], skip_special_tokens=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="checkpoints/tiny/latest.pt")
    ap.add_argument("--tokenizer", default="data/tokenizer.json")
    ap.add_argument("--prompt", default="")
    ap.add_argument("--max-new", type=int, default=200, help="max tokens to generate")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--n", type=int, default=1, help="how many samples")
    ap.add_argument("--interactive", action="store_true", help="type prompts one after another")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)
    tok = Tokenizer.from_file(str(Path(args.tokenizer)))
    model = load_model(args.ckpt, args.device)

    if args.interactive:
        print("Type a prompt and press Enter (empty line to quit).")
        while True:
            prompt = input("\n> ").strip()
            if not prompt:
                break
            print(complete(model, tok, prompt, args, args.device))
        return

    for i in range(args.n):
        if args.n > 1:
            print(f"\n--- sample {i + 1} ---")
        print(complete(model, tok, args.prompt, args, args.device))


if __name__ == "__main__":
    main()
