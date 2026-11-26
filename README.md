# miniCD

A small language-model training pipeline you can grow over time: download
data, build token shards, train, add more data and keep training without the
model forgetting what it already learned.

## How it works

1. **`prepare_data.py`** downloads TinyStories, cleans and de-duplicates it,
   trains a tokenizer (4096 tokens by default) and writes token shards.
2. **`train.py`** trains `model.py` on those shards. When you add new data and
   resume, each batch mixes 70% new shards with 30% old ones.
3. **`generate.py`** samples text from a checkpoint.

## Getting started

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch tokenizers matplotlib
```

```bash
# 1. Data (the first 100 MB of TinyStories; --max-mb 0 for all ~2 GB)
python prepare_data.py download
python prepare_data.py build
python prepare_data.py status

# 2. Train: a quick smoke test, then a real run
python train.py --preset tiny --steps 50
python train.py --preset tiny --steps 1200     # or: --tokens 5M
python train.py --preset tiny --steps 1200 --resume

# 3. Generate
python generate.py --prompt "Once upon a time" --n 3
python generate.py --interactive
```

Presets: `tiny` and `small`. Use `--device cuda` and `--compile` on a GPU.
Ctrl-C saves a checkpoint, so you can `--resume` later. Loss is logged to
`checkpoints/<preset>/log.csv` and plotted to `loss.png`
(`python train.py --plot-only --out checkpoints/tiny` redraws it).

Training data and checkpoints are not in the repo. `data/tokenizer.json` and
`data/manifest.json` are kept so you can see what was built.
