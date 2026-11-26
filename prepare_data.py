#!/usr/bin/env python3
"""
prepare.py - the data pipeline (file 1 of 4)

    raw text  ->  clean  ->  dedupe  ->  tokenizer (trained once, then frozen)
              ->  tokenize  ->  binary shards  ->  manifest

Commands
    python prepare.py download --max-mb 100   # fetch the first N MB of TinyStories
    python prepare.py build                   # process everything NEW in data/raw/
    python prepare.py status                  # show what has been processed so far

Accumulating data: drop any new .txt / .jsonl file into data/raw/ and run
`build` again. Files already processed are skipped, and documents already seen
(even inside a different file) are dropped by the dedupe store, so nothing is
ever trained on twice. New data becomes NEW shards; old shards are untouched.

Install:  pip install numpy tokenizers
"""
import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
import time
import unicodedata
import urllib.request
import zlib
from collections import Counter
from pathlib import Path

import numpy as np

DATA = Path("data")
RAW, CLEAN, SHARDS = DATA / "raw", DATA / "clean", DATA / "shards"
TOKENIZER_PATH = DATA / "tokenizer.json"
MANIFEST_PATH = DATA / "manifest.json"
HASH_DB = DATA / "state.db"
EOS = "<|endoftext|>"  # document separator, token id 0
VAL_PERCENT = 1  # ~1% of documents go to the validation split (decided by text hash)

TINYSTORIES_URL = (
    "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
    "TinyStoriesV2-GPT4-train.txt"
)


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def log(msg):
    print(msg, flush=True)


def file_id(path):
    """Cheap, stable id for a raw file: size + first 4MB + last 4MB."""
    h = hashlib.blake2b(digest_size=8)
    size = path.stat().st_size
    h.update(str(size).encode())
    with open(path, "rb") as f:
        h.update(f.read(4 << 20))
        if size > (8 << 20):
            f.seek(-(4 << 20), 2)
            h.update(f.read(4 << 20))
    return h.hexdigest()


def load_manifest():
    if MANIFEST_PATH.exists():
        return json.loads(MANIFEST_PATH.read_text())
    return {"version": 1, "tokenizer": None, "tokenized": [], "shards": []}


def save_manifest(m):
    tmp = MANIFEST_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(m, indent=2))
    os.replace(tmp, MANIFEST_PATH)  # atomic: never leaves a half-written manifest


def open_db():
    conn = sqlite3.connect(HASH_DB)
    conn.execute("CREATE TABLE IF NOT EXISTS seen (h BLOB PRIMARY KEY) WITHOUT ROWID")
    conn.execute(
        "CREATE TABLE IF NOT EXISTS sources "
        "(src_id TEXT PRIMARY KEY, name TEXT, stats TEXT, added REAL)"
    )
    conn.commit()
    return conn


# ----------------------------------------------------------------------------
# download
# ----------------------------------------------------------------------------
def cmd_download(args):
    RAW.mkdir(parents=True, exist_ok=True)
    max_bytes = args.max_mb * 1024 * 1024 if args.max_mb > 0 else None
    label = f"{args.max_mb}mb" if args.max_mb > 0 else "full"
    dest = RAW / f"tinystories_train_{label}.txt"
    log(f"Downloading TinyStories -> {dest}")
    req = urllib.request.Request(TINYSTORIES_URL, headers={"User-Agent": "Mozilla/5.0"})
    got, truncated = 0, False
    with urllib.request.urlopen(req) as r, open(dest, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            if max_bytes is not None and got + len(chunk) >= max_bytes:
                chunk = chunk[: max_bytes - got]
                f.write(chunk)
                got += len(chunk)
                truncated = True
                break
            f.write(chunk)
            got += len(chunk)
            print(f"\r  {got / 1e6:,.0f} MB", end="", flush=True)
    print()
    if truncated:  # cut the file right after the last complete story
        with open(dest, "r+b") as f:
            f.seek(0, 2)
            size = f.tell()
            back = min(size, 1 << 20)
            f.seek(size - back)
            i = f.read(back).rfind(EOS.encode())
            if i >= 0:
                f.truncate(size - back + i + len(EOS))
    log(f"Done: {dest.stat().st_size / 1e6:,.1f} MB. Now run: python prepare.py build")


# ----------------------------------------------------------------------------
# stage 1: read raw documents (streaming, so 8GB of RAM is plenty)
# ----------------------------------------------------------------------------
def iter_raw_docs(path):
    if path.suffix == ".jsonl":  # one JSON object per line with a "text" field
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    text = json.loads(line).get("text")
                except Exception:
                    continue
                if isinstance(text, str):
                    yield text
        return

    # .txt: documents are separated by <|endoftext|>. A file without that
    # marker is cut into ~1M-character chunks at paragraph breaks instead.
    buf, size = [], 0
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if EOS in line:
                parts = line.split(EOS)
                buf.append(parts[0])
                yield "".join(buf)
                for mid in parts[1:-1]:
                    yield mid
                buf, size = [parts[-1]], len(parts[-1])
            else:
                buf.append(line)
                size += len(line)
                if (size >= 1_000_000 and not line.strip()) or size >= 2_000_000:
                    yield "".join(buf)
                    buf, size = [], 0
    if buf:
        yield "".join(buf)


# ----------------------------------------------------------------------------
# stage 2: clean + quality filter
# ----------------------------------------------------------------------------
CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ufffd\u200b\ufeff]")
TRAIL_RE = re.compile(r"[ \t]+\n")
BLANKS_RE = re.compile(r"\n{3,}")
ALPHA_RE = re.compile(r"[^\W\d_]")


def clean_text(t):
    t = unicodedata.normalize("NFC", t)
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    t = CTRL_RE.sub("", t)  # control chars, replacement char, zero-width junk
    t = TRAIL_RE.sub("\n", t)
    t = BLANKS_RE.sub("\n\n", t)
    return t.strip()


def quality_reject(t, min_chars, max_chars):
    """Return a reason string if the document should be dropped, else None."""
    n = len(t)
    if n < min_chars:
        return "too_short"
    if n > max_chars:
        return "too_long"
    sample = t[:5000]
    if len(ALPHA_RE.findall(sample)) / len(sample) < 0.4:
        return "mostly_symbols"
    lines = [ln for ln in t.split("\n") if ln.strip()]
    if len(lines) >= 6 and len(set(lines)) / len(lines) < 0.3:
        return "repetitive"
    return None


def doc_hash(t):
    norm = " ".join(t.lower().split())  # ignore case / spacing differences
    return hashlib.blake2b(norm.encode("utf-8"), digest_size=8).digest()


def clean_source(path, src_id, conn, args):
    """clean + dedupe one raw file -> data/clean/<src_id>.jsonl"""
    CLEAN.mkdir(parents=True, exist_ok=True)
    out_path = CLEAN / f"{src_id}.jsonl"
    tmp = out_path.with_suffix(".tmp")
    stats = Counter()
    t0 = time.time()
    with open(tmp, "w", encoding="utf-8") as out:
        for raw in iter_raw_docs(path):
            stats["docs_in"] += 1
            t = clean_text(raw)
            why = quality_reject(t, args.min_chars, args.max_chars)
            if why:
                stats[why] += 1
                continue
            # INSERT OR IGNORE: rowcount is 0 when this exact text was seen before
            if conn.execute("INSERT OR IGNORE INTO seen VALUES (?)", (doc_hash(t),)).rowcount == 0:
                stats["duplicate"] += 1
                continue
            out.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
            stats["docs_kept"] += 1
            if stats["docs_in"] % 100_000 == 0:
                print(f"\r  {stats['docs_in']:,} docs read, {stats['docs_kept']:,} kept", end="", flush=True)
    print()
    os.replace(tmp, out_path)
    # hashes + source record are committed together, so a crash can never
    # leave hashes behind without the source being recorded
    conn.execute(
        "INSERT INTO sources VALUES (?,?,?,?)",
        (src_id, path.name, json.dumps(dict(stats)), time.time()),
    )
    conn.commit()
    dropped = {k: v for k, v in stats.items() if k not in ("docs_in", "docs_kept")}
    log(f"  kept {stats['docs_kept']:,} / {stats['docs_in']:,} docs in {time.time() - t0:.0f}s; dropped: {dropped or 'none'}")


def iter_clean_docs(src_id):
    with open(CLEAN / f"{src_id}.jsonl", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)["text"]


# ----------------------------------------------------------------------------
# stage 3: tokenizer (trained ONCE, then frozen forever)
# ----------------------------------------------------------------------------
def train_tokenizer(src_ids, vocab_size, sample_mb):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    if vocab_size > 65535:
        sys.exit("vocab-size must be <= 65535 (tokens are stored as uint16)")
    budget = sample_mb * 1024 * 1024 // max(1, len(src_ids))  # bytes per source

    def texts():
        for sid in src_ids:
            used = 0
            for t in iter_clean_docs(sid):
                yield t
                used += len(t)
                if used >= budget:
                    break

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=[EOS],  # gets id 0
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    log(f"Training BPE tokenizer (vocab {vocab_size}) on ~{sample_mb} MB of cleaned text ...")
    tok.train_from_iterator(texts(), trainer)
    tok.save(str(TOKENIZER_PATH))
    log(f"  saved {TOKENIZER_PATH}")
    return tok


# ----------------------------------------------------------------------------
# stage 4: tokenize + write binary shards
# ----------------------------------------------------------------------------
class ShardWriter:
    """Collects token ids and writes fixed-size uint16 shards to disk."""

    def __init__(self, split, start_idx, shard_tokens, source):
        self.split, self.idx, self.cap, self.source = split, start_idx, shard_tokens, source
        self.buf = np.empty(shard_tokens, dtype=np.uint16)
        self.n = 0
        self.records = []

    def add(self, ids):
        arr = np.asarray(ids, dtype=np.uint16)
        pos = 0
        while pos < len(arr):
            take = min(len(arr) - pos, self.cap - self.n)
            self.buf[self.n : self.n + take] = arr[pos : pos + take]
            self.n += take
            pos += take
            if self.n == self.cap:
                self.flush()

    def flush(self):
        if self.n == 0:
            return
        name = f"{self.split}_{self.idx:05d}.bin"
        tmp = SHARDS / (name + ".tmp")
        with open(tmp, "wb") as f:
            self.buf[: self.n].tofile(f)
        os.replace(tmp, SHARDS / name)
        self.records.append({"file": name, "split": self.split, "tokens": int(self.n), "source": self.source})
        self.idx += 1
        self.n = 0


def next_shard_idx(manifest, split):
    idxs = [int(s["file"].split("_")[1].split(".")[0]) for s in manifest["shards"] if s["split"] == split]
    return max(idxs) + 1 if idxs else 0


def is_val(text):
    return zlib.crc32(text.encode("utf-8")) % 100 < VAL_PERCENT


def tokenize_source(src_id, tok, manifest, args):
    SHARDS.mkdir(parents=True, exist_ok=True)
    eos = tok.token_to_id(EOS)
    tw = ShardWriter("train", next_shard_idx(manifest, "train"), args.shard_tokens, src_id)
    vw = ShardWriter("val", next_shard_idx(manifest, "val"), args.shard_tokens, src_id)
    t0, ndocs, ntok = time.time(), 0, 0

    def encode(batch):
        nonlocal ndocs, ntok
        for text, enc in zip(batch, tok.encode_batch(batch)):
            ids = enc.ids + [eos]
            (vw if is_val(text) else tw).add(ids)
            ndocs += 1
            ntok += len(ids)

    batch = []
    for text in iter_clean_docs(src_id):
        batch.append(text)
        if len(batch) >= 1000:
            encode(batch)
            batch = []
            print(f"\r  {ndocs:,} docs, {ntok / 1e6:,.1f}M tokens", end="", flush=True)
    if batch:
        encode(batch)
    tw.flush()
    vw.flush()
    print()
    # record shards + mark source done in ONE atomic manifest write
    manifest["shards"] += tw.records + vw.records
    manifest["tokenized"].append(src_id)
    save_manifest(manifest)
    log(f"  {ntok / 1e6:,.2f}M tokens in {time.time() - t0:.0f}s")


# ----------------------------------------------------------------------------
# build / status
# ----------------------------------------------------------------------------
def cmd_build(args):
    for d in (RAW, CLEAN, SHARDS):
        d.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in RAW.iterdir() if p.suffix in (".txt", ".jsonl"))
    if not files:
        sys.exit(f"No .txt or .jsonl files in {RAW}/ - run `python prepare.py download` first.")
    conn = open_db()
    manifest = load_manifest()

    # A) clean + dedupe every file we have not seen before
    for p in files:
        sid = file_id(p)
        if conn.execute("SELECT 1 FROM sources WHERE src_id=?", (sid,)).fetchone():
            log(f"[skip] {p.name} (already cleaned)")
            continue
        log(f"[clean] {p.name}")
        clean_source(p, sid, conn, args)

    pending = [r[0] for r in conn.execute("SELECT src_id FROM sources ORDER BY added")
               if r[0] not in manifest["tokenized"]]
    if not pending:
        log("Nothing new to tokenize. Up to date.")
        return

    # B) tokenizer: trained on the first batch of data, then frozen
    if TOKENIZER_PATH.exists():
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(TOKENIZER_PATH))
        log(f"[tokenizer] using existing frozen tokenizer (vocab {tok.get_vocab_size()})")
    else:
        tok = train_tokenizer(pending, args.vocab_size, args.tok_sample_mb)
    manifest["tokenizer"] = {"vocab_size": tok.get_vocab_size(), "eos_id": tok.token_to_id(EOS)}
    save_manifest(manifest)

    # C) tokenize + shard each new source
    for sid in pending:
        name = conn.execute("SELECT name FROM sources WHERE src_id=?", (sid,)).fetchone()[0]
        log(f"[tokenize] {name}")
        tokenize_source(sid, tok, manifest, args)
    cmd_status(args)


def cmd_status(args):
    if not MANIFEST_PATH.exists():
        log("Nothing built yet.")
        return
    m = load_manifest()
    conn = open_db()
    log("\n=== sources ===")
    for sid, name, stats in conn.execute("SELECT src_id, name, stats FROM sources ORDER BY added"):
        s = json.loads(stats)
        done = "tokenized" if sid in m["tokenized"] else "cleaned only"
        log(f"  {name}: {s.get('docs_kept', 0):,} of {s.get('docs_in', 0):,} docs kept ({done})")
    tr = sum(s["tokens"] for s in m["shards"] if s["split"] == "train")
    va = sum(s["tokens"] for s in m["shards"] if s["split"] == "val")
    ntr = sum(1 for s in m["shards"] if s["split"] == "train")
    nva = sum(1 for s in m["shards"] if s["split"] == "val")
    log("=== shards ===")
    log(f"  train: {ntr} shards, {tr / 1e6:,.2f}M tokens")
    log(f"  val:   {nva} shards, {va / 1e6:,.2f}M tokens")
    if m.get("tokenizer"):
        log(f"  tokenizer: vocab {m['tokenizer']['vocab_size']}, eos id {m['tokenizer']['eos_id']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("download", help="download TinyStories (first N MB)")
    d.add_argument("--max-mb", type=int, default=100, help="0 = whole file (~2GB)")
    d.set_defaults(fn=cmd_download)

    b = sub.add_parser("build", help="clean/dedupe/tokenize everything new in data/raw/")
    b.add_argument("--vocab-size", type=int, default=4096,
                   help="4096 is fine for TinyStories; use ~32000 for a real general-text run")
    b.add_argument("--tok-sample-mb", type=int, default=50, help="MB of text used to train the tokenizer")
    b.add_argument("--shard-tokens", type=int, default=10_000_000, help="tokens per shard file")
    b.add_argument("--min-chars", type=int, default=50)
    b.add_argument("--max-chars", type=int, default=200_000)
    b.set_defaults(fn=cmd_build)

    s = sub.add_parser("status", help="show what has been processed")
    s.set_defaults(fn=cmd_status)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
