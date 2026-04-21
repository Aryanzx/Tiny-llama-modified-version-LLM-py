"""
Colab T4 trainer for llama_advance.py.

Usage in Google Colab (GPU: T4):
  1) Upload repo/files to /content/llm (or clone there).
  2) Run with local file:
       %cd /content/llm
       !python train_colab_t4.py --train_file /content/drive/MyDrive/data/train.txt --out_dir /content/drive/MyDrive/llama_t4_ckpt
  3) Or run with Hugging Face dataset:
       !pip install -U datasets
       !python train_colab_t4.py --hf_dataset wikitext --hf_config wikitext-2-raw-v1 --hf_split train --text_column text
"""

import argparse
import csv
import json
import os
import random

import torch

from llama_advance import Config, Tokenizer, TextDS, Model, Trainer, save, Gen


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train llama_advance model on Colab T4")
    p.add_argument("--train_file", type=str, default="", help="Path to local txt/csv/json/jsonl file")
    p.add_argument("--hf_dataset", type=str, default="", help="Hugging Face dataset name, e.g. wikitext")
    p.add_argument("--hf_config", type=str, default=None, help="Dataset config, e.g. wikitext-2-raw-v1")
    p.add_argument("--hf_split", type=str, default="train", help="Dataset split, e.g. train")
    p.add_argument("--text_column", type=str, default="text", help="Text column for csv/json/hf dataset")
    p.add_argument("--max_samples", type=int, default=0, help="Limit number of rows (0 = all)")
    p.add_argument("--out_dir", type=str, default="t4_ckpt", help="Checkpoint output folder")
    p.add_argument("--seed", type=int, default=42)

    # Tokenizer/data
    p.add_argument("--vocab_size", type=int, default=2048)
    p.add_argument("--seq_len", type=int, default=128)

    # Model size (safe defaults for T4 16GB)
    p.add_argument("--dim", type=int, default=384)
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--kv_heads", type=int, default=4)
    p.add_argument("--ffn_dim", type=int, default=1024)
    p.add_argument("--dropout", type=float, default=0.0)

    # Training
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--grad_accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--log_every", type=int, default=25)
    p.add_argument("--eval_every", type=int, default=250)
    p.add_argument("--preview_prompt", type=str, default="Hello")
    p.add_argument("--preview_tokens", type=int, default=40)
    return p


def _read_local_text(path: str, text_column: str, max_samples: int) -> str:
    ext = os.path.splitext(path)[1].lower()

    if ext in (".txt", ".text"):
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()

    rows = []

    if ext == ".csv":
        with open(path, "r", encoding="utf-8", errors="replace", newline="") as f:
            reader = csv.DictReader(f)
            for r in reader:
                v = r.get(text_column, "")
                if isinstance(v, str) and v.strip():
                    rows.append(v.strip())
                if max_samples > 0 and len(rows) >= max_samples:
                    break
        if not rows:
            raise ValueError(f"No text found in CSV column '{text_column}'")
        return "\n".join(rows)

    if ext in (".jsonl", ".ndjson"):
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                v = obj.get(text_column, "") if isinstance(obj, dict) else ""
                if isinstance(v, str) and v.strip():
                    rows.append(v.strip())
                if max_samples > 0 and len(rows) >= max_samples:
                    break
        if not rows:
            raise ValueError(f"No text found in JSONL column '{text_column}'")
        return "\n".join(rows)

    if ext == ".json":
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            obj = json.load(f)
        if isinstance(obj, list):
            for item in obj:
                if isinstance(item, dict):
                    v = item.get(text_column, "")
                else:
                    v = item if isinstance(item, str) else ""
                if isinstance(v, str) and v.strip():
                    rows.append(v.strip())
                if max_samples > 0 and len(rows) >= max_samples:
                    break
            if not rows:
                raise ValueError(f"No text found in JSON list using '{text_column}'")
            return "\n".join(rows)
        if isinstance(obj, dict):
            v = obj.get(text_column, "")
            if isinstance(v, list):
                rows = [str(x).strip() for x in v if str(x).strip()]
                if max_samples > 0:
                    rows = rows[:max_samples]
                if rows:
                    return "\n".join(rows)
            if isinstance(v, str) and v.strip():
                return v.strip()
        raise ValueError(f"Unsupported JSON layout for column '{text_column}'")

    raise ValueError(f"Unsupported file type: {ext}. Use txt/csv/json/jsonl")


def _read_hf_text(dataset_name: str, config: str, split: str, text_column: str, max_samples: int) -> str:
    try:
        from datasets import load_dataset
    except Exception as e:
        raise RuntimeError("Missing 'datasets' package. Install with: pip install -U datasets") from e

    ds = load_dataset(dataset_name, config, split=split)
    if text_column not in ds.column_names:
        raise ValueError(f"Column '{text_column}' not found. Available: {ds.column_names}")

    rows = []
    limit = max_samples if max_samples > 0 else len(ds)
    for ex in ds.select(range(min(limit, len(ds)))):
        v = ex.get(text_column, "")
        if isinstance(v, str) and v.strip():
            rows.append(v.strip())
    if not rows:
        raise ValueError(f"No text rows found in HF dataset column '{text_column}'")
    return "\n".join(rows)


def main() -> None:
    # Use parse_known_args() to ignore Jupyter/Colab kernel arguments like -f
    args, unknown = build_parser().parse_known_args()
    set_seed(args.seed)

    has_file = bool(args.train_file)
    has_hf = bool(args.hf_dataset)
    if has_file == has_hf:
        raise ValueError("Specify exactly one source: --train_file OR --hf_dataset")
    if has_file and not os.path.isfile(args.train_file):
        raise FileNotFoundError(f"Missing train_file: {args.train_file}")
    if args.heads % args.kv_heads != 0:
        raise ValueError("--heads must be divisible by --kv_heads")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {dev}")
    if dev == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    if has_file:
        print(f"Loading local data: {args.train_file}")
        text = _read_local_text(args.train_file, args.text_column, args.max_samples)
    else:
        print(f"Loading HF dataset: {args.hf_dataset} [{args.hf_split}]")
        text = _read_hf_text(args.hf_dataset, args.hf_config, args.hf_split, args.text_column, args.max_samples)
    if len(text.strip()) < 100:
        raise ValueError("Training text is too small. Provide a larger corpus.")
    print(f"Loaded {len(text):,} characters")

    print("Training tokenizer...")
    tok = Tokenizer(args.vocab_size)
    tok.train([text], verbose=True)

    cfg = Config(
        vocab_size=len(tok),
        dim=args.dim,
        n_layers=args.layers,
        n_heads=args.heads,
        n_kv_heads=args.kv_heads,
        ffn_dim=args.ffn_dim,
        max_seq=args.seq_len,
        dropout=args.dropout,
        use_moe=False,
        use_engram=False,
        use_markov=False,
        use_cot=False,
        use_rl=False,
        grad_accum=args.grad_accum,
        use_amp=False,  # Trainer currently does not use autocast path.
        db_path=os.path.join(args.out_dir, "train.db"),
    )

    print("Building dataset/model...")
    ds = TextDS(text, tok, sl=args.seq_len)
    model = Model(cfg)

    trainer = Trainer(model, tok, ds, {
        "dev": dev,
        "bs": args.batch_size,
        "lr": args.lr,
        "wd": args.weight_decay,
        "epochs": args.epochs,
        "warmup": args.warmup,
        "clip": args.clip,
        "log": args.log_every,
        "eval": args.eval_every,
        "rl_every": 10_000_000,
        "rl_ep": 0,
    })

    model = trainer.train()
    os.makedirs(args.out_dir, exist_ok=True)
    save(model, tok, args.out_dir, trainer.step)

    print("\nPreview generation:")
    gen = Gen(model, tok)
    out = gen(args.preview_prompt, n=args.preview_tokens, temp=0.7, top_k=40, top_p=0.9, rep_pen=1.1, use_markov=False)
    print(f"Prompt: {args.preview_prompt}")
    print(f"Text:   {out['text']}")
    print(f"Speed:  {out['tps']:.1f} tok/s")

    # Close sqlite handle opened by Model->DB.
    if model.db:
        model.db.close()


if __name__ == "__main__":
    main()
