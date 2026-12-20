#!/usr/bin/env python3
"""[DEPRECATED — Historical News FinBERT/BGE Encoder (Trials #18/#19/#23), Archived Only]
DO NOT USE FOR PREDICTIVE MODELS. Since V6.1/V6.2, all news sentiment/lexicon columns (`fin_neg_z60`,
`fin_sent_z60`) have been 100% purged from predictive model inference (`highfreq.py`, `champion.py`, `sniper.py`).
Live news is strictly isolated to 4-family forced-flow attribution (`src/forecast_log/inefficiency.py`) for UI/chat.

Original docstring:
GPU-accelerated daily news feature extraction using FinBERT + BGE (strictly keyed by as_of)."""
from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, default=Path("/content/forecast_ml/data/forecast.db"))
    parser.add_argument("--out", type=Path, default=Path("/content/forecast_ml/artifacts/daily_news_feats.parquet"))
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}", flush=True)

    conn = sqlite3.connect(str(args.db))
    df = pd.read_sql_query(
        "SELECT as_of, source, title FROM news WHERE title IS NOT NULL AND length(trim(title)) > 3 ORDER BY as_of",
        conn,
    )
    conn.close()
    print(f"Loaded {len(df)} news rows across {df['as_of'].nunique()} unique dates", flush=True)

    # Prioritize financial sources when a day has many headlines, cap at 32 headlines/day for speed & focus
    def source_priority(s: str) -> int:
        s = (s or "").lower()
        if any(k in s for k in ("wsj", "fed", "cnbc", "yahoo", "sec")):
            return 0
        return 1

    df["prio"] = df["source"].map(source_priority)
    df = df.sort_values(["as_of", "prio"]).groupby("as_of", sort=True).head(32).reset_index(drop=True)
    texts = df["title"].astype(str).str.slice(0, 240).tolist()
    print(f"Scoring {len(texts)} capped headlines...", flush=True)

    # 1. ProsusAI/finbert sentiment probabilities: [positive, negative, neutral]
    fin_name = "ProsusAI/finbert"
    fin_tok = AutoTokenizer.from_pretrained(fin_name)
    fin_mod = AutoModelForSequenceClassification.from_pretrained(fin_name).to(device).eval()
    # Map label indices robustly from config.id2label
    id2label = {int(k): v.lower() for k, v in fin_mod.config.id2label.items()}
    pos_idx = next(i for i, v in id2label.items() if "pos" in v)
    neg_idx = next(i for i, v in id2label.items() if "neg" in v)
    neu_idx = next(i for i, v in id2label.items() if "neu" in v)

    fin_probs = np.zeros((len(texts), 3), dtype=np.float32)
    with torch.inference_mode(), torch.amp.autocast("cuda", enabled=(device == "cuda")):
        for start in range(0, len(texts), args.batch_size):
            batch = texts[start : start + args.batch_size]
            enc = fin_tok(batch, padding=True, truncation=True, max_length=96, return_tensors="pt").to(device)
            logits = fin_mod(**enc).logits
            probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
            fin_probs[start : start + len(batch), 0] = probs[:, pos_idx]
            fin_probs[start : start + len(batch), 1] = probs[:, neg_idx]
            fin_probs[start : start + len(batch), 2] = probs[:, neu_idx]
            if (start // args.batch_size) % 50 == 0:
                print(f"  FinBERT {start}/{len(texts)}", flush=True)

    del fin_mod
    torch.cuda.empty_cache()

    df["fin_pos"] = fin_probs[:, 0]
    df["fin_neg"] = fin_probs[:, 1]
    df["fin_neu"] = fin_probs[:, 2]
    df["fin_sent"] = df["fin_pos"] - df["fin_neg"]

    # 2. BAAI/bge-small-en-v1.5 daily semantic embedding (384-d)
    # Concatenate top 16 headlines per day into one daily digest for fast, high-signal embedding
    day_docs = (
        df.groupby("as_of", sort=True)["title"]
        .apply(lambda s: " | ".join(s.astype(str).str.slice(0, 140).tolist()[:16]))
        .reset_index()
    )
    bge_name = "BAAI/bge-small-en-v1.5"
    bge_tok = AutoTokenizer.from_pretrained(bge_name)
    bge_mod = AutoModel.from_pretrained(bge_name).to(device).eval()

    doc_texts = day_docs["title"].tolist()
    embs = np.zeros((len(doc_texts), 384), dtype=np.float32)
    with torch.inference_mode(), torch.amp.autocast("cuda", enabled=(device == "cuda")):
        for start in range(0, len(doc_texts), 128):
            batch = doc_texts[start : start + 128]
            enc = bge_tok(batch, padding=True, truncation=True, max_length=384, return_tensors="pt").to(device)
            out = bge_mod(**enc).last_hidden_state[:, 0]
            out = torch.nn.functional.normalize(out.float(), p=2, dim=-1)
            embs[start : start + len(batch)] = out.cpu().numpy()

    # Aggregate FinBERT stats per day
    agg = df.groupby("as_of", sort=True).agg(
        news_count=("fin_sent", "count"),
        fin_pos_mean=("fin_pos", "mean"),
        fin_neg_mean=("fin_neg", "mean"),
        fin_sent_mean=("fin_sent", "mean"),
        fin_sent_std=("fin_sent", "std"),
        fin_neg_max=("fin_neg", "max"),
        fin_pos_max=("fin_pos", "max"),
    ).reset_index()
    agg["fin_sent_std"] = agg["fin_sent_std"].fillna(0.0)

    emb_cols = {f"bge_{i}": embs[:, i] for i in range(embs.shape[1])}
    out_df = pd.concat([agg, pd.DataFrame(emb_cols)], axis=1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(args.out, index=False)
    print(f"Saved {out_df.shape} daily news features to {args.out}", flush=True)


if __name__ == "__main__":
    main()
