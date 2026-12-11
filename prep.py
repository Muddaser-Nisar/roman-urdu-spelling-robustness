"""Data preparation for Roman Urdu sentiment: UCI (source) and RUSA-19 (target).

Labels used everywhere: negative, neutral, positive.
"""
import re
import unicodedata

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

LABELS = ["negative", "neutral", "positive"]
SEED = 42

# RUSA-19 codes, verified from the data (no legend in the repo):
# label 1 sentences contain positive words ~4x more often than 0 or 2.
RUSA_CODE = {0: "neutral", 1: "positive", 2: "negative"}

# UCI spellings (the file contains typos such as "Neative").
UCI_LABEL = {"positive": "positive", "negative": "negative", "neative": "negative",
             "neutral": "neutral"}


def clean_text(t):
    """Light cleaning only: keep emojis, punctuation and negation words."""
    if not isinstance(t, str):
        return ""
    t = unicodedata.normalize("NFKC", t)
    t = re.sub(r"https?://\S+", " URL ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def dedup_key(t):
    """Key for finding exact / near-exact duplicates (case and spacing ignored)."""
    t = t.lower()
    t = re.sub(r"[^\w\s]", "", t)
    t = re.sub(r"(.)\1{2,}", r"\1\1", t)   # 'acchaaaa' -> 'acchaa'
    return re.sub(r"\s+", " ", t).strip()


def load_rusa(xlsx_path):
    """Load all RUSA-19 sheets; label = majority vote of the 3 annotators."""
    sheets = pd.read_excel(xlsx_path, sheet_name=None)
    parts = []
    for domain, d in sheets.items():
        ann = [c for c in d.columns if "nnotator" in str(c)]
        t = d[["Text"] + ann].copy()
        t.columns = ["text", "a1", "a2", "a3"]
        t["domain"] = domain.strip()
        parts.append(t)
    df = pd.concat(parts, ignore_index=True)
    for c in ["a1", "a2", "a3"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")   # drops typos like 'nue'

    def vote(r):
        v = [x for x in (r.a1, r.a2, r.a3) if x in RUSA_CODE]
        for code in set(v):
            if v.count(code) >= 2:
                return RUSA_CODE[int(code)]
        return None

    df["label"] = df.apply(vote, axis=1)
    df["full_agreement"] = (df.a1 == df.a2) & (df.a2 == df.a3)
    n0 = len(df)
    df["text"] = df["text"].map(clean_text)
    df = df[(df.text != "") & df.label.notna()]
    print(f"RUSA-19: {n0} rows -> {len(df)} with text and a majority label")
    return df[["text", "label", "domain", "full_agreement"]].reset_index(drop=True)


def load_uci(csv_path):
    """Load the UCI Roman Urdu Data Set (no header: text, label, junk column)."""
    df = pd.read_csv(csv_path, header=None, encoding="utf-8", on_bad_lines="skip",
                     usecols=[0, 1], names=["text", "raw_label"])
    n0 = len(df)
    df["label"] = df.raw_label.astype(str).str.strip().str.lower().map(UCI_LABEL)
    bad = df.label.isna().sum()
    df["text"] = df["text"].map(clean_text)
    df = df[(df.text != "") & df.label.notna()]
    df["domain"] = "uci"
    print(f"UCI: {n0} rows -> {len(df)} kept ({bad} with unknown labels dropped)")
    return df[["text", "label", "domain"]].reset_index(drop=True)


def resolve_duplicates(df, name):
    """Group duplicates. Keep one copy if labels agree; drop the group if they conflict."""
    df = df.copy()
    df["key"] = df.text.map(dedup_key)
    df = df[df.key != ""]
    n_labels = df.groupby("key").label.nunique()
    conflict = n_labels[n_labels > 1].index
    out = df[~df.key.isin(conflict)].drop_duplicates("key")
    print(f"{name}: {len(df)} -> {len(out)} after duplicates "
          f"({df.key.duplicated().sum()} duplicate rows, {len(conflict)} conflicting groups dropped)")
    return out.reset_index(drop=True)


def remove_overlap(target, source, name):
    """Remove target rows whose text also appears in the source dataset."""
    overlap = target.key.isin(set(source.key))
    print(f"{name}: removed {overlap.sum()} rows that also appear in the source dataset")
    return target[~overlap].reset_index(drop=True)


def split(df, seed=SEED):
    """Fixed stratified 70/15/15 split."""
    train, rest = train_test_split(df, test_size=0.30, stratify=df.label, random_state=seed)
    val, test = train_test_split(rest, test_size=0.50, stratify=rest.label, random_state=seed)
    return train.assign(split="train"), val.assign(split="val"), test.assign(split="test")


def summary(frames):
    rows = []
    for name, d in frames.items():
        c = d.label.value_counts()
        rows.append({"set": name, "n": len(d), **{l: int(c.get(l, 0)) for l in LABELS},
                     "avg_words": round(d.text.str.split().str.len().mean(), 1)})
    return pd.DataFrame(rows)
