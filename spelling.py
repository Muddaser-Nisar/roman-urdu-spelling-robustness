"""Spelling variation tools for Roman Urdu (RQ2 and RQ3).

Uses the RUWV-NSR word-variation lexicon (Mendeley Data, DOI 10.17632/v5jfhsvtmd.5,
CC BY 4.0): each row lists up to five spellings of one word plus its common form.

Main pieces:
  load_lexicon   -> spelling groups, cleaned
  split_groups   -> 'aug' groups (may be used for training augmentation in RQ3)
                    and 'heldout' groups (only ever used for testing)
  Respeller      -> replaces words with other real spellings of the same word
  normalize      -> maps every known spelling to the group's common form
"""
import random
import re
from collections import Counter

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

VAR_COLS = ["var-1", "var-2", "var-3", "var-4", "var-5"]
TOKEN_RE = re.compile(r"[A-Za-z]+|[^A-Za-z]+")

# Never replace these source words: they are also common English words and
# appear in code-mixed sentences (e.g. "the", "our", "is").
ENGLISH_WORDS = set(ENGLISH_STOP_WORDS) | {
    "good", "bad", "nice", "best", "love", "like", "very", "sir", "plz", "please",
    "thanks", "thank", "ok", "okay", "man", "men", "time", "game", "team", "match",
    "yeah", "yes", "yup", "wow", "oh", "hey", "hi", "lol", "bro", "omg", "u", "ur", "r"}


def _cell(x):
    return str(x).strip().lower() if isinstance(x, str) and str(x).strip() else None


def load_lexicon(path):
    """Return (groups, common, stats).

    groups: list of sorted spelling lists (only groups with 2+ distinct spellings)
    common: dict spelling -> the group's common spelling
    Spellings listed in more than one group are dropped (ambiguous).
    """
    df = None
    for enc in ("utf-8", "latin-1", "cp1252"):
        try:
            df = pd.read_csv(path, encoding=enc) if path.endswith(".csv") else pd.read_excel(path)
            break
        except UnicodeDecodeError:
            continue
    df.columns = [c.strip().lower() for c in df.columns]
    var_cols = [c for c in df.columns if c.startswith("var")]
    com_col = next(c for c in df.columns if c.startswith("common"))

    raw = []
    for _, r in df.iterrows():
        g = {_cell(r[c]) for c in var_cols} | {_cell(r[com_col])}
        g = {w for w in g if w and w.isalpha()}
        if len(g) >= 2:
            raw.append((sorted(g), _cell(r[com_col])))

    counts = Counter(w for g, _ in raw for w in g)
    ambiguous = {w for w, c in counts.items() if c > 1}
    groups, common = [], {}
    for g, com in raw:
        g = [w for w in g if w not in ambiguous]
        if len(g) >= 2:
            groups.append(g)
            c = com if com in g else g[0]
            for w in g:
                common[w] = c
    stats = {"rows": len(df), "groups": len(groups), "spellings": len(common),
             "ambiguous_dropped": len(ambiguous)}
    return groups, common, stats


def word_counts(texts):
    return Counter(t.lower() for s in texts for t in re.findall(r"[A-Za-z]+", str(s)))


def split_groups(groups, freq, seed=42):
    """Split groups 50/50 into 'aug' and 'heldout', balanced by frequency.

    Groups are sorted by how often they occur in `freq` (e.g. UCI training text)
    and assigned in consecutive pairs, one to each side at random, so both sides
    get similarly common words.
    """
    rng = random.Random(seed)
    order = sorted(range(len(groups)), key=lambda i: -sum(freq.get(w, 0) for w in groups[i]))
    side = {}
    for k in range(0, len(order), 2):
        pair = order[k:k + 2]
        labels = ["aug", "heldout"]
        rng.shuffle(labels)
        for i, lab in zip(pair, labels):
            side[i] = lab
    return {lab: [groups[i] for i in order if side[i] == lab] for lab in ("aug", "heldout")}


def end_class(w):
    """Class of a word's final vowel sound. In Roman Urdu the last vowel often marks
    gender, number or verb form (pahli/pahle, dalne/dalni), so two spellings with a
    different ending class are usually different word forms, not spelling variants."""
    w = w.lower()
    if re.search(r"(i|ee|ii|ie)$", w):
        return "i"
    if re.search(r"(e|ay|ey|ai|ae|y)$", w):
        return "e"
    if re.search(r"(a|aa|ah)$", w):
        return "a"
    if re.search(r"(o|oo|u|ou)$", w):
        return "o"
    return "c"


class Respeller:
    """Replace eligible words with a different real spelling from the same group.

    same_ending=True keeps only alternatives with the same final-vowel class
    (the 'ending filter', validated on 200 manually judged pairs)."""

    def __init__(self, groups, min_len=2, same_ending=False):
        self.alt = {}
        for g in groups:
            for w in g:
                if len(w) >= min_len and w not in ENGLISH_WORDS:
                    alts = [v for v in g if v != w and (not same_ending or end_class(v) == end_class(w))]
                    if alts:
                        self.alt[w] = alts

    def eligible(self, text):
        return sum(t.lower() in self.alt for t in re.findall(r"[A-Za-z]+", str(text)))

    def __call__(self, text, rate, rng):
        """Return (new_text, n_replaced). rate = share of eligible words to replace."""
        out, n = [], 0
        for tok in TOKEN_RE.findall(str(text)):
            low = tok.lower()
            if low in self.alt and rng.random() < rate:
                new = rng.choice(self.alt[low])
                if tok.isupper() and len(tok) > 1:
                    new = new.upper()
                elif tok[0].isupper():
                    new = new.capitalize()
                out.append(new)
                n += 1
            else:
                out.append(tok)
        return "".join(out), n


def respell_frame(df, respeller, rate, seed):
    """Respell a DataFrame's text column. Adds n_replaced and changed columns."""
    rng = random.Random(seed)
    res = [respeller(t, rate, rng) for t in df.text]
    out = df[["text", "label"]].copy()
    out["text"] = [r[0] for r in res]
    out["n_replaced"] = [r[1] for r in res]
    out["changed"] = out.n_replaced > 0
    return out


def common_map(groups, common, same_ending=True):
    """Normalisation dictionary built from a SUBSET of groups (e.g. the 'aug' half only):
    each spelling -> its group's common form. With same_ending=True, a spelling is only
    mapped if its ending class matches the common form's (avoids changing word forms)."""
    out = {}
    for g in groups:
        c = common.get(g[0])
        if not c:
            continue
        for w in g:
            if w != c and w not in ENGLISH_WORDS and (not same_ending or end_class(w) == end_class(c)):
                out[w] = c
    return out


def normalize(text, common):
    """Map every known spelling to its common form (keeps capitalisation simple)."""
    out = []
    for tok in TOKEN_RE.findall(str(text)):
        c = common.get(tok.lower())
        out.append(c if c and tok.lower() not in ENGLISH_WORDS else tok)
    return "".join(out)
