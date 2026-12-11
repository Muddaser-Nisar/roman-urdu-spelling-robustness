"""Evaluate saved models on clean and respelled test sets (RQ2)."""
import os

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from train_tf import DEFAULT_CFG, LABELS, Batches, get_device, predict, scores


def load_saved(model_dir, device):
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model = model.half() if device.type == "cuda" else model.float()
    return tok, model.to(device).eval()


def eval_rows(model_tag, seed, y_pred_by_set, sets, clean_of):
    """Score every set; for respelled sets also score the changed sentences only,
    side by side with the clean predictions for the same sentences."""
    rows = []
    for name, d in sets.items():
        pred = y_pred_by_set[name]
        r = {"model": model_tag, "seed": seed, "eval_set": name, "n": len(d),
             **{k: round(v, 4) for k, v in scores(d.label, pred).items()}}
        base = clean_of.get(name)
        if base is not None and "changed" in d:
            m = d.changed.values
            r["n_changed"] = int(m.sum())
            r["pct_changed"] = round(100 * m.mean(), 1)
            r["words_replaced"] = int(d.n_replaced.sum())
            clean_pred = pd.Series(y_pred_by_set[base]).values[m]
            noisy_pred = pd.Series(pred).values[m]
            yt = d.label.values[m]
            r["changed_f1_clean"] = round(scores(yt, clean_pred)["macro_f1"], 4)
            r["changed_f1_respelled"] = round(scores(yt, noisy_pred)["macro_f1"], 4)
            r["pred_flip_%"] = round(100 * (clean_pred != noisy_pred).mean(), 1)
        rows.append(r)
    return rows


def eval_transformer(model_dir, model_tag, seed, sets, clean_of, pred_dir=None, cfg=None):
    cfg = {**DEFAULT_CFG, **(cfg or {})}
    device = get_device()
    tok, model = load_saved(model_dir, device)
    preds = {}
    for name, d in sets.items():
        ds = Batches(tok, d.text, d.label, cfg["max_len"])
        preds[name], _ = predict(model, ds, cfg, device)
        if pred_dir:
            os.makedirs(pred_dir, exist_ok=True)
            d.assign(pred=preds[name]).to_csv(f"{pred_dir}/{model_tag}_s{seed}_{name}.csv", index=False)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return eval_rows(model_tag, seed, preds, sets, clean_of)


def eval_sklearn(model, model_tag, sets, clean_of):
    preds = {name: list(model.predict(d.text)) for name, d in sets.items()}
    return eval_rows(model_tag, 0, preds, sets, clean_of)
