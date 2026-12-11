"""Fine-tune a multilingual transformer for 3-class Roman Urdu sentiment.

Plain PyTorch loop (no Trainer) so it keeps working across library versions.
Model selection uses SOURCE validation macro-F1 only; target data is never
used for any decision.
"""
import json
import math
import os
import random
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

LABELS = ["negative", "neutral", "positive"]
L2I = {l: i for i, l in enumerate(LABELS)}

DEFAULT_CFG = dict(
    max_len=128,
    batch_size=32,
    eval_batch_size=128,
    lr=2e-5,
    weight_decay=0.01,
    epochs=4,
    warmup_ratio=0.1,
    patience=2,          # stop if source-val macro-F1 does not improve for 2 epochs
    fp16=True,
    grad_clip=1.0,
)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class Batches:
    """Tokenize once; pad each batch to its own longest sentence (dynamic padding)."""

    def __init__(self, tok, texts, labels, max_len):
        enc = tok(list(texts), truncation=True, max_length=max_len)
        self.ids = enc["input_ids"]
        self.labels = [L2I[l] for l in labels]
        self.pad = tok.pad_token_id
        self.truncated = float(np.mean([len(x) >= max_len for x in self.ids]))

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return self.ids[i], self.labels[i]

    def collate(self, batch):
        n = max(len(x) for x, _ in batch)
        ids = torch.full((len(batch), n), self.pad, dtype=torch.long)
        mask = torch.zeros((len(batch), n), dtype=torch.long)
        for j, (x, _) in enumerate(batch):
            ids[j, :len(x)] = torch.tensor(x)
            mask[j, :len(x)] = 1
        y = torch.tensor([lab for _, lab in batch], dtype=torch.long)
        return {"input_ids": ids, "attention_mask": mask, "labels": y}


def loader(ds, batch_size, shuffle, seed=0):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, collate_fn=ds.collate, generator=g)


@torch.no_grad()
def predict(model, ds, cfg, device):
    model.eval()
    preds, probs = [], []
    use_amp = cfg["fp16"] and device.type == "cuda"
    for b in loader(ds, cfg["eval_batch_size"], shuffle=False):
        b = {k: v.to(device) for k, v in b.items() if k != "labels"}
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(**b).logits.float()
        p = torch.softmax(logits, -1).cpu().numpy()
        probs.append(p)
        preds.extend(p.argmax(-1).tolist())
    return [LABELS[i] for i in preds], np.concatenate(probs)


def scores(y_true, y_pred):
    return {"macro_f1": f1_score(y_true, y_pred, average="macro", labels=LABELS),
            "accuracy": accuracy_score(y_true, y_pred),
            **{f"f1_{l}": f for l, f in zip(LABELS, f1_score(y_true, y_pred, average=None, labels=LABELS))}}


def train_one(model_name, seed, train_df, val_df, eval_sets, run_dir,
              cfg=None, condition="standard", save_model_to=None, log=print,
              train_transform=None):
    """Train one (model, seed) run and evaluate it on every set in eval_sets.

    eval_sets: {name: DataFrame with text,label}. Predictions for every sentence
    are saved so later notebooks (spelling robustness, error analysis) can reuse them.
    train_transform: optional function (texts, epoch, seed) -> texts, applied to the
    training sentences at the start of every epoch (spelling augmentation: each epoch
    sees freshly respelled sentences, at the same training cost as standard training).
    Returns a list of result rows.
    """
    cfg = {**DEFAULT_CFG, **(cfg or {})}
    os.makedirs(run_dir, exist_ok=True)
    set_seed(seed)
    device = get_device()

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)), label2id=L2I).to(device)

    tr = Batches(tok, train_df.text, train_df.label, cfg["max_len"])
    va = Batches(tok, val_df.text, val_df.label, cfg["max_len"])
    log(f"[{model_name} | seed {seed} | {condition}] device={device}  train={len(tr)}  "
        f"val={len(va)}  truncated(train)={tr.truncated:.1%}")

    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight", "norm.weight")
    params = [
        {"params": [p for n, p in model.named_parameters() if not n.endswith(no_decay)],
         "weight_decay": cfg["weight_decay"]},
        {"params": [p for n, p in model.named_parameters() if n.endswith(no_decay)],
         "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(params, lr=cfg["lr"])
    steps_per_epoch = math.ceil(len(tr) / cfg["batch_size"])
    total = steps_per_epoch * cfg["epochs"]
    warm = int(cfg["warmup_ratio"] * total)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    use_amp = cfg["fp16"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_f1, best_epoch, bad, history = -1.0, -1, 0, []
    best_path = os.path.join(run_dir, "best_state.pt")
    t0 = time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        running = 0.0
        if train_transform is not None:
            tr = Batches(tok, train_transform(list(train_df.text), epoch, seed), train_df.label, cfg["max_len"])
        for step, b in enumerate(loader(tr, cfg["batch_size"], shuffle=True, seed=seed * 100 + epoch)):
            b = {k: v.to(device) for k, v in b.items()}
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss = model(**b).loss
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += loss.item()
        pred, _ = predict(model, va, cfg, device)
        f1 = f1_score(val_df.label, pred, average="macro", labels=LABELS)
        history.append({"epoch": epoch, "train_loss": running / steps_per_epoch, "val_macro_f1": f1})
        log(f"  epoch {epoch}: train_loss={running / steps_per_epoch:.4f}  "
            f"source-val macro-F1={f1:.4f}  ({(time.time() - t0) / 60:.1f} min)")
        if f1 > best_f1:
            best_f1, best_epoch, bad = f1, epoch, 0
            torch.save(model.state_dict(), best_path)
        else:
            bad += 1
            if bad >= cfg["patience"]:
                log("  early stop")
                break

    model.load_state_dict(torch.load(best_path, map_location=device))
    os.remove(best_path)
    train_min = (time.time() - t0) / 60

    rows = []
    for name, d in eval_sets.items():
        ds = Batches(tok, d.text, d.label, cfg["max_len"])
        pred, prob = predict(model, ds, cfg, device)
        out = d[["text", "label"]].copy()
        out["pred"] = pred
        for i, l in enumerate(LABELS):
            out[f"p_{l}"] = prob[:, i].round(4)
        out.to_csv(os.path.join(run_dir, f"pred_{name}.csv"), index=False)
        with open(os.path.join(run_dir, f"report_{name}.txt"), "w") as f:
            f.write(classification_report(d.label, pred, labels=LABELS, digits=3))
        rows.append({"model": model_name, "condition": condition, "seed": seed, "eval_set": name,
                     "n": len(d), **{k: round(v, 4) for k, v in scores(d.label, pred).items()},
                     "best_epoch": best_epoch, "val_macro_f1": round(best_f1, 4),
                     "train_minutes": round(train_min, 1)})
        log(f"  {name:<28} macro-F1={rows[-1]['macro_f1']:.4f}  acc={rows[-1]['accuracy']:.4f}")

    with open(os.path.join(run_dir, "run.json"), "w") as f:
        json.dump({"cfg": cfg, "history": history, "results": rows}, f, indent=2)

    if save_model_to:   # half precision to save Drive space; reused for the spelling test (RQ2)
        model.half().save_pretrained(save_model_to)
        tok.save_pretrained(save_model_to)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return rows


def summarize(results_df):
    """Mean ± std over seeds, one row per (model, condition, eval_set)."""
    g = results_df.groupby(["model", "condition", "eval_set"])
    s = g.agg(seeds=("seed", "nunique"),
              macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"),
              acc_mean=("accuracy", "mean"), acc_std=("accuracy", "std"),
              f1_neutral=("f1_neutral", "mean")).reset_index()
    return s.round(4)
