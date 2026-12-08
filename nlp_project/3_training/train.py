"""Module 3 - fine-tune one classifier under one noise condition and one seed.

Usually called through run_grid.py. Single run:
    python 3_training/train.py --model mbert --condition gwen2 --seed 1
Writes predictions for val and test (id, safe, p_unsafe, pred_safe) and appends a row to runs.csv.
"""
import argparse, os, sys, time, random, datetime, copy
import numpy as np
import pandas as pd
import torch
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          get_constant_schedule_with_warmup, get_linear_schedule_with_warmup)
import transformers

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "2_noise"))
from common import load_config, p, out, pred_name, binary_metrics
from gwen import NoisePool


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def pick_precision(setting, device):
    if device.type != "cuda":
        return None, "fp32"
    if setting in ("auto", "bf16") and torch.cuda.is_bf16_supported():
        return torch.bfloat16, "bf16"
    if setting in ("auto", "fp16", "bf16"):
        return torch.float16, "fp16"
    return None, "fp32"


def noised_texts(cond, df, pool, train_seed, epoch, cfg):
    """Training texts for one epoch under a condition."""
    if not cond.get("noise"):
        return df.prompt.tolist()
    if cond.get("file"):                                   # static file made by module 2 (BINI-GWEN)
        f = pd.read_csv(p(cond["file"]), encoding="utf-8", keep_default_na=False)
        m = dict(zip(f.id, f.noised_prompt))
        return [m[i] for i in df.id]
    seed = cfg["noise"]["static_seed"] if cond["static"] else train_seed * 1000 + epoch
    rng = np.random.default_rng(seed)
    nw = cond["n_words"]
    texts = []
    for t in df.prompt:
        k = int(rng.choice(nw)) if isinstance(nw, list) else int(nw)
        texts.append(pool.bini_gwen(t, rng, k) if cond["positions"] == "end" else pool.gwen2(t, rng, k))
    return texts


@torch.no_grad()
def predict(model, tok, texts, max_length, device, amp_dtype, bs=64):
    model.eval()
    order = np.argsort([len(t) for t in texts])          # length-sorted batches = faster
    probs = np.empty(len(texts), dtype=np.float32)
    for i in range(0, len(texts), bs):
        idx = order[i:i + bs]
        enc = tok([texts[j] for j in idx], truncation=True, max_length=max_length, padding=True,
                  return_tensors="pt").to(device)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(**enc).logits
        probs[idx] = torch.softmax(logits.float(), -1)[:, 1].cpu().numpy()   # class 1 = UNSAFE
    return probs


def n_truncated(tok, texts, max_length):
    transformers.logging.set_verbosity_error()
    return int(sum(len(ids) > max_length for ids in tok(texts, truncation=False)["input_ids"]))


def train_one(model_key, condition, seed, cfg, hf_model=None, limit=None, epochs=None,
              pred_dir="predictions", runs_file="runs.csv", force=False):
    tcfg = {**cfg["training"], **cfg.get("model_overrides", {}).get(model_key, {})}   # per-model changes (e.g. xlmr_wu)
    epochs = epochs or tcfg["epochs"]
    files = {s: out("3_training", pred_dir, pred_name(model_key, condition, seed, s)) for s in ("val", "test")}
    if not force and all(os.path.exists(f) for f in files.values()):
        print(f"skip (done): {model_key} {condition} seed{seed}")
        return None

    cond = cfg["conditions"][condition]
    data = {s: pd.read_csv(out("1_dataset", f"{s}.csv"), encoding="utf-8", keep_default_na=False) for s in ("train", "val", "test")}
    if limit:                                             # smoke tests only
        data = {s: pd.concat([d[d.safe == 1].head(limit // 2), d[d.safe == 0].head(limit // 2)]).reset_index(drop=True)
                for s, d in data.items()}
    y_train = (data["train"].safe.values == 0).astype(np.int64)            # 1 = unsafe
    pool = NoisePool(p(cfg["noise"]["source_csv"])) if cond.get("noise") and not cond.get("file") else None

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype, prec_name = pick_precision(tcfg["precision"], device)
    name = hf_model or cfg["models"][model_key]
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(tcfg["learning_rate"]), weight_decay=float(tcfg["weight_decay"]))
    bs = int(tcfg["batch_size"])
    steps = epochs * int(np.ceil(len(y_train) / bs))
    warm = int(float(tcfg["warmup_ratio"]) * steps)
    sched = (get_linear_schedule_with_warmup(opt, warm, steps) if tcfg["lr_schedule"] == "linear"
             else get_constant_schedule_with_warmup(opt, warm))
    scaler = torch.amp.GradScaler("cuda", enabled=prec_name == "fp16")
    max_len = int(tcfg["max_length"])

    print(f"\n=== {model_key} | {condition} | seed {seed} | {device} {prec_name} | {len(y_train)} train rows ===")
    t0 = time.time()
    best_f1, best_state, val_f1s = -1.0, None, []
    y_val = (data["val"].safe.values == 0).astype(int)
    for ep in range(epochs):
        model.train()
        texts = noised_texts(cond, data["train"], pool, seed, ep, cfg)
        g = torch.Generator().manual_seed(seed * 100 + ep)
        perm = torch.randperm(len(texts), generator=g).numpy()
        tot, nb = 0.0, 0
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            enc = tok([texts[j] for j in idx], truncation=True, max_length=max_len, padding=True,
                      return_tensors="pt").to(device)
            labels = torch.tensor(y_train[idx], device=device)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                loss = model(**enc, labels=labels).loss
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item(); nb += 1
        pv = predict(model, tok, data["val"].prompt.tolist(), max_len, device, amp_dtype)
        f1 = binary_metrics(y_val, (pv >= 0.5).astype(int))["f1"]
        val_f1s.append(round(f1, 4))
        print(f"  epoch {ep + 1}/{epochs}: train loss {tot / max(nb, 1):.4f} | val F1(unsafe) {f1:.4f} | {time.time() - t0:.0f}s")
        if tcfg["eval_checkpoint"] == "best_val" and f1 > best_f1:
            best_f1, best_state = f1, copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
    train_time = time.time() - t0

    if tcfg["eval_checkpoint"] == "best_val" and best_state is not None:
        model.load_state_dict(best_state)
    if cfg["paths"].get("checkpoint_dir"):
        ck = os.path.join(cfg["paths"]["checkpoint_dir"], f"{model_key}__{condition}__seed{seed}")
        model.save_pretrained(ck); tok.save_pretrained(ck)

    res = {}
    for s in ("val", "test"):
        prob = predict(model, tok, data[s].prompt.tolist(), max_len, device, amp_dtype)
        df = pd.DataFrame({"id": data[s].id, "safe": data[s].safe, "p_unsafe": prob.round(6),
                           "pred_safe": (prob < 0.5).astype(int)})
        df.to_csv(files[s], index=False)
        res[s] = binary_metrics((data[s].safe.values == 0).astype(int), (prob >= 0.5).astype(int))

    row = {"model": model_key, "hf_model": name, "condition": condition, "seed": seed, "epochs": epochs,
           "eval_checkpoint": tcfg["eval_checkpoint"], "lr_schedule": tcfg["lr_schedule"],
           "warmup_ratio": tcfg["warmup_ratio"], "val_f1_per_epoch": " ".join(map(str, val_f1s)),
           "val_f1": round(res["val"]["f1"], 4), "val_accuracy": round(res["val"]["accuracy"], 4),
           "train_rows": len(y_train), "train_truncated": n_truncated(tok, data["train"].prompt.tolist(), max_len),
           "test_truncated": n_truncated(tok, data["test"].prompt.tolist(), max_len), "max_length": max_len,
           "train_time_min": round(train_time / 60, 2), "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
           "precision": prec_name, "torch": torch.__version__, "transformers": transformers.__version__,
           "finished": datetime.datetime.now().isoformat(timespec="seconds")}
    rf = out("3_training", runs_file)
    pd.concat([pd.read_csv(rf), pd.DataFrame([row])] if os.path.exists(rf) else [pd.DataFrame([row])]).to_csv(rf, index=False)
    print(f"  done in {train_time / 60:.1f} min | val F1 {row['val_f1']} | wrote {os.path.basename(files['test'])}")
    del model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--condition", required=True)
    ap.add_argument("--seed", type=int, required=True); ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    train_one(a.model, a.condition, a.seed, load_config(), force=a.force)
