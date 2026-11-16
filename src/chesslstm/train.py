"""Train any model from a YAML config.

    python -m chesslstm.train configs/lstm.yaml
    python -m chesslstm.train configs/hybrid.yaml --set batch.context_k=8 --set name=hybrid_k8

Writes to runs/<name>/: config.yaml, log.csv (one row per epoch), steps.csv (training loss
every `log_every` steps), last.pt (resume) and best.pt (lowest validation loss).
Re-running the same command resumes from last.pt.
"""
from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

from .data.datasets import GameStore, make_batches
from .data.vocab import PAD
from .models.nets import batch_kind, build_model, n_params

DEFAULTS = {
    "data": {"root": "data/processed", "band": "1200", "max_train_games": None, "max_val_games": 5000},
    "batch": {"size": 128, "context_k": None},
    "optim": {"lr": 1e-3, "weight_decay": 0.01, "warmup_steps": 500, "grad_clip": 1.0},
    "epochs": 10, "patience": 2, "seed": 0, "log_every": 100,
    "max_steps_per_epoch": None, "max_val_positions": 200000, "out_root": "runs",
    "amp": "auto",  # mixed precision: auto | off
}


def merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out


def _number(v):
    """PyYAML reads '1e-3' as a string; turn such values into floats."""
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            return v
    return v


def _numbers(cfg):
    if isinstance(cfg, dict):
        return {k: (v if k in ("name", "band", "root", "out_root", "type", "cell") else _numbers(v))
                for k, v in cfg.items()}
    return _number(cfg)


def load_config(path: str | Path, overrides: list[str] = ()) -> dict:
    cfg = merge(DEFAULTS, yaml.safe_load(Path(path).read_text()))
    for item in overrides:
        key, value = item.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = _number(yaml.safe_load(value))
    return _numbers(cfg)


def amp_dtype(device, mode: str = "auto"):
    """Mixed-precision type for this GPU, or None for full precision.

    bfloat16 is only fast on GPUs with compute capability 8+ (A40, A100, L40S...); older
    ones (V100, P100) emulate it and crawl, so they get float16 with a gradient scaler.
    """
    if device.type != "cuda" or mode in ("off", False):  # YAML reads a bare `off` as False
        return None
    return torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16


def forward_loss(model, batch, amp):
    """`amp` is an autocast dtype or None."""
    with torch.autocast(batch["inp"].device.type, dtype=amp, enabled=amp is not None):
        logits = model(batch["inp"], batch.get("boards"), batch.get("flags"))
    logits = logits.float()
    loss = F.cross_entropy(logits.flatten(0, 1), batch["tgt"].flatten(), ignore_index=PAD, reduction="sum")
    return logits, loss


@torch.no_grad()
def evaluate(model, store, kind, cfg, device, amp) -> dict:
    model.eval()
    total, n, top1, top3 = 0.0, 0, 0, 0
    size = cfg["batch"]["size"] * (1 if kind == "game" else 4)
    for batch in make_batches(store, kind, size, device, context_k=cfg["batch"]["context_k"],
                              max_positions=cfg["max_val_positions"]):
        logits, loss = forward_loss(model, batch, amp)
        mask = batch["tgt"] != PAD
        top = logits[mask].topk(3, dim=-1).indices
        hit = top == batch["tgt"][mask][:, None]
        total += loss.item(); n += int(mask.sum())
        top1 += int(hit[:, 0].sum()); top3 += int(hit.any(1).sum())
    return {"val_loss": total / n, "val_top1": top1 / n, "val_top3": top3 / n}


def train(cfg: dict) -> Path:
    torch.manual_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = amp_dtype(device, cfg["amp"])
    scaler = torch.amp.GradScaler(enabled=amp is torch.float16)
    out = Path(cfg["out_root"]) / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    root = Path(cfg["data"]["root"]) / str(cfg["data"]["band"])
    train_store = GameStore.load(root / "train", cfg["data"]["max_train_games"])
    val_store = GameStore.load(root / "val", cfg["data"]["max_val_games"])
    kind = batch_kind(cfg["model"], cfg["batch"]["context_k"])
    model = build_model(cfg["model"]).to(device)
    print(f"[train] {cfg['name']}: {n_params(model) / 1e6:.2f}M params, {kind} batches, device={device}, "
          f"amp={str(amp).replace('torch.', '')}, train={train_store.n_games:,} games / {train_store.n_positions:,} positions", flush=True)

    bs = cfg["batch"]["size"]
    n_units = train_store.n_games if kind == "game" else train_store.n_positions
    steps_per_epoch = math.ceil(n_units / bs)
    if cfg["max_steps_per_epoch"]:
        steps_per_epoch = min(steps_per_epoch, cfg["max_steps_per_epoch"])
    total_steps = steps_per_epoch * cfg["epochs"]
    o = cfg["optim"]
    opt = torch.optim.AdamW(model.parameters(), lr=o["lr"], weight_decay=o["weight_decay"])
    warm = max(1, min(o["warmup_steps"], total_steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                              0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total_steps - warm))))

    state = {"epoch": 0, "step": 0, "best": float("inf"), "bad_epochs": 0}
    last = out / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        state = ck["state"]
        print(f"[train] resumed at epoch {state['epoch']}", flush=True)

    log_path, step_path = out / "log.csv", out / "steps.csv"
    fields = ["epoch", "step", "train_loss", "train_top1", "val_loss", "val_top1", "val_top3", "lr", "minutes"]
    if not log_path.exists():
        csv.writer(open(log_path, "w", newline="")).writerow(fields)
        csv.writer(open(step_path, "w", newline="")).writerow(["step", "train_loss"])

    t0 = time.time()
    while state["epoch"] < cfg["epochs"] and state["bad_epochs"] < cfg["patience"]:
        model.train()
        ep_loss, ep_n, ep_hit, run_loss, run_n = 0.0, 0, 0, 0.0, 0
        batches = make_batches(train_store, kind, bs, device, context_k=cfg["batch"]["context_k"],
                               shuffle=True, seed=cfg["seed"] * 1000 + state["epoch"])
        for i, batch in enumerate(batches):
            if i >= steps_per_epoch:
                break
            logits, loss = forward_loss(model, batch, amp)
            mask = batch["tgt"] != PAD
            n = int(mask.sum())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss / n).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), o["grad_clip"])
            scaler.step(opt); scaler.update(); sched.step()
            state["step"] += 1
            hit = int((logits.argmax(-1)[mask] == batch["tgt"][mask]).sum())
            ep_loss += loss.item(); ep_n += n; ep_hit += hit
            run_loss += loss.item(); run_n += n
            if state["step"] % cfg["log_every"] == 0:
                csv.writer(open(step_path, "a", newline="")).writerow([state["step"], f"{run_loss / run_n:.4f}"])
                print(f"  step {state['step']:>7} loss {run_loss / run_n:.4f}", flush=True)
                run_loss, run_n = 0.0, 0
        val = evaluate(model, val_store, kind, cfg, device, amp)
        state["epoch"] += 1
        improved = val["val_loss"] < state["best"]
        state["best"] = min(state["best"], val["val_loss"])
        state["bad_epochs"] = 0 if improved else state["bad_epochs"] + 1
        row = [state["epoch"], state["step"], ep_loss / ep_n, ep_hit / ep_n, val["val_loss"],
               val["val_top1"], val["val_top3"], sched.get_last_lr()[0], (time.time() - t0) / 60]
        csv.writer(open(log_path, "a", newline="")).writerow(
            [f"{v:.5g}" if isinstance(v, float) else v for v in row])
        print(f"[train] epoch {state['epoch']}: train_loss {ep_loss / ep_n:.4f} val_loss {val['val_loss']:.4f} "
              f"val_top1 {val['val_top1']:.4f} val_top3 {val['val_top3']:.4f}", flush=True)
        ck = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
              "state": state, "config": cfg}
        torch.save(ck, last)
        if improved:
            torch.save({"model": model.state_dict(), "config": cfg, "state": state}, out / "best.pt")
    return out


def load_checkpoint(path: str | Path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ck["config"]["model"]).to(device)
    model.load_state_dict(ck["model"])
    return model.eval(), ck["config"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--set", action="append", default=[], help="override, e.g. optim.lr=3e-4")
    a = ap.parse_args()
    train(load_config(a.config, a.set))


if __name__ == "__main__":
    main()
