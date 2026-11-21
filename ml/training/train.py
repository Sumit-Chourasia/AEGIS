"""Train one Phase 2 experiment from a YAML config.

Usage: .venv/bin/python -I ml/training/train.py ml/training/configs/<arch>.yaml [--max-steps N]

Only the train and val splits are loaded. Model selection / early stopping use
validation loss. Writes to ml/models/checkpoints/<name>/:
  best.pt   lowest validation loss      last.pt   final epoch
  history.json (per-epoch metrics, timing, memory), config.yaml (exact config used)
"""
import argparse
import hashlib
import json
import subprocess
import resource
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aegis_ml as A  # noqa: E402


def run_epoch(model, loader, dev, criterion, optimizer=None, max_steps=None):
    train = optimizer is not None
    model.train(train)
    total_loss, n, correct = 0.0, 0, 0
    probs, labels = [], []
    with torch.set_grad_enabled(train):
        for step, (x, y) in enumerate(loader):
            if max_steps and step >= max_steps:
                break
            x, y = x.to(dev, non_blocking=True), y.to(dev)
            logits = model(x)
            loss = criterion(logits, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            n += len(y)
            correct += (logits.argmax(1) == y).sum().item()
            if not train:
                probs.append(torch.softmax(logits, 1)[:, 1].cpu()); labels.append(y.cpu())
    out = {"loss": total_loss / n, "accuracy": correct / n, "n": n}
    if not train:
        p, t = torch.cat(probs).numpy(), torch.cat(labels).numpy()
        pred = p >= 0.5
        out |= {"crack_recall@0.5": float((pred & (t == 1)).sum() / max((t == 1).sum(), 1)),
                "fpr@0.5": float((pred & (t == 0)).sum() / max((t == 0).sum(), 1)),
                "pr_auc": float(average_precision_score(t, p))}
    return out


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(A.REPO_ML), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--max-steps", type=int, default=None, help="smoke-test only: limit steps per epoch")
    ap.add_argument("--max-epochs", type=int, default=None, help="smoke-test only")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = A.load_yaml(args.config)
    if args.max_epochs:
        cfg["max_epochs"] = args.max_epochs
    out = Path(args.out) if args.out else A.REPO_ML / "models" / "checkpoints" / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.config, out / "config.yaml")
    log_file = (out / "train.log").open("a")

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_file.write(msg + "\n"); log_file.flush()

    provenance = {"git_commit": git_commit(), "manifest": str(A.MANIFEST), "manifest_sha256": sha256_file(A.MANIFEST),
                  "config_sha256": sha256_file(args.config), "smoke_test": bool(args.max_steps or args.max_epochs)}
    log(f"[{cfg['name']}] start {time.strftime('%Y-%m-%d %H:%M:%S')} provenance={json.dumps(provenance)}")

    A.seed_everything(cfg["seed"])
    dev = A.device()
    model = A.build_model(cfg["arch"], pretrained=True, dropout=cfg["dropout"]).to(dev)
    train_loader = A.make_loader("train", cfg, train=True)
    val_loader = A.make_loader("val", cfg, train=False)
    weights = cfg["loss"]["class_weights"]
    criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, device=dev) if weights else None)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["optimizer"]["lr"], weight_decay=cfg["optimizer"]["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["max_epochs"])
    es = cfg["early_stopping"]

    history, best, stale = [], float("inf"), 0
    t_start = time.time()
    for epoch in range(1, cfg["max_epochs"] + 1):
        t0 = time.time()
        tr = run_epoch(model, train_loader, dev, criterion, optimizer, args.max_steps)
        va = run_epoch(model, val_loader, dev, criterion, None, args.max_steps)
        scheduler.step()
        rec = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"], "train": tr, "val": va,
               "epoch_seconds": round(time.time() - t0, 1),
               "mps_driver_allocated_mb": round(torch.mps.driver_allocated_memory() / 2**20, 1) if dev.type == "mps" else None,
               "process_peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1)}
        improved = va["loss"] < best - es["min_delta"]
        state = {"config": cfg, "epoch": epoch, "model_state": model.state_dict(), "val": va, "classes": A.CLASSES}
        if improved:
            best, stale = va["loss"], 0
            torch.save(state, out / "best.pt")
        else:
            stale += 1
        torch.save(state, out / "last.pt")
        rec["best_so_far"] = improved
        history.append(rec)
        log(f"[{cfg['name']}] epoch {epoch}: train_loss {tr['loss']:.4f} acc {tr['accuracy']:.4f} | "
              f"val_loss {va['loss']:.4f} acc {va['accuracy']:.4f} rec {va['crack_recall@0.5']:.4f} "
              f"fpr {va['fpr@0.5']:.4f} pr_auc {va['pr_auc']:.4f} | {rec['epoch_seconds']}s"
              f"{' *' if improved else ''}")
        (out / "history.json").write_text(json.dumps({"history": history, "best_val_loss": best,
                                                      "total_seconds": round(time.time() - t_start, 1),
                                                      "stopped_early": False}, indent=2))
        if stale >= es["patience"]:
            break
    summary = {"history": history, "best_val_loss": best, "best_epoch": min(history, key=lambda h: h["val"]["loss"])["epoch"],
               "total_seconds": round(time.time() - t_start, 1), "stopped_early": stale >= es["patience"],
               "device": dev.type, "torch": torch.__version__, "provenance": provenance, "completed": True}
    (out / "history.json").write_text(json.dumps(summary, indent=2))
    log(f"[{cfg['name']}] done: best epoch {summary['best_epoch']} val_loss {best:.4f} in {summary['total_seconds']}s")
    log_file.close()


if __name__ == "__main__":
    main()
