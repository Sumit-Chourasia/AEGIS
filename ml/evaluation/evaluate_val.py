"""Phase 2 validation evaluation — run from macOS Terminal (needs the raw dataset).

Validation split only; the test split is never loaded here.
Writes ml/reports/phase2/val/:
  predictions.npz        image_id, label, and P(crack) per model x variant
  coreml_parity.json     PyTorch vs Core ML (fp32, fp16) on all validation images
  stats_baseline.json    logistic regression on simple image statistics (shortcut check)
  error_sheets/*.jpg     highest-confidence false negatives / false positives per model
Usage: .venv/bin/python -I ml/evaluation/evaluate_val.py [--limit N]   (--limit: smoke test only)
"""
import argparse
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "preprocessing"))
import aegis_ml as A  # noqa: E402

RUNS = ["mobilenet_v3_large_v1", "efficientnet_b0_v1"]
OUT = A.REPO_ML / "reports" / "phase2" / "val"


def patch_shuffle(img: Image.Image, grid: int, seed: int) -> Image.Image:
    a = np.asarray(img.resize((224, 224)))
    s = 224 // grid
    tiles = [a[r * s:(r + 1) * s, c * s:(c + 1) * s] for r in range(grid) for c in range(grid)]
    order = np.random.default_rng(seed).permutation(len(tiles))
    rows = [np.concatenate([tiles[order[r * grid + c]] for c in range(grid)], 1) for r in range(grid)]
    return Image.fromarray(np.concatenate(rows, 0))


def jpeg(img: Image.Image, q: int) -> Image.Image:
    buf = io.BytesIO(); img.save(buf, "JPEG", quality=q); buf.seek(0)
    return Image.open(buf).convert("RGB")


def zoom(img: Image.Image, f: float) -> Image.Image:
    w, h = img.size; cw, ch = int(w * f), int(h * f)
    return img.crop(((w - cw) // 2, (h - ch) // 2, (w + cw) // 2, (h + ch) // 2))


VARIANTS = {
    "base": lambda im, i: im,
    "rot90": lambda im, i: im.transpose(Image.Transpose.ROTATE_90),
    "rot180": lambda im, i: im.transpose(Image.Transpose.ROTATE_180),
    "rot270": lambda im, i: im.transpose(Image.Transpose.ROTATE_270),
    "hflip": lambda im, i: im.transpose(Image.Transpose.FLIP_LEFT_RIGHT),
    "brightness_0.6": lambda im, i: ImageEnhance.Brightness(im).enhance(0.6),
    "brightness_1.4": lambda im, i: ImageEnhance.Brightness(im).enhance(1.4),
    "contrast_0.6": lambda im, i: ImageEnhance.Contrast(im).enhance(0.6),
    "grayscale": lambda im, i: ImageOps.grayscale(im).convert("RGB"),
    "blur_1.5": lambda im, i: im.filter(ImageFilter.GaussianBlur(1.5)),
    "jpeg_q30": lambda im, i: jpeg(im, 30),
    "downscale_0.5": lambda im, i: im.resize((113, 113), Image.BILINEAR).resize(im.size, Image.BILINEAR),
    "zoom_0.8": lambda im, i: zoom(im, 0.8),
    "patch_shuffle_4": lambda im, i: patch_shuffle(im, 4, i),
    "patch_shuffle_8": lambda im, i: patch_shuffle(im, 8, i),
}


class VariantDataset(Dataset):
    def __init__(self, rows):
        self.rows, self.root, self.t = rows, A.raw_dir(A.load_phase1_config()), A.eval_transform()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        img = Image.open(self.root / self.rows[i]["relative_path"]).convert("RGB")
        x = torch.stack([self.t(f(img, i)) for f in VARIANTS.values()])
        base224 = np.asarray(img.resize((A.INPUT_SIZE, A.INPUT_SIZE), Image.BILINEAR), dtype=np.uint8)
        return x, A.CLASSES.index(self.rows[i]["label"]), torch.from_numpy(base224.copy())


class StatsDataset(Dataset):
    """Simple per-image statistics used by the shortcut baseline."""

    def __init__(self, rows):
        self.rows, self.root = rows, A.raw_dir(A.load_phase1_config())

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        a = np.asarray(Image.open(self.root / self.rows[i]["relative_path"]).convert("RGB"), dtype=np.float32)
        g = a.mean(2)
        gx, gy = np.abs(np.diff(g, axis=1)), np.abs(np.diff(g, axis=0))
        feats = np.concatenate([a.reshape(-1, 3).mean(0), a.reshape(-1, 3).std(0),
                                [g.std(), (g < g.mean() - 2 * g.std()).mean(), gx.mean(), gy.mean(),
                                 np.percentile(gx, 99), np.percentile(gy, 99), g.min(), np.percentile(g, 1)]])
        return torch.from_numpy(feats.astype(np.float32)), A.CLASSES.index(self.rows[i]["label"])


def collect_stats(rows, workers):
    xs, ys = [], []
    for x, y in DataLoader(StatsDataset(rows), batch_size=256, num_workers=workers):
        xs.append(x.numpy()); ys.append(y.numpy())
    return np.concatenate(xs), np.concatenate(ys)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="smoke test only")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = A.read_manifest("val")
    if args.limit:
        rows = rows[: args.limit // 2] + rows[-(args.limit - args.limit // 2):]
    dev = A.device()
    t0 = time.time()

    # 1. PyTorch predictions for all variants.
    models = {r: A.load_checkpoint(A.REPO_ML / "models" / "checkpoints" / r / "best.pt")[0].to(dev) for r in RUNS}
    probs = {r: [] for r in RUNS}
    labels, base_imgs_idx = [], []
    loader = DataLoader(VariantDataset(rows), batch_size=32, num_workers=args.workers)
    with torch.no_grad():
        for bi, (x, y, _) in enumerate(loader):
            b, v = x.shape[:2]
            flat = x.view(b * v, *x.shape[2:]).to(dev)
            for r, m in models.items():
                probs[r].append(torch.softmax(m(flat), 1)[:, 1].view(b, v).cpu().numpy())
            labels.append(y.numpy())
            if bi % 20 == 0:
                print(f"predictions {min((bi + 1) * 32, len(rows))}/{len(rows)}  ({time.time() - t0:.0f}s)", flush=True)
    labels = np.concatenate(labels)
    arrays = {"image_id": np.array([r["image_id"] for r in rows]), "label": labels,
              "variants": np.array(list(VARIANTS))}
    for r in RUNS:
        arrays[f"p_{r}"] = np.concatenate(probs[r])          # (N, V)
    np.savez_compressed(OUT / "predictions.npz", **arrays)

    # 2. Core ML parity on all validation images (same 224x224 bilinear-resized RGB for both).
    import coremltools as ct
    parity = {}
    for r in RUNS:
        for prec in ("fp32", "fp16"):
            pkg = A.REPO_ML / "models" / "coreml" / f"{r}_{prec}.mlpackage"
            if not pkg.exists():
                parity[f"{r}_{prec}"] = {"error": "mlpackage missing"}; continue
            ml = ct.models.MLModel(str(pkg))
            key = ml.get_spec().description.predictedProbabilitiesName
            p_ml, p_pt = [], []
            m = models[r]
            for x, y, img224 in DataLoader(VariantDataset(rows), batch_size=64, num_workers=args.workers):
                t = img224.permute(0, 3, 1, 2).float().div(255.0)
                t = (t - torch.tensor(A.IMAGENET_MEAN).view(1, 3, 1, 1)) / torch.tensor(A.IMAGENET_STD).view(1, 3, 1, 1)
                with torch.no_grad():
                    p_pt.append(torch.softmax(m(t.to(dev)), 1)[:, 1].cpu().numpy())
                p_ml += [ml.predict({"image": Image.fromarray(a.numpy())})[key]["crack"] for a in img224]
            p_ml, p_pt = np.array(p_ml), np.concatenate(p_pt)
            d = np.abs(p_ml - p_pt)
            parity[f"{r}_{prec}"] = {"n": int(len(d)), "max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean()),
                                    "p99_abs_diff": float(np.percentile(d, 99)),
                                    "decision_agreement@0.5": float(((p_ml >= 0.5) == (p_pt >= 0.5)).mean())}
            print(f"Core ML parity {r}_{prec}: {parity[f'{r}_{prec}']}", flush=True)
    (OUT / "coreml_parity.json").write_text(json.dumps(parity, indent=2))

    # 3. Shortcut baseline: logistic regression on simple statistics (train -> val).
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    train_rows = A.read_manifest("train")
    if args.limit:
        train_rows = train_rows[: args.limit] + train_rows[-args.limit:]
    xtr, ytr = collect_stats(train_rows, args.workers)
    xva, yva = collect_stats(rows, args.workers)
    names = ["mean_r", "mean_g", "mean_b", "std_r", "std_g", "std_b", "grey_std", "dark_frac", "gx_mean", "gy_mean",
             "gx_p99", "gy_p99", "grey_min", "grey_p1"]
    base = {}
    for label, cols in (("all_stats", list(range(len(names)))), ("std_only", [6]), ("colour_mean_only", [0, 1, 2])):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(xtr[:, cols], ytr)
        pv = clf.predict_proba(xva[:, cols])[:, 1]
        base[label] = {"features": [names[c] for c in cols], "val_accuracy": float(accuracy_score(yva, pv >= 0.5)),
                       "val_roc_auc": float(roc_auc_score(yva, pv)) if len(set(yva)) > 1 else None}
    (OUT / "stats_baseline.json").write_text(json.dumps(base, indent=2))
    print("stats baseline:", json.dumps(base), flush=True)

    # 4. Error sheets: most confident mistakes at threshold 0.5 (base variant).
    from review_sheets import grid  # noqa: E402
    import review_sheets
    review_sheets.SHEET_DIR = OUT / "error_sheets"
    for r in RUNS:
        p = arrays[f"p_{r}"][:, 0]
        fn = [i for i in np.argsort(p) if labels[i] == 1 and p[i] < 0.5][:20]
        fp = [i for i in np.argsort(-p) if labels[i] == 0 and p[i] >= 0.5][:20]
        for kind, idx in (("false_negatives", fn), ("false_positives", fp)):
            if idx:
                grid([(rows[i]["image_id"], f"{rows[i]['file_id']} p={p[i]:.3f}") for i in idx], 5,
                     f"{r}_{kind}", lambda _i, _row, extra: extra)
    (OUT / "run_info.json").write_text(json.dumps({"n_val": len(rows), "limit": args.limit, "seconds": round(time.time() - t0),
                                                   "torch": torch.__version__, "variants": list(VARIANTS)}, indent=2))
    print(f"done in {time.time() - t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
