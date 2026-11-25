"""Phase 2 validation evaluation — run from macOS Terminal (needs the raw dataset).

Validation split only; the test split is never loaded here.

The work is split into resumable stages. Each stage writes its output and then a
completion marker, both atomically (temporary file + rename). A stage is reused only if
its marker exists, its fingerprint matches the current run exactly (evaluation version,
code hashes, manifest, validation image ids, variants, preprocessing, checkpoint and
config hashes, Core ML package hash), and its output file hash matches the marker.
Partial prediction progress is saved every --save-every batches under the same rules.
A fingerprint mismatch stops the run instead of mixing results.

Each stage output is written atomically, re-read and verified against the SHA-256 of the
written bytes, and only then is its marker written (also atomically). A crash between the
output and the marker leaves the stage incomplete; it is regenerated (or resumed from verified
partial progress) on the next run.

Stages: pred_<run> (2) · parity_ref_<run> (2) · parity_<run>_<fp32|fp16> (4) ·
stats_baseline · error_sheets. When all are complete, coverage is verified (every validation
image exactly once per model, variant and Core ML package) and the consolidated outputs below
are written (formats unchanged; read by analyze_val.py):
  predictions.npz  coreml_parity.json  stats_baseline.json  error_sheets/*.jpg  run_info.json

Usage: .venv/bin/python -I ml/evaluation/evaluate_val.py [--limit N] [--workers 4]
       [--images-per-batch 16] [--forward-batch 64] [--save-every 20] [--out DIR]
(--limit and --out are for smoke tests only.)
"""
import argparse
import gc
import hashlib
import io
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from torch.utils.data import DataLoader, Dataset, Subset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "preprocessing"))
import aegis_ml as A  # noqa: E402

EVAL_VERSION = "val-eval-2"
RUNS = ["mobilenet_v3_large_v1", "efficientnet_b0_v1"]
PRECISIONS = ["fp32", "fp16"]
DEFAULT_OUT = A.REPO_ML / "reports" / "phase2" / "val"
MIN_FORWARD_BATCH = 4


class StageError(RuntimeError):
    """Raised when existing partial/stage results do not match the current run."""


# ---------------------------------------------------------------- variants (unchanged)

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
    "patch_shuffle_4": lambda im, i: patch_shuffle(im, 4, i),   # seed = global validation index
    "patch_shuffle_8": lambda im, i: patch_shuffle(im, 8, i),
}
# Parity input: the unmodified crop resized once to 224x224 (bilinear) as uint8 RGB.
# Both PyTorch (parity_tensor) and Core ML (PIL image of the same array) consume it.
PARITY_PREPROCESSING = "PIL bilinear resize 227->224, uint8 RGB; torch: /255, ImageNet mean/std; Core ML: same uint8 image"


def parity_array(img: Image.Image) -> np.ndarray:
    return np.asarray(img.resize((A.INPUT_SIZE, A.INPUT_SIZE), Image.BILINEAR), dtype=np.uint8)


def parity_tensor(arrays: torch.Tensor) -> torch.Tensor:
    """uint8 (B, 224, 224, 3) -> normalised float (B, 3, 224, 224); mirrors the Core ML model's internal steps."""
    t = arrays.permute(0, 3, 1, 2).float().div(255.0)
    return (t - torch.tensor(A.IMAGENET_MEAN).view(1, 3, 1, 1)) / torch.tensor(A.IMAGENET_STD).view(1, 3, 1, 1)


class VariantDataset(Dataset):
    """Returns all variants of image i, preprocessed with the shared eval transform."""

    def __init__(self, rows):
        self.rows, self.root, self.t = rows, A.raw_dir(A.load_phase1_config()), A.eval_transform()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        img = Image.open(self.root / self.rows[i]["relative_path"]).convert("RGB")
        return torch.stack([self.t(f(img, i)) for f in VARIANTS.values()]), A.CLASSES.index(self.rows[i]["label"])


class ParityDataset(Dataset):
    """Returns only the unmodified 224x224 uint8 parity image (no variants)."""

    def __init__(self, rows):
        self.rows, self.root = rows, A.raw_dir(A.load_phase1_config())

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        img = Image.open(self.root / self.rows[i]["relative_path"]).convert("RGB")
        return torch.from_numpy(parity_array(img).copy())


class StatsDataset(Dataset):
    """Simple per-image statistics used by the shortcut baseline (unchanged)."""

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


# ---------------------------------------------------------------- atomic files & fingerprints

def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    return sha256_bytes(Path(p).read_bytes())


def sha256_dir(path: Path) -> str:
    h = hashlib.sha256()
    for f in sorted(q for q in Path(path).rglob("*") if q.is_file()):
        h.update(f.relative_to(path).as_posix().encode()); h.update(f.read_bytes())
    return h.hexdigest()


def atomic_write_bytes(path: Path, data: bytes) -> str:
    """Write via temp file + fsync + rename; re-read and verify; return the SHA-256 of the bytes."""
    expected = sha256_bytes(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    if sha256_file(path) != expected:
        raise StageError(f"{path} does not match the bytes just written")
    return expected


def atomic_write_json(path: Path, obj) -> str:
    return atomic_write_bytes(path, json.dumps(obj, indent=2).encode())   # serialise fully before touching disk


def atomic_write_npz(path: Path, **arrays) -> str:
    buf = io.BytesIO(); np.savez_compressed(buf, **arrays)
    return atomic_write_bytes(path, buf.getvalue())


def base_fingerprint(rows, args) -> dict:
    here = Path(__file__).resolve()
    return {
        "eval_version": EVAL_VERSION, "split": "val", "limit": args.limit,
        "code_sha256": {n: sha256_file(p) for n, p in (
            ("evaluate_val.py", here),                                            # variants, stages, parity preprocessing
            ("aegis_ml.py", A.REPO_ML / "training" / "aegis_ml.py"),              # eval transform, model builders, manifest IO
            ("common.py", A.REPO_ML / "preprocessing" / "common.py"),             # data root / paths
            ("review_sheets.py", A.REPO_ML / "preprocessing" / "review_sheets.py"),
            ("phase1.yaml", A.REPO_ML / "datasets" / "config" / "phase1.yaml"))},
        "manifest_sha256": sha256_file(A.MANIFEST),
        "file_index_sha256": sha256_file(Path(os.environ.get("AEGIS_MANIFEST_DIR", A.REPO_ML / "datasets" / "manifests"))
                                         / "file_index.csv"),
        "n_rows": len(rows), "image_ids_sha256": sha256_bytes("\n".join(r["image_id"] for r in rows).encode()),
        "variants": list(VARIANTS), "eval_transform": repr(A.eval_transform()), "parity_preprocessing": PARITY_PREPROCESSING,
        "input_size": A.INPUT_SIZE, "classes": list(A.CLASSES), "torch": torch.__version__,
    }


def model_fingerprint(run: str) -> dict:
    ckpt = A.REPO_ML / "models" / "checkpoints" / run / "best.pt"
    cfg = ckpt.parent / "config.yaml"
    return {"run": run, "checkpoint_sha256": sha256_file(ckpt), "config_sha256": sha256_file(cfg)}


class Stages:
    """Stage markers under <out>/stages; partial progress under <out>/partial."""

    def __init__(self, out: Path):
        self.out, self.stage_dir, self.partial_dir = out, out / "stages", out / "partial"

    def output(self, name: str, suffix: str) -> Path:
        return self.stage_dir / f"{name}{suffix}"

    def complete(self, name: str, fingerprint: dict, output: Path) -> bool:
        marker = self.stage_dir / f"{name}.done.json"
        if not marker.exists():
            return False
        m = json.loads(marker.read_text())
        if m["fingerprint"] != fingerprint:
            raise StageError(f"Stage '{name}' was completed with a different configuration; "
                             f"move {self.out} aside to start a fresh run (results are never mixed).")
        if not output.exists() or sha256_file(output) != m["output_sha256"]:
            print(f"[{name}] marker present but output missing/changed — recomputing", flush=True)
            return False
        return True

    def mark_complete(self, name: str, fingerprint: dict, output: Path, expected_sha256: str) -> None:
        """Write the marker only if the output on disk still matches what the stage wrote."""
        if not output.exists() or sha256_file(output) != expected_sha256:
            raise StageError(f"Stage '{name}' output does not match the written data; not marking complete.")
        atomic_write_json(self.stage_dir / f"{name}.done.json",
                          {"fingerprint": fingerprint, "output": output.name, "output_sha256": expected_sha256,
                           "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")})

    def load_partial(self, name: str, fingerprint: dict):
        meta, data = self.partial_dir / f"{name}.meta.json", self.partial_dir / f"{name}.npz"
        if not meta.exists():
            return None
        m = json.loads(meta.read_text())
        if m["fingerprint"] != fingerprint:
            raise StageError(f"Partial results for '{name}' come from a different configuration; "
                             f"move {self.out} aside to start a fresh run (results are never mixed).")
        if not data.exists() or sha256_file(data) != m["data_sha256"]:
            raise StageError(f"Partial data for '{name}' is missing or does not match its metadata; "
                             f"move {self.partial_dir} aside to restart this stage.")
        return dict(np.load(data))

    def save_partial(self, name: str, fingerprint: dict, **arrays) -> None:
        data = self.partial_dir / f"{name}.npz"
        atomic_write_npz(data, **arrays)                      # data first ...
        atomic_write_json(self.partial_dir / f"{name}.meta.json",   # ... then metadata pointing at it
                          {"fingerprint": fingerprint, "data_sha256": sha256_file(data), "n_done": int(arrays["n_done"])})


# ---------------------------------------------------------------- memory-safe inference

def is_oom(e: Exception) -> bool:
    s = str(e).lower()
    return "out of memory" in s or "mps backend out of memory" in s


def release_gpu() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def forward_probs(model, x: torch.Tensor, dev, state: dict) -> torch.Tensor:
    """P(crack) for x in chunks of state['forward_batch']; on allocation failure the chunk
    size is halved and the chunk retried (eval-mode BatchNorm makes results batch-size invariant)."""
    out, i = [], 0
    while i < len(x):
        fb = state["forward_batch"]
        try:
            with torch.no_grad():
                out.append(torch.softmax(model(x[i:i + fb].to(dev)), 1)[:, 1].cpu())
            state.setdefault("used", set()).add(fb)   # recorded: EfficientNet is batch-sensitive on OOD inputs
            i += fb
        except RuntimeError as e:
            if not is_oom(e) or fb <= MIN_FORWARD_BATCH:
                raise
            release_gpu()
            state["forward_batch"] = max(MIN_FORWARD_BATCH, fb // 2)
            print(f"  allocation failed at forward batch {fb}; retrying with {state['forward_batch']}", flush=True)
    return torch.cat(out)


def check_memory(state: dict) -> None:
    """Secondary safeguard: shrink chunks when the MPS driver nears the recommended maximum."""
    if not torch.backends.mps.is_available():
        return
    used, limit = torch.mps.driver_allocated_memory(), torch.mps.recommended_max_memory()
    if used > 0.85 * limit and state["forward_batch"] > MIN_FORWARD_BATCH:
        state["forward_batch"] = max(MIN_FORWARD_BATCH, state["forward_batch"] // 2)
        release_gpu()
        print(f"  MPS memory {used / 2**30:.1f}/{limit / 2**30:.1f} GB — forward batch reduced to {state['forward_batch']}", flush=True)


def progress(tag: str, done: int, total: int, t0: float, n0: int) -> None:
    rate = (done - n0) / max(time.time() - t0, 1e-9)
    eta = (total - done) / rate if rate > 0 else float("nan")
    mem = f"{torch.mps.driver_allocated_memory() / 2**30:.1f} GB" if torch.backends.mps.is_available() else "n/a"
    print(f"[{tag}] {done}/{total} images  {rate:.1f} img/s  ETA {eta / 60:.1f} min  MPS {mem}", flush=True)


def simulated_interrupt(batches_this_session: int) -> None:
    """Testing hook: AEGIS_EVAL_STOP_AFTER_BATCHES=N aborts after N batches (after saving)."""
    n = os.environ.get("AEGIS_EVAL_STOP_AFTER_BATCHES")
    if n and batches_this_session >= int(n):
        raise SystemExit(75)


# ---------------------------------------------------------------- stages

def stage_predictions(st: Stages, run: str, rows, labels, base_fp, args, dev) -> np.ndarray:
    name = f"pred_{run}"
    fp = base_fp | model_fingerprint(run) | {"stage": name}
    out = st.output(name, ".npz")
    if st.complete(name, fp, out):
        print(f"[{name}] complete — reusing", flush=True)
        return np.load(out)["p"]
    partial = st.load_partial(name, fp)   # a crash after the output but before its marker resumes from here
    n_done = int(partial["n_done"]) if partial is not None else 0
    done_probs = [partial["p"][:n_done]] if partial is not None else []
    if n_done:
        print(f"[{name}] resuming from {n_done}/{len(rows)}", flush=True)
    model = A.load_checkpoint(A.REPO_ML / "models" / "checkpoints" / run / "best.pt")[0].to(dev)
    state = {"forward_batch": args.forward_batch}
    ds = Subset(VariantDataset(rows), range(n_done, len(rows)))          # global indices keep patch-shuffle seeds
    loader = DataLoader(ds, batch_size=args.images_per_batch, num_workers=args.workers)
    t0, n0, batches = time.time(), n_done, 0
    try:
        for x, y in loader:
            b, v = x.shape[:2]
            if not np.array_equal(y.numpy(), labels[n_done:n_done + b]):
                raise StageError("label order mismatch")
            p = forward_probs(model, x.view(b * v, *x.shape[2:]), dev, state).view(b, v).numpy()
            done_probs.append(p); n_done += b; batches += 1
            progress(name, n_done, len(rows), t0, n0)
            check_memory(state)
            if batches % args.save_every == 0 or n_done == len(rows):
                used = sorted(state.get("used", set()) | set(int(v) for v in (partial or {}).get("forward_batch_used", [])))
                st.save_partial(name, fp, p=np.concatenate(done_probs), n_done=np.array(n_done),
                                forward_batch_used=np.array(used))
            simulated_interrupt(batches)
    finally:
        del model
        release_gpu()
    probs = np.concatenate(done_probs)
    assert probs.shape == (len(rows), len(VARIANTS))
    used = sorted(state.get("used", set()) | set(int(v) for v in (partial or {}).get("forward_batch_used", [])))
    sha = atomic_write_npz(out, p=probs, image_id=np.array([r["image_id"] for r in rows]),
                           variants=np.array(list(VARIANTS)), forward_batch_used=np.array(used))
    st.mark_complete(name, fp, out, sha)
    return probs


def stage_parity_reference(st: Stages, run: str, rows, base_fp, args, dev) -> np.ndarray:
    name = f"parity_ref_{run}"
    fp = base_fp | model_fingerprint(run) | {"stage": name}
    out = st.output(name, ".npz")
    if st.complete(name, fp, out):
        return np.load(out)["p"]
    model = A.load_checkpoint(A.REPO_ML / "models" / "checkpoints" / run / "best.pt")[0].to(dev)
    state = {"forward_batch": args.forward_batch}
    probs, t0 = [], time.time()
    try:
        for arr in DataLoader(ParityDataset(rows), batch_size=64, num_workers=args.workers):
            probs.append(forward_probs(model, parity_tensor(arr), dev, state).numpy())
            progress(name, sum(len(q) for q in probs), len(rows), t0, 0)
    finally:
        del model
        release_gpu()
    probs = np.concatenate(probs)
    sha = atomic_write_npz(out, p=probs, image_id=np.array([r["image_id"] for r in rows]),
                           forward_batch_used=np.array(sorted(state.get("used", set()))))
    st.mark_complete(name, fp, out, sha)
    return probs


def coreml_predict_batch(ml, key: str, arrays: np.ndarray) -> np.ndarray:
    """Batched Core ML prediction on uint8 (B, 224, 224, 3) parity images."""
    res = ml.predict([{"image": Image.fromarray(a)} for a in arrays])
    return np.array([r[key]["crack"] for r in res], dtype=np.float64)


def stage_parity(st: Stages, run: str, prec: str, rows, base_fp, ref: np.ndarray, args) -> dict:
    import coremltools as ct
    name = f"parity_{run}_{prec}"
    pkg = A.REPO_ML / "models" / "coreml" / f"{run}_{prec}.mlpackage"
    if not pkg.exists():
        return {"error": "mlpackage missing"}
    fp = base_fp | model_fingerprint(run) | {"stage": name, "mlpackage_sha256": sha256_dir(pkg)}
    out = st.output(name, ".npz")
    if not st.complete(name, fp, out):
        ml = ct.models.MLModel(str(pkg))
        key = ml.get_spec().description.predictedProbabilitiesName
        p_ml, t0 = [], time.time()
        for arr in DataLoader(ParityDataset(rows), batch_size=64, num_workers=args.workers):
            p_ml.append(coreml_predict_batch(ml, key, arr.numpy()))
            progress(name, sum(len(q) for q in p_ml), len(rows), t0, 0)
        del ml
        sha = atomic_write_npz(out, p_coreml=np.concatenate(p_ml), p_reference=ref,
                               image_id=np.array([r["image_id"] for r in rows]))
        st.mark_complete(name, fp, out, sha)
    d = np.load(out)
    p_ml, p_pt = d["p_coreml"], d["p_reference"]
    diff = np.abs(p_ml - p_pt)
    return {"n": int(len(diff)), "max_abs_diff": float(diff.max()), "mean_abs_diff": float(diff.mean()),
            "p99_abs_diff": float(np.percentile(diff, 99)),
            "decision_agreement@0.5": float(((p_ml >= 0.5) == (p_pt >= 0.5)).mean()),
            "preprocessing": PARITY_PREPROCESSING}


def stage_stats(st: Stages, rows, base_fp, args) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    train_rows = A.read_manifest("train")
    if args.limit:
        train_rows = train_rows[: args.limit] + train_rows[-args.limit:]
    fp = base_fp | {"stage": "stats_baseline",
                    "train_ids_sha256": sha256_bytes("\n".join(r["image_id"] for r in train_rows).encode())}
    out = st.output("stats_baseline", ".json")
    if st.complete("stats_baseline", fp, out):
        return json.loads(out.read_text())

    def collect(rs):
        xs, ys = [], []
        for x, y in DataLoader(StatsDataset(rs), batch_size=256, num_workers=args.workers):
            xs.append(x.numpy()); ys.append(y.numpy())
        return np.concatenate(xs), np.concatenate(ys)
    xtr, ytr = collect(train_rows)
    xva, yva = collect(rows)
    names = ["mean_r", "mean_g", "mean_b", "std_r", "std_g", "std_b", "grey_std", "dark_frac", "gx_mean", "gy_mean",
             "gx_p99", "gy_p99", "grey_min", "grey_p1"]
    base = {}
    for label, cols in (("all_stats", list(range(len(names)))), ("std_only", [6]), ("colour_mean_only", [0, 1, 2])):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(xtr[:, cols], ytr)
        pv = clf.predict_proba(xva[:, cols])[:, 1]
        base[label] = {"features": [names[c] for c in cols], "val_accuracy": float(accuracy_score(yva, pv >= 0.5)),
                       "val_roc_auc": float(roc_auc_score(yva, pv)) if len(set(yva)) > 1 else None}
    sha = atomic_write_json(out, base)
    st.mark_complete("stats_baseline", fp, out, sha)
    print("stats baseline:", json.dumps(base), flush=True)
    return base


def stage_error_sheets(st: Stages, rows, labels, preds: dict, base_fp, out_dir: Path) -> None:
    import review_sheets
    from review_sheets import grid
    fp = base_fp | {"stage": "error_sheets", "pred_sha256": {r: sha256_bytes(preds[r].tobytes()) for r in RUNS}}
    index = st.output("error_sheets", ".json")
    if st.complete("error_sheets", fp, index):
        return
    review_sheets.SHEET_DIR = out_dir / "error_sheets"
    made = []
    for r in RUNS:
        p = preds[r][:, 0]
        fn = [i for i in np.argsort(p, kind="stable") if labels[i] == 1 and p[i] < 0.5][:20]
        fpos = [i for i in np.argsort(-p, kind="stable") if labels[i] == 0 and p[i] >= 0.5][:20]
        for kind, idx in (("false_negatives", fn), ("false_positives", fpos)):
            if idx:
                path = grid([(rows[i]["image_id"], f"{rows[i]['file_id']} p={p[i]:.3f}") for i in idx], 5,
                            f"{r}_{kind}", lambda _i, _row, extra: extra)
                made.append(path.name)
    sha = atomic_write_json(index, {"sheets": made})
    st.mark_complete("error_sheets", fp, index, sha)


# ---------------------------------------------------------------- final coverage check

def verify_coverage(st: Stages, rows, args) -> None:
    """Every expected validation image appears exactly once, in order, for every model, variant
    and Core ML package; probabilities are finite and in [0, 1]."""
    expected = [r["image_id"] for r in rows]
    if len(set(expected)) != len(expected):
        raise StageError("duplicate image ids in the validation manifest rows")
    if args.limit is None:
        n_manifest = len(A.read_manifest("val"))
        stats_path = A.REPO_ML / "reports" / "phase1" / "split_stats.json"
        n_documented = json.loads(stats_path.read_text())["split"]["val"]["images"] if stats_path.exists() else n_manifest
        if not len(expected) == n_manifest == n_documented:
            raise StageError(f"validation coverage {len(expected)} != manifest {n_manifest} / documented {n_documented}")
    checks = [(f"pred_{r}", "p", (len(expected), len(VARIANTS))) for r in RUNS]
    checks += [(f"parity_ref_{r}", "p", (len(expected),)) for r in RUNS]
    checks += [(f"parity_{r}_{p}", "p_coreml", (len(expected),)) for r in RUNS for p in PRECISIONS
               if (A.REPO_ML / "models" / "coreml" / f"{r}_{p}.mlpackage").exists()]
    if len(checks) != len(RUNS) * (2 + len(PRECISIONS)):
        raise StageError("a Core ML package is missing; parity coverage incomplete")
    for name, key, shape in checks:
        d = np.load(st.output(name, ".npz"))
        ids = list(d["image_id"])
        if ids != expected or len(set(ids)) != len(ids):
            raise StageError(f"stage '{name}' does not cover each validation image exactly once in manifest order")
        if d[key].shape != shape:
            raise StageError(f"stage '{name}' has shape {d[key].shape}, expected {shape}")
        if "variants" in d.files and list(d["variants"]) != list(VARIANTS):
            raise StageError(f"stage '{name}' variant list differs from the current definition")
        if not np.all(np.isfinite(d[key])) or d[key].min() < 0 or d[key].max() > 1:
            raise StageError(f"stage '{name}' has non-finite or out-of-range probabilities")


# ---------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="smoke test only")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--images-per-batch", type=int, default=16)
    ap.add_argument("--forward-batch", type=int, default=64)
    ap.add_argument("--save-every", type=int, default=20)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="smoke tests only")
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    rows = A.read_manifest("val")
    if args.limit:
        rows = rows[: args.limit // 2] + rows[-(args.limit - args.limit // 2):]
    labels = np.array([A.CLASSES.index(r["label"]) for r in rows])
    dev = A.device()
    st = Stages(out)
    base_fp = base_fingerprint(rows, args)
    t0 = time.time()
    try:
        preds = {r: stage_predictions(st, r, rows, labels, base_fp, args, dev) for r in RUNS}
        parity = {}
        for r in RUNS:
            ref = stage_parity_reference(st, r, rows, base_fp, args, dev)
            for prec in PRECISIONS:
                parity[f"{r}_{prec}"] = stage_parity(st, r, prec, rows, base_fp, ref, args)
                print(f"Core ML parity {r}_{prec}: {parity[f'{r}_{prec}']}", flush=True)
        stats = stage_stats(st, rows, base_fp, args)
        stage_error_sheets(st, rows, labels, preds, base_fp, out)
    except StageError as e:
        sys.exit(f"STOPPED: {e}")
    except RuntimeError as e:
        if is_oom(e):
            sys.exit(f"STOPPED: GPU allocation failed even at forward batch {MIN_FORWARD_BATCH}; completed stages and "
                     f"partial progress are saved — close other GPU-heavy apps and rerun to resume. ({e})")
        raise

    try:
        verify_coverage(st, rows, args)
    except StageError as e:
        sys.exit(f"STOPPED: {e}")

    # Consolidated outputs (formats unchanged), written only after every stage is complete and verified.
    arrays = {"image_id": np.array([r["image_id"] for r in rows]), "label": labels, "variants": np.array(list(VARIANTS))}
    for r in RUNS:
        arrays[f"p_{r}"] = preds[r]
    atomic_write_npz(out / "predictions.npz", **arrays)
    atomic_write_json(out / "coreml_parity.json", parity)
    atomic_write_json(out / "stats_baseline.json", stats)
    batch_sizes = {n: [int(v) for v in np.load(st.output(n, ".npz"))["forward_batch_used"]]
                   for n in [f"pred_{r}" for r in RUNS] + [f"parity_ref_{r}" for r in RUNS]}
    atomic_write_json(out / "run_info.json", {"n_val": len(rows), "limit": args.limit, "eval_version": EVAL_VERSION,
                                              "forward_batch_sizes_used": batch_sizes,
                                              "seconds_this_session": round(time.time() - t0), "torch": torch.__version__,
                                              "variants": list(VARIANTS), "fingerprint": base_fp})
    print(f"done in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
