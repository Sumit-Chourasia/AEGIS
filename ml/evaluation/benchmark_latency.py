"""Inference latency and size on THIS Mac (not an iPhone). No dataset access.

Batch size 1, 224x224 input, median of timed runs after warm-up. Writes
ml/reports/phase2/latency.json.
"""
import json
import statistics
import sys
import time
from pathlib import Path

import coremltools as ct
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
import aegis_ml as A  # noqa: E402

RUNS = ["mobilenet_v3_large_v1", "efficientnet_b0_v1"]


def timed(fn, warmup=10, n=50):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(n):
        t = time.perf_counter(); fn(); ts.append((time.perf_counter() - t) * 1000)
    return round(statistics.median(ts), 2)


def main() -> None:
    img = Image.fromarray(np.random.default_rng(0).integers(0, 256, (224, 224, 3), dtype=np.uint8))
    res = {"machine": "Apple M4 Mac (development machine) — not representative of iPhone latency", "runs": {}}
    for r in RUNS:
        model, _ = A.load_checkpoint(A.REPO_ML / "models" / "checkpoints" / r / "best.pt")
        x = torch.rand(1, 3, 224, 224)
        out = {"parameters": sum(p.numel() for p in model.parameters())}
        with torch.no_grad():
            out["pytorch_cpu_ms"] = timed(lambda: model(x))
            mm = model.to("mps"); xm = x.to("mps")
            out["pytorch_mps_ms"] = timed(lambda: (mm(xm), torch.mps.synchronize()))
        for prec in ("fp32", "fp16"):
            pkg = A.REPO_ML / "models" / "coreml" / f"{r}_{prec}.mlpackage"
            out[f"coreml_{prec}_size_mb"] = round(sum(f.stat().st_size for f in pkg.rglob("*") if f.is_file()) / 2**20, 2)
            for cu in ("CPU_ONLY", "ALL"):
                ml = ct.models.MLModel(str(pkg), compute_units=getattr(ct.ComputeUnit, cu))
                out[f"coreml_{prec}_{cu.lower()}_ms"] = timed(lambda: ml.predict({"image": img}))
        res["runs"][r] = out
        print(r, out, flush=True)
    (A.REPO_ML / "reports" / "phase2" / "latency.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
