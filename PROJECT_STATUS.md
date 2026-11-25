# AEGIS — Project Status

Repo: `~/Desktop/AEGIS` · Updated: 2026-11-21

| Phase | Status |
|---|---|
| 0 Environment & dataset assessment | Complete (`2b2108b`) |
| 1 Dataset cleaning & preparation | Complete — migrated from `~/Developer/AEGIS`, re-verified here |
| Project configuration (iOS 17, iPhone/iPad, Swift 6, test targets) | Complete |
| 2 Model training & evaluation | Training **done** (both models, Terminal, 2026-11-23); validation evaluation scripts ready — **awaiting Terminal run** (`ml/evaluation/run_phase2_eval.sh val`) |
| Model selection (validation only) | **Done** — MobileNetV3-Large FP32 Core ML, threshold 0.21 (`ml/reports/phase2/selection.json`); test evaluation **not yet run** |
| 3 Core ML export | Both candidates exported (fp32/fp16) via `torch.export` with coremltools 9.0 + torch 2.15 — **no downgrade needed**; real-image parity pending the validation run |
| 3–13 | Not started |

## Implemented
- Dataset pipeline `ml/preprocessing/` (`run_phase1.sh`): integrity check, index, features, relation detection, grouped split, leakage audit, label review, statistics report. Details: `DATASET_AUDIT.md`.
- Split manifests: `ml/datasets/manifests/`.
- ML tests: `ml/tests/` (19).
- Xcode: app plus unit-test (Swift Testing) and UI-test (XCUITest) targets; shared `AEGIS` scheme.

## Under development
- Phase 2 training (`ml/training/`): shared data/model module, `train.py`, identical configs for MobileNetV3-Large and EfficientNet-B0, `run_phase2_training.sh` (Terminal), `verify_runs.py`. Verified on synthetic data only (`ml/tests/test_phase2_training.py`, 11 tests incl. run-script argument parsing); **no real training run yet**.

### Running Phase 2 training (Terminal only)
`cd ~/Desktop/AEGIS && ml/training/run_phase2_training.sh` — pre-flight checks (dataset readable, MPS, source integrity, all ML tests, no overwrite), trains both models, then re-verifies integrity and runs `verify_runs.py`. Outputs go to `ml/models/checkpoints/<run>/` (git-ignored) and `ml/reports/phase2/`.

## Planned
- Phases 2–13 per the master prompt. The app UI is still the template `ContentView`.

## Phase 2 results so far
- MobileNetV3-Large: best epoch 2/6, val loss 0.0071, 25.7 min. EfficientNet-B0: best epoch 5/9, val loss 0.0053, 92.4 min (`ml/reports/phase2/training_runs.json`).
- Core ML random-input parity: MobileNetV3 fp32 1e-7, fp16 1e-3; EfficientNet fp32 5e-4, **fp16 up to 1.0** (logits up to 116 on noise — overconfident out of distribution).
- Validation evaluation: first Terminal run stalled (480-image forward passes with both models resident → 12.9 GB MPS > 11.8 GB recommended max → swapping). Rewritten as staged, fingerprinted, resumable, memory-bounded evaluation (chunks of 64, one model at a time); synthetic measurement: peak MPS 3.6 GB, ~24/18 img/s (MobileNetV3/EfficientNet, all 15 variants). **Full run still pending** (`ml/evaluation/run_phase2_eval.sh val`).
- EfficientNet-B0 is numerically batch-size-sensitive on out-of-distribution noise (Δp up to 0.05 CPU / 0.26 MPS; MobileNetV3 ≤ 1e-6); both are batch-invariant on in-domain inputs. Forward batch sizes are recorded per stage.
- Mac latency (not iPhone): Core ML fp16 all-units 0.42 ms (MobileNetV3) vs 0.52 ms (EfficientNet); CPU-only fp32 2.6 vs 5.2 ms (`ml/reports/phase2/latency.json`).

## Blockers / open issues
| # | Issue | Impact |
|---|---|---|
| 1 | Bundle ID is the **temporary placeholder `local.aegis.dev`** (simulator only) | Must be replaced before device signing or distribution |
| 2 | No Apple Developer team, signing identity or paired iPhone | Blocks on-device acceptance criteria |
| 3 | Commercial-use clearance of the dataset **pending** (Kaggle copy unverified; original CC BY 4.0) | Blocks commercial release |
| 4 | `xcodebuild test` from the agent shell fails with `IDEPseudoTerminalDomain` "Pseudo Terminal Setup Error"; the same tests pass in Xcode | CLI/CI test runs need checking on another shell or CI runner |
| 5 | coremltools 9.0 is tested only up to PyTorch 2.7; the env uses 2.15 | Possible Phase 3 export issues. To be investigated separately before Phase 3 (e.g. an isolated export venv); no dependency changed without approval |
| 6 | No external test set (e.g. SDNET2018) | Test metrics will be optimistic for field use |
| 7 | The Xcode agent's sandbox blocks reads of `~/AEGIS_data` (open/read hangs; metadata works). Project- and Xcode-level `sandbox.filesystem.allowRead` settings had no effect and were removed | Training/evaluation on real data must run from Terminal; agent can only run synthetic-data tests and verify outputs |
