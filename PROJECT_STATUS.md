# AEGIS — Project Status

Repo: `~/Desktop/AEGIS` · Updated: 2026-11-21

| Phase | Status |
|---|---|
| 0 Environment & dataset assessment | Complete (`2b2108b`) |
| 1 Dataset cleaning & preparation | Complete — migrated from `~/Developer/AEGIS`, re-verified here |
| Project configuration (iOS 17, iPhone/iPad, Swift 6, test targets) | Complete |
| 2 Model training & evaluation | **Not started — awaiting approval** |
| 3–13 | Not started |

## Implemented
- Dataset pipeline `ml/preprocessing/` (`run_phase1.sh`): integrity check, index, features, relation detection, grouped split, leakage audit, label review, statistics report. Details: `DATASET_AUDIT.md`.
- Split manifests: `ml/datasets/manifests/`.
- ML tests: `ml/tests/` (19).
- Xcode: app plus unit-test (Swift Testing) and UI-test (XCUITest) targets; shared `AEGIS` scheme.

## Under development
- None.

## Planned
- Phases 2–13 per the master prompt. The app UI is still the template `ContentView`.

## Blockers / open issues
| # | Issue | Impact |
|---|---|---|
| 1 | Bundle ID is the **temporary placeholder `local.aegis.dev`** (simulator only) | Must be replaced before device signing or distribution |
| 2 | No Apple Developer team, signing identity or paired iPhone | Blocks on-device acceptance criteria |
| 3 | Commercial-use clearance of the dataset **pending** (Kaggle copy unverified; original CC BY 4.0) | Blocks commercial release |
| 4 | `xcodebuild test` from the agent shell fails with `IDEPseudoTerminalDomain` "Pseudo Terminal Setup Error"; the same tests pass in Xcode | CLI/CI test runs need checking on another shell or CI runner |
| 5 | coremltools 9.0 is tested only up to PyTorch 2.7; the env uses 2.15 | Possible Phase 3 export issues; may need a pinned older torch for export |
| 6 | No external test set (e.g. SDNET2018) | Test metrics will be optimistic for field use |
