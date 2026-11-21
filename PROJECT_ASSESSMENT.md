# AEGIS — Phase 0 Project Assessment

Date: 2026-11-21 · Repo: `~/Desktop/AEGIS` (fresh template, commit `ebc1ed0`) · Status: **Phase 0 complete and approved**; current status in PROJECT_STATUS.md

## 1. Environment

| Item | Value |
|---|---|
| Machine | Apple M4, 10 cores, 16 GB RAM |
| macOS | 27.2.1 (26B131) |
| Free disk | 123 GB of 228 GB |
| Xcode / SDK | Xcode 27.2 (27B52); iOS 27.2 + iOS Simulator 27.2 |
| Swift | 6.4.2 |
| Python | System 3.9.6 (no ML packages). `uv` 0.13.9 and a uv-managed Python 3.12.16 are installed in the user account |
| Simulators | 12 iPhone/iPad simulators (iPhone 17/17e/18 Pro/Air/Duo, iPad mini, iPad Pro 13") |
| Physical device | **None paired** |
| Signing team | Not set |
| iCloud Desktop sync | Off (disabled 2026-11-21 15:48); the repo is local |

## 2. Repository

Fresh Xcode 27 SwiftUI template: `AEGISApp.swift`, "Hello, world" `ContentView.swift`, asset catalog, `project.xcproj` with a folder-synchronised `AEGIS/` group. No tests, no `.gitignore`.

| Setting | Phase 0 value | Applied (2026-11-21) |
|---|---|---|
| Deployment target | iOS 27.2 | iOS 17.0 |
| Device family / platforms | 1,2,7 (incl. visionOS, macOS) | 1,2 — iPhone and iPad only |
| Swift language mode | 5.0 | 6.0 |
| Bundle ID | `MIT.AEGIS` | `local.aegis.dev` — **temporary placeholder; must be replaced** |
| Test targets | none | AEGISTests (Swift Testing), AEGISUITests (XCUITest) |

**Prior work exists elsewhere:** an earlier session's repo at `~/Developer/AEGIS` (branch `phase/0-assessment`, mostly uncommitted) contains a completed Phase 1 dataset pipeline (deduplication, leakage-aware split, label review, 15 passing tests). It was migrated into this repo after verification (see DECISIONS.md D-005).

## 3. Dataset Inventory

Source: `~/Downloads/archive.zip`, 260,701,079 bytes, SHA-256 `8dd3c525…8ce170`. Read-only extracted copy: `~/AEGIS_data/raw/kaggle_archive/archive/` (outside the repo). All 40,000 files match the zip CRCs and the stored SHA-256 fingerprint.

| Folder | Files | Format | Dimensions | Exact duplicates |
|---|---|---|---|---|
| `Negative` (no crack) | 20,000 | JPEG baseline, RGB | 227×227 (all) | 1,282 redundant copies |
| `Positive` (crack) | 20,000 | JPEG baseline, RGB | 227×227 (all) | 316 redundant copies |

- There are no other files: no annotations, CSV/JSON/XML or label maps. The label is the folder name only. `__MACOSX` resource forks are ignored.
- 0 corrupt or truncated files. 0 exact duplicates with conflicting labels.
- After removing exact copies: 18,718 no-crack and 19,684 crack images, which is balanced.
- Audit: `ml/reports/phase0_dataset_audit.json`, produced by `ml/preprocessing/audit_dataset.py`.

## 4. Licensing

| Source | Licence statement |
|---|---|
| Kaggle `arunrk7/surface-crack-detection` v1 (matches archive timestamps) | "Data files © Original Authors" |
| Original: Özgenel (2019), Mendeley Data, DOI 10.17632/5y9wdsg2zt.2 | CC BY 4.0 |

**Commercial-use clearance: PENDING.** CC BY 4.0 would allow commercial use with attribution, but the Kaggle copy has not been verified as an unmodified copy of the original, and no legal review has been done.

## 5. Compatibility Assessment

| Task | Supported? |
|---|---|
| A. Binary classification (crack / no crack) | **Yes — only option** |
| B. Object detection | No (no boxes; none will be fabricated) |
| C. Segmentation | No (no masks) |
| Corrosion, deterioration, missing components | **No data** |

Known data issues (measured in the earlier session's analysis; to be re-confirmed in Phase 1):
- **Hidden copies.** The Kaggle text says there are no flips or rotations, but there are thousands of pixel-verified re-encoded copies, left-right and top-bottom mirrors, 180° rotations, and overlapping shifted crops. 55% of images belong to related groups, so a random split would leak heavily.
- **Unknown source photos.** The ~40k crops come from 458 photos at one site. Source IDs are not recoverable.
- **Label noise** concentrates in hairline cracks labelled "no crack".
- **Shortcut risk.** No-crack crops are much smoother and brighter, so a model may learn texture rather than cracks.
- **Domain shift.** Close-up concrete from one campus; field photos will perform worse. An external test set is needed for real-world claims.

## 6. Proposed ML Architecture
- **Model:** ImageNet-pretrained MobileNetV3-Large (baseline: EfficientNet-B0), 224×224, 2 classes, fine-tuned with PyTorch on MPS.
- **Data split:** leakage-aware, grouped train/val/test (70/15/15). Selection uses validation metrics only. Reports cover per-class precision/recall/F1, confusion matrix, ROC/PR, calibration, and results with and without uncertain labels.
- **Export:** Core ML `.mlpackage` with `ImageType` input and normalisation baked in, classifier labels, and version/threshold metadata. Includes a PyTorch-to-Core ML parity test and a model card.
- **In-app localisation:** tiled whole-photo inference shown as a per-tile probability grid, labelled "tile-level classification" (never "detection").
- **Folders:** `ml/{datasets,preprocessing,training,evaluation,export,models,reports}`. Raw data stays outside the repo.

## 7. Proposed iOS Architecture
- **App structure:** SwiftUI + MVVM (`@Observable`), Swift 6 concurrency, dependency injection through an app environment container.
- **Persistence:** SwiftData entities (Organization, User, Asset, Inspection, InspectionObservation, DefectDetection, Evidence, LocationRecord, CorrectiveAction) with UUIDs, timestamps, status enums and sync metadata, accessed through repositories. Images are stored as files, not in the database.
- **Services:**
  - camera: AVFoundation actor;
  - classification: `DefectClassifier` protocol, implemented with Vision/Core ML; model metadata is read at runtime so the model is swappable;
  - location: Core Location, optional;
  - PDF: UIGraphicsPDFRenderer + PDFKit preview + ShareLink;
  - sync: `SyncService` protocol, explicitly "not configured" until a backend exists.
- **Verification:** AI output (class, confidence, model version) is stored separately from the inspector's verdict, severity and notes.

## 8. Missing Dependencies / Blockers

| # | Item | Blocks |
|---|---|---|
| 1 | Project venv with torch, torchvision, coremltools, Pillow, scikit-learn, imagehash, pytest (uv + Python 3.12 already installed) | Phases 1–3 |
| 2 | Licence confirmation / commercial clearance | Commercial release |
| 3 | Apple Developer team, paired iPhone, owned bundle ID | On-device acceptance |
| 4 | Data for other defect types (optional) | Additional categories |
| 5 | External crack test set, e.g. SDNET2018 (recommended) | Honest field-performance claims |

## 9. Roadmap and Immediate Next Actions

Phases 0–13 as specified in the master prompt.

Next actions after approval:
1. **Decide on the prior Phase 1 work in `~/Developer/AEGIS`:** (a) import it into this repo, or (b) rebuild Phase 1 here from scratch.
2. Apply project settings (iOS 17.0, device family 1,2, Swift 6, test targets, bundle ID).
3. Create the project venv and begin Phase 1.
