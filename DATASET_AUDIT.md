# AEGIS — Dataset Audit (Phase 1)

Date: 2026-11-21 · Dataset: `surface_crack_v1` · Status: **prepared; not yet used for training**

All numbers below come from committed outputs in `ml/reports/phase1/` and `ml/datasets/manifests/`.
Reproduce with `ml/preprocessing/run_phase1.sh`.

## 1. Provenance and licence

| Item | Finding |
|---|---|
| Downloaded file | `archive.zip`, 260,701,079 bytes, SHA-256 `8dd3c525d520cbeb0e84e03db53a2913352ed874be089f1543d118541c8ce170` |
| Kaggle listing | `arunrk7/surface-crack-detection` v1 ("Surface Crack Detection", Arun Pandian R), last updated 2019-11-13 (matches the archive's file timestamps). Metadata snapshot: `ml/datasets/provenance/kaggle_dataset_metadata_2026-11-21.json` |
| Kaggle licence field | **"Data files © Original Authors"**; Kaggle does not state its own licence |
| Original source cited by Kaggle | Özgenel, Ç.F. (2019), *Concrete Crack Images for Classification*, Mendeley Data v2, DOI 10.17632/5y9wdsg2zt.2. That page lists **CC BY 4.0** |
| Required attribution | Özgenel, Ç.F. (2019), Mendeley Data, DOI 10.17632/5y9wdsg2zt.2; Özgenel & Gönenç Sorguç, "Performance Comparison of Pretrained CNNs on Crack Detection in Buildings", ISARC 2018 |
| **Commercial-use clearance** | **PENDING.** The Kaggle copy defers to the original authors; the original is CC BY 4.0. It has not been verified that the Kaggle files are an unmodified copy of Mendeley v2, and no legal review has been done. Do not ship a commercial build on this basis until cleared. |

## 2. Source integrity

- 40,000 extracted files match the CRC32 and size recorded in the original zip (`source_integrity.py fingerprint`).
- Per-file SHA-256 fingerprint: `ml/datasets/source_fingerprint.csv`. Re-verified after all Phase 1 steps: unchanged.
- The raw directory `~/AEGIS_data/raw/kaggle_archive/` is outside the repo and set read-only (`chmod -R a-w`). Nothing in Phase 1 writes to it.

## 3. Content statistics

| | Negative → `no_crack` | Positive → `crack` |
|---|---|---|
| Source files | 20,000 | 20,000 |
| Format | JPEG baseline, RGB, 227×227 (100%) | same |
| Corrupt/truncated | 0 | 0 |
| Exact duplicate files excluded | 1,282 | 316 |
| **Working-set images** | **18,718** | **19,684** |
| Mean RGB | (186.5, 181.2, 172.9) | (168.2, 163.2, 154.8) |
| Mean per-image pixel std | ~8.8 | ~31 |

No exact duplicate has conflicting labels. Annotations are **folder labels only** (no boxes or masks), so the
data supports binary image classification only.

**Shortcut risk:** `no_crack` crops are much smoother and somewhat brighter than `crack` crops. A model may learn
"high contrast / dark line ⇒ crack". Real negatives with joints, stains, formwork lines, shadows or rough
texture are under-represented.

## 4. Hidden duplicates and source relationships

The Kaggle description says "no data augmentation in terms of random rotation or flipping". **The data does contain
flipped and rotated copies.**

| Relation (pixel-verified) | Method | Verified pairs |
|---|---|---|
| Re-encoded identical crop | pHash ≤ 8 under identity, grey MAE ≤ 5 | 5,135 |
| Left–right mirror | same, after flip | 3,240 |
| Top–bottom mirror | same, after flip | 3,251 |
| 180° rotation | same, after rotation | 491 |
| 90°/270° rotation, transpose | tested | 0 |
| Overlapping shifted crop | top-10 embedding neighbours → phase-correlation shift → overlap ≥ 25% of crop and NCC ≥ 0.80 | 11,492 |

How the thresholds were set (evidence in `relations_summary.json` and `review_sheets/explore_*.jpg`):
- **Copies:** true copies have grey MAE ≈ 1–3; unrelated images ≥ ~11 even at small hash distances. Threshold 5 sits in the empty gap.
- **Overlaps:** overlap-region NCC is bimodal: 11,242 pairs ≥ 0.95, 42 in 0.85–0.90, then a falling tail. Visually confirmed overlaps exist down to ~0.87. No MAE bound: same-crack pairs with exposure change have MAE 6–25 but NCC ≥ 0.8. MAE alone was rejected because flat no-crack surfaces score low MAE without overlapping.

**Source-photo reconstruction — what could and could not be done**
- **Tile adjacency:** about 4,700 crops per direction had a border that continued smoothly into another crop. Visual review showed these were **mirror images**. After excluding verified copies, 81 candidates remained, and the reviewed samples were coincidental. **Tile layout of the 458 source photos cannot be reconstructed.**
- **Filename order:** `Negative` filenames are shuffled: similarity is flat at every index gap (0.688). `Positive` filenames keep partial source order: gap 1 → 0.744, gap 500 → 0.555 (random 0.539). This signal is too weak to recover source boundaries; it is used only to evaluate clustering (§5).
- **Non-overlapping crops of the same photo** cannot be verified at pixel level; see residual risks.

## 5. Grouping and split methodology

1. **Verified groups:** connected components of all pixel-verified relations. 22,825 groups: 17,381 singletons; 21,021 images (55%) in multi-image groups; largest 60. No group mixes labels.
2. **Scene clusters** (proxy for same-photo relationships): size-weighted k-means (k = 250) over verified-group means of [PCA-32 ImageNet ResNet-50 embedding + 2.0 × standardised colour statistics]. Each verified group lies inside one cluster.
   - Evaluated on 15,274 filename-adjacent positive pairs: 19.7% are co-clustered, versus 0.8% of random pairs.
   - This is the highest rate among the settings tested except k = 100 (24%), which left only 37 clusters for the test split. Most true same-photo pairs are therefore probably **not** captured by clustering.
3. **Split:** `StratifiedGroupKFold` (20 folds, groups = scene clusters, stratified by label, seed 20261121). Folds 0–2 → test, 3–5 → val, 6–19 → train.

| Split | Images | crack | no_crack | crack % | Scene clusters | Verified groups |
|---|---|---|---|---|---|---|
| train | 26,887 (70.0%) | 13,805 | 13,082 | 51.3 | 175 | 15,943 |
| val | 5,801 (15.1%) | 2,919 | 2,882 | 50.3 | 38 | 3,481 |
| test | 5,714 (14.9%) | 2,960 | 2,754 | 51.8 | 37 | 3,401 |

Manifests (stable IDs: `image_id` = `img_` + first 16 hex of the content SHA-256; `file_id` = class prefix + filename):
`file_index.csv` (all 40,000 files), `split_manifest.csv` (38,402 working images), `excluded_files.csv` (1,598 exact duplicates), `groups.csv`, `relations.csv`.

## 6. Leakage audit (`leakage_audit.json`)

| Test split vs train | Naive random image split | AEGIS grouped split |
|---|---|---|
| Median nearest-train cosine | 0.938 | 0.874 |
| Test images with a train neighbour ≥ 0.95 | 1,930 | 698 |
| Test images with a train neighbour ≥ 0.99 | 144 | 0 (max 0.978) |
| Closer to train than to own split (other group) | 90.2% | 40.7% |
| Verified groups crossing splits | 1,999 | 0 |

**Remaining leakage risks (not eliminated):**
- Non-overlapping crops of the same source photo/surface can sit in different splits. The closest cross-split pairs are plain concrete crops of very similar, possibly identical, surfaces (`review_sheets/leakage_top_cross_split.jpg`).
- Overlap detection only tested each image's 10 nearest embedding neighbours. Overlaps outside that set, or overlaps combined with a flip, may be missed.
- All 458 source photos come from one campus (METU), so even a perfect split cannot measure generalisation to other structures, cameras or materials. An **external test set** is still required for any field-performance claim.

Test-set metrics from this split should be read as **optimistic upper bounds** for field use.

## 7. Label quality

**Automated flag (no training):** `knn_disagreement` = share of an image's 10 nearest neighbours from *other* verified groups that carry the opposite label (frozen ImageNet ResNet-50 features). 157 images score ≥ 0.5 (`label_flags.csv`).

**Blind visual review:** 280 images were shuffled together without labels: 100 random per class plus the 40 top-flagged per class. Each was judged crack / no_crack / unclear before unblinding.
**Reviewer: Claude (AI assistant), not a qualified engineer.** The sheets (`review_sheets/label_review_*.jpg`) and judgements (`ml/datasets/review/`) are committed so a human can re-check them.

| Sample | n | Disagree | Unclear | Disagree rate (95% Wilson) |
|---|---|---|---|---|
| Random `crack` | 100 | 0 | 1 | 0% (0–3.7%) |
| Random `no_crack` | 100 | 0 | 4 | 0% (0–3.7%) |
| Top-flagged `crack` | 40 | 0 | 2 | 0% (0–8.8%) |
| Top-flagged `no_crack` | 40 | **10** | 14 | **25% (14–40%)** |

- In random samples the clear label-error rate is below ~3.7% per class (95% upper bound). The point estimate is 0; a true rate of 0 is not claimed.
- Errors concentrate in **hairline cracks labelled `no_crack`**, and the automated flag is effective at finding them.
- "Unclear" items include fibres/threads, paint edges, stains and spalls. These are inherently ambiguous for a binary label.
- **No labels were changed.** `uncertain_labels.csv` records 10 reviewed disagreements (5 train, 5 val), 21 reviewed unclear and 88 unreviewed auto-flags.

## 8. Reproducibility

- Seeds, thresholds and ratios: `ml/datasets/config/phase1.yaml`. Pinned packages: `ml/requirements.lock.txt` (Python 3.12, PyTorch 2.15.0, torchvision 0.29.2).
- Verified: `build_index`, `detect_relations` (from stored features) and `group_and_split` regenerate byte-identical outputs. Recomputed embeddings for a 64-image subset match the stored ones within 1e-3.
- Migration to `~/Desktop/AEGIS` (2026-11-21): the fingerprint regenerated from the zip matches; `group_and_split`, `label_noise summarize`, `leakage_audit` and `dataset_report` regenerate identical outputs in the new repo. The one exception is the leakage review-sheet path, which was stale (`.png`) in the old repo and is now correct (`.jpg`). 19 tests pass (`ml/tests`); a deliberate-corruption check showed the isolation, threshold and duplicate tests fail on bad manifests.
- Not verified: a full end-to-end recomputation of all 38,402 embeddings (≈18 min on MPS). Small floating-point differences there could in principle move borderline neighbours.
