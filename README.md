# Classifying Illustrated Maps

DATASCI 281, Fall 2026 - Cheyenne Tsai, Cierra Jagan, Leona Yung, Siddharthen Sridhar

We classify the geographic scale of maps scanned from fiction published 1800-1928:

| Class | Label | Examples | Images | Distinct maps |
|---|---|---|---|---|
| 0 | Small | estates, buildings, floor plans | 210 (8%) | 169 (9%) |
| 1 | Medium | cities, towns | 553 (21%) | 354 (18%) |
| 2 | Large | regions, countries, continents | 1,859 (71%) | 1,417 (73%) |

"Images" counts every scan in the dataset. "Distinct maps" (1,940) is what's left after dropping excluded scans and merging duplicate scans of the same map (see [Preprocessing](#1-preprocessingipynb)).

Dataset: "Castles, Battlefields, and Continents" (Bax, Mimno, and Wilkens, 2025) - [data on eCommons](https://ecommons.cornell.edu/items/6d470f13-bac5-4b0e-94f2-4eac93d677cb), [paper](https://doi.org/10.63744/oYbvYsUA743D)

## Setup

```bash
git clone git@github.com:sidsridhar0/281project.git
cd 281project
pip install -r requirements.txt
python scripts/download_dataset.py
```

This downloads about 1.2 GB into `data/ecommons/` (about 2.5 GB on disk, since the zips are kept). It works from any directory. `data/` is in `.gitignore` - never commit it; GitHub rejects files over 100 MB.

| Flag | Effect |
|---|---|
| `--metadata-only` | CSVs only, no images (about 14 MB) |
| `--force` | Re-download files that already exist |
| `--with-models` | Also get `EfficientNet.zip` (1.7 GB) - the paper's map-vs-not-map models, not ImageNet weights. Usually skip. |

If an unzip gets interrupted, delete the half-extracted folder and re-run; otherwise the script skips it. Don't delete the zips to save space - the script checks for them and will download again.

## Pipeline

Run the notebooks in `scripts/` in number order. All of them find the repo root on their own, so they work from any machine.

| Notebook | What it does |
|---|---|
| `0-Cierra_EDA.ipynb` | Image sizes, channels, class balance (optional) |
| `0-Cierra_Duplicate_Check.ipynb` | Finds works scanned more than once, from the MARC metadata (optional) |
| `1-preprocessing.ipynb` | De-duplicates, splits (using the frozen split in `splits/`), pads/resizes/denoises -> `data/processed/` and `manifest.csv` |
| `2-augment.ipynb` | Oversamples the minority classes in train, to 3,070 rows (the main training set) |
| `feature_checkpoint.ipynb` | Proof-of-concept features on three sample maps (see [Features](#features)) |
| `3-simple_model.ipynb` | Baselines (majority class, random guessing), then logistic regression on brightness/ink/color features |
| `4-pretrained_feature.ipynb` | ResNet-50 (ImageNet) embeddings + logistic regression |
| `5-DINOv2.ipynb` | DINOv2 embeddings + logistic regression, compared with ResNet-50 |
| `6-DINOv3.ipynb` | DINOv3 embeddings + logistic regression, compared with DINOv2 and ResNet-50 |
| `7-ablation_augment5000.ipynb` | Ablation: the same four features trained on a 5,001-row train set (more augmentation) vs. the main 3,070 rows |

Re-running `1-preprocessing.ipynb` deletes and rebuilds `data/processed/`, including the augmentation, so run `2-augment.ipynb` again afterwards. Preprocessing takes a few minutes, mostly in the denoising step. Notebooks 4-6 save embeddings in `data/features/` and reuse them only while the manifest and the images they were made from are unchanged; after re-running 1 or 2 they recompute on their own. The results files in `data/results/` record which split and which run of `2-augment` they come from, and later notebooks only use results that match their own.

### The same split on every machine

Duplicate detection hashes every scan, and a different Pillow or OpenCV version, or a different CPU, can nudge a hash by a couple of bits. Near the threshold that changes which scans count as one map, and the greedy split can then shift (two of our runs on different laptops ended up with different val and test sets). So the split is decided once and committed to git in `splits/`:

- **`splits/frozen_split.csv`** - one row per input scan: how it's used (`original`, `rescan` or `unused`), its map (`source_id`), voted label, group and split, plus its pixel size.
- **`splits/frozen_split.json`** - the split fingerprint, the settings that made the split, and the package versions.

How it works:
- **If `splits/` is missing,** `1-preprocessing` computes the split and writes both files at the end. Commit them: `git add splits/ && git commit -m "Freeze the train/val/test split"`.
- **If `splits/` is there (the normal case),** `1-preprocessing` still hashes and splits, for the figures and as a check, then uses the frozen decisions for everything. It prints how far this machine's own result was from the frozen one, which is only information. It stops with an error if the raw download doesn't match the frozen file (missing or extra scans, or different image sizes), or if any image fails to process.
- **To change the split on purpose** (new `EXCLUDE` entries, other thresholds), set `REBUILD_SPLIT = True`, run, commit the new `splits/`, and tell the team.

Every notebook prints a **split fingerprint**, a 10-character hash of which scan is in which split with which label. Same fingerprint = same split, so compare it with your teammates' before comparing results. The results JSON files in `data/results/` record it too.

### 1-preprocessing.ipynb

1. **Labels:** loads the Gemini `Scale` labels and drops the two maps the authors exclude, plus whole books listed in `EXCLUDE_WORKS`: by default a city traffic survey (26 images) that isn't fiction. 2,594 images are left.
2. **Works:** normalizes MARC title + author into a work key, so different libraries' scans of the same novel match. 1,554 scanned volumes collapse to 1,023 works.
3. **Duplicates:** finds scans of the same printed map with a perceptual hash (pHash). 276 maps have 2+ scans (930 images; one map has 47). Each map keeps its largest scan as its "kept scan".
   - **One label per map.** Scale is a property of the printed map, not of a scan, so every row of a map gets the same label: the majority vote of Gemini's labels across all its scans. That covers its kept scan, its rescans, and its augmented copies. Ties go to the kept scan's own Gemini label.
   - Gemini disagreed with itself on 91 of the 276 maps. Its original per-scan labels stay in `duplicates.csv` as `label_original`, with `label_conflict` marking those maps.
   - The vote is only as good as the merge: if two different maps were wrongly merged, one gets the other's label. Check merges with the review tools in section 4.
4. **Split:** scans are linked into groups in three ways (table below). 628 scan pairs fall between the two hash thresholds, and 67 of those near-duplicate links joined groups that would otherwise have been separate, leaving 785 groups; the largest holds 3% of the maps. Groups are split 70 / 15 / 15, so a group never spans two splits, and the class mix stays about equal across splits.
5. **Images:** turns landscape fold-outs to portrait, pads each image (no stretching) to the train median aspect ratio, resizes to 672 x 1024, applies light denoising, and saves a PNG.
6. **Rescans:** other scans of train maps come back as extra training rows ("natural augmentation"): up to 8 per map for Small and Medium, none for Large (`MAX_RESCANS_PER_MAP`). The real variation goes where the data is thin instead of widening the imbalance. Rescans carry no augmentation artifacts, so giving them to only some classes doesn't create a shortcut. Val and test keep exactly one scan per map. This gives 162 rescans: 24 for Small (every extra Small scan that exists) and 138 for Medium.

How scans are linked. Both hash links compare images only, regardless of which book they're from; an author alone is never a link.

| Link | Based on | Effect |
|---|---|---|
| Same map (pHash distance 10 or less, `PHASH_MAX_DIST`) | image | merged into one map with one label; extra scans become train rescans or are dropped from val/test |
| Near-duplicate (distance 11-12, `GROUP_MAX_DIST`) | image | same split only - probably the same map, but not certain enough to merge |
| Same work (title + author) | MARC metadata | same split only - covers different maps from one book, and copies the hash missed |

| Maps per split | Small | Medium | Large | Total |
|---|---|---|---|---|
| train | 118 | 248 | 992 | 1,358 |
| val | 26 | 53 | 213 | 292 |
| test | 25 | 53 | 212 | 290 |

With a frozen split, only the resize, pad and denoise settings change the output; the split and dedup settings below then only affect the review figures. Settings live in the second cell: `REBUILD_SPLIT`, split fractions, `PHASH_MAX_DIST` (duplicate threshold), `GROUP_MAX_DIST` (same-split threshold), `RESCANS_AS_AUGMENTATION`, `MAX_RESCANS_PER_MAP`, `TARGET_HEIGHT`, `ROTATE_LANDSCAPE`, `DENOISE_STRENGTH`, `EXCLUDE_WORKS`. After changing `PHASH_MAX_DIST`, check the merges in section 4: there's a sheet of borderline pairs on both sides of the threshold, and a pager through every merged map, most suspicious first.

### 2-augment.ipynb

- **How many copies:** tops each class up toward the size of the largest one, counting rescans and the largest class's own minimum copies. Copies go first to the maps with the fewest samples, and synthetic copies never take a map past 5 samples. A map with more rescans than that keeps them but gets no synthetic copies.
- **Large gets copies too:** every class, Large included, gets copies for at least 25% of its maps. Otherwise augmentation artifacts would only appear in Small and Medium and become a shortcut for predicting them.
- **Transforms:** all scale-preserving. Flips, a tilt of up to 2 deg (more would push floor-plan walls out of the 0/90 deg HOG bins that identify Small), zoom of up to 7%, shift of up to 4%, contrast and brightness. No big zooms, since how zoomed-in a map looks is what we're classifying.
- **Safe to re-run:** the previous augmentation is replaced, never added to. The split never changes here; the notebook checks the split fingerprint before and after.

With the frozen split (the numbers above), the train set is:

| Train rows | Small | Medium | Large | Total |
|---|---|---|---|---|
| original (kept scans) | 118 | 248 | 992 | 1,358 |
| rescan | 24 | 138 | 0 | 162 |
| augmented | 448 | 854 | 248 | 1,550 |
| **total** | **590** | **1,240** | **1,240** | **3,070** |

Medium and Large finish even. Small stops at 590: it has only 118 train maps, each capped at 5 samples, and no Small map had more than 4 extra scans. Use `class_weight="balanced"` in the classifiers to cover the rest.

**The 5,001-row ablation.** On 11/12 we tried growing train to 5,001 rows, equal per class (Vasha's suggestion): 1,667 rows per class, about 14 samples per Small map, tilts up to 5 deg, plus gamma and paper warmth. It didn't score better in notebooks 3 or 4 (ResNet-50 test macro-F1: 0.481 with 3,070 rows, 0.461 with 5,001), and it moved the models' over-prediction from Medium to Small. So 3,070 rows stay the main training set, and `7-ablation_augment5000.ipynb` reports the larger set as an ablation: it builds its own copies in `data/processed/ablation/` (never touching `manifest.csv` or `train_aug/`), re-tunes every feature on both train sets with the same code, and compares them with paired tests on the same test maps. The notebooks as they were run on 5,001 rows (outputs included) are at commit `82e58be`.

**Ablation result (11/27 run, simple features, ResNet-50, DINOv2):** no feature improved reliably - no paired 95% interval for test macro-F1 excludes 0 (simple -0.002, ResNet-50 -0.019, DINOv2 +0.050, interval -0.004 to +0.111). Every model predicted Small far more often (for 25 Small test maps: 12 -> 105, 18 -> 42, 26 -> 46), and two-step errors rose (29 -> 91, 20 -> 44, 22 -> 35). DINOv2's test gain comes with a lower val score at every PCA size, and settings are chosen on val, so it doesn't change the main train set. DINOv3 joins the comparison once `6-DINOv3` has been run on 3,070 rows.

### Features

`feature_checkpoint.ipynb` is a proof of concept on three sample maps:
- **HOG:** axis alignment - walls are 0 or 90 deg, coastlines aren't.
- **LBP:** texture entropy - empty rooms vs. hatching and stipple.
- **Hough lines + Harris corners:** the fraction of horizontal/vertical lines, and corner density.

It reads `data/samples/woman_in_the_alcove.jpg`, `colonel_jacques.jpg`, and `treasure_island.jpg`. These aren't in git (`data/` is ignored), so get them from Sid. `feature_checkpoint.pptx` holds the checkpoint slides.

## Data layout

```
data/ecommons/                                         raw download
  final_maps/Bax_LiteratureMaps_final_maps/final_maps/*.jpg    2,622 map images
  Gemini/Bax_LiteratureMaps_Gemini/Gemini_fict-scale_full.csv  labels ("Scale" column: 0/1/2)
  MARC/Bax_LiteratureMaps_MARC/MARC_info_parallel.csv          book metadata (title, author, year)
  CLIP/, non-map_sample/                                       other outputs from the paper

splits/                                                committed to git (see "The same split on every machine")
  frozen_split.csv          one row per input scan: how it's used, its map, label, group and split
  frozen_split.json         split fingerprint, the settings that made it, package versions

data/processed/                                        written by 1-preprocessing and 2-augment
  train/<class>/            kept scan of each train map
  val/<class>/              kept scans only
  test/<class>/             kept scans only
  train_rescans/<class>/    other scans of train maps
  train_aug/<class>/        synthetic copies (<image_id>__augNN.png)
  manifest.csv              one row per image above - the source of truth for labels and splits
  duplicates.csv            every raw image, its duplicate cluster, how it's used, and its group's split
  dedup_review.png          borderline duplicate pairs
  split_summary.csv         maps per split x class
  preprocess_config.json    preprocessing settings, target size and split fingerprint
  augment_config.json       augmentation settings
  ablation/aug5000/         written by 7-ablation_augment5000: its own train_aug/ copies, manifest.csv and config

data/features/              embeddings saved by notebooks 4-6 (and the ablation's extra copies, in ablation/)
data/results/               each notebook's chosen setting, scores and test predictions
data/samples/               three sample maps for feature_checkpoint.ipynb (not in git)
```

## Loading the processed data

Load images through `manifest.csv`, not by folder: the training set is spread across `train/`, `train_rescans/`, and `train_aug/`.

```python
from pathlib import Path
import pandas as pd

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / ".git").exists())  # repo root
PROC = ROOT / "data" / "processed"

m = pd.read_csv(PROC / "manifest.csv", keep_default_na=False)
m["full_path"] = m["path"].map(lambda p: PROC / p)  # "path" is relative to data/processed/

train = m[m["split"] == "train"]       # all variants - train classifiers on this
val = m[m["split"] == "val"]           # one scan per map
test = m[m["split"] == "test"]         # one scan per map
maps = m[m["variant"] == "original"]   # one row per map - PCA, t-SNE, dataset plots
```

| `variant` | Splits | What it is |
|---|---|---|
| `original` | all | The kept scan of each map - exactly one per map |
| `rescan` | train | Another library's scan of a train map |
| `augmented` | train | A synthetic copy, from `2-augment.ipynb` |

Other useful columns:
- `label` (0/1/2) and `label_name`: the map's majority-vote label, the same on every row of that map
- `source_id`: the map's kept scan, the same for all of that map's rows
- `group_id`: use with `GroupKFold` if you cross-validate inside train
- `fictionality`: real or fictional place, from Gemini
- `n_scans`: how many scans of this map the raw data had
- `label_conflict`: whether those scans got different Gemini labels
- `aug_params`: the transforms applied to an augmented copy

Fit anything learned from data (scalers, PCA) on the train split only.

### 3-simple_model.ipynb

Asks whether features that say nothing about what is drawn (brightness, amount of ink, color) predict scale any better than guessing.

**Part 1 - baselines (no features).** Both learn only the class mix, from one row per train map, since the full train split is rebalanced. They have nothing to tune, so they are scored on val and test directly.
- **Majority class:** always predicts Large. About 73% accuracy but only about 0.28 macro-F1, since Small and Medium score 0.
- **Random guessing** in proportion to the real class mix, averaged over 1,000 random runs: about 0.33 macro-F1, with 95% of runs between about 0.28 and 0.39 on test. This is the bar a model has to clear.
- Don't fit `DummyClassifier(strategy="most_frequent")` on all train rows: augmentation ties Medium with Large (1,240 rows each), the tie goes to the first class, and it predicts Medium.

**Part 2 - logistic regression (no hidden layers) on simple features**, no edges or texture.
- **Features tried:** `pixels_32` (32 x 48 thumbnail), `hist_norm` (brightness histogram after contrast-stretching), `ink` (Otsu ink fraction, overall + 6 x 4 grid), `color` (saturation beyond the paper's tint), and `combo` (hist_norm + ink + color, 76 numbers).
- **Tuning:** feature, class weighting (none or `balanced`) and C, all chosen on the validation set; test used once at the end. Picking the best of 130 settings on one val set can be optimistic.
- **Results (11/4 run):** `combo`, no class weighting, C = 0.22. Balanced weighting lost for every feature (best: 0.31 on val). Val macro-F1 0.376, test macro-F1 0.385 (bootstrap 95% CI 0.33 - 0.44), test accuracy 61%. That is at the top edge of the random-guessing range: only about 4% of random runs score that high, so it is a weak signal at best.
- **Per class (test F1, model vs. random guessing):** Medium 0.36 vs 0.18 - nearly all of the edge, likely because city maps carry the most ink. Large 0.74 vs 0.73, no better than guessing. Small 0.05 vs 0.08, worse (1 of 25 correct): floor plans differ in structure (straight walls, right angles), which these features can't see. Structure-based features (HOG, LBP, lines) are what should separate them.
- **With 5,001 training rows (ablation, 11/12 run):** `ink` was chosen and scored 0.383 on test, the same macro-F1, but the model over-predicted Small instead (105 Small predictions for 25 Small maps, accuracy 43%).
- **Cost:** about 30 ms per image, almost all of it computing features; fitting takes under 0.1 s.

Takes several minutes to run, mostly computing features and the 130-fit search.

### Results so far (3,070-row train set, frozen split)

Logistic regression on each feature, tuned on val (one-SE rule for the networks), test scored once. Test has 290 maps (25 Small, 53 Medium, 212 Large).

| Feature (notebook) | Chosen setting | Val macro-F1 | Test macro-F1 (95% CI) | Test macro MAE | CPU ms / image |
|---|---|---|---|---|---|
| Random guessing | - | 0.332 | 0.332 (0.28 - 0.39) | 0.94 | - |
| Simple features (3) | `combo`, C = 0.22 | 0.376 | 0.385 (0.33 - 0.44) | 0.88 | 30 |
| ResNet-50 (4) | PCA 64, C = 1e-4 | 0.473 | 0.481 (0.41 - 0.56) | 0.65 | 149 |
| DINOv2 ViT-B/14 (5) | PCA 16, C = 2.2e-5 | 0.571 | 0.504 (0.43 - 0.58) | 0.58 | 686 |
| DINOv3 ViT-B/16 (6) | not run on 3,070 rows yet | | | | |

- **Paired tests on the same test maps:** ResNet-50 and DINOv2 both beat the simple features (intervals exclude 0). DINOv2 vs ResNet-50 is +0.024 macro-F1 (95% -0.037 to +0.088): not reliable on test, though DINOv2 scores higher on val (0.571 against 0.473).
- **Errors:** both networks over-predict Medium (about 105 predictions for 53 Medium maps, mostly Large maps called Medium), since Medium has as many training rows as Large. Correcting the class mix after training doesn't help (section 13 of notebooks 4 and 5).
- **Labels:** 40-50% of each network's most confident mistakes look like label errors (country maps labeled Small, city plans labeled Large), and maps with conflicting Gemini labels are right far less often.
- **Generalizability:** DINOv2's test score is 0.067 below its val score (about two val SEs); ResNet-50's is 0.008 above.

## Notes

- **Split by group, not by image.** Many novels were scanned more than once (Treasure Island has 23 copies), and collected editions reprint the same maps under other titles. Grouping by work, by duplicate map, and by near-duplicate keeps every copy in one split, which is what prevents train/test leakage. Stratification only balances the class mix; dedup only controls how much each map counts.
- **The labels come from Gemini, not human annotators.** For 91 of the 276 maps with several scans (33%), Gemini gave different scans different labels. We use the majority vote, but this is real label noise and a limitation to discuss. `duplicates.csv` and the manifest's `label_conflict` column flag these maps.
- **Book IDs:** the book ID is the filename prefix before the page number, e.g. `000001112276` in `000001112276_00000151.jpg`.
- **Very large images:** a few fold-out maps are over 100 megapixels. Pillow warns about them as possible "decompression bombs"; the notebooks turn that guard off, since this is a trusted dataset.

## Repo contents

- `scripts/download_dataset.py` - downloads and unzips the dataset
- `scripts/0-Cierra_EDA.ipynb` - image sizes, channels, class balance
- `scripts/0-Cierra_Duplicate_Check.ipynb` - finds works scanned multiple times, using the MARC metadata
- `scripts/1-preprocessing.ipynb` - de-duplication, grouped split, resizing -> `data/processed/`
- `scripts/2-augment.ipynb` - minority-class augmentation of the train split (3,070 rows)
- `splits/` - the frozen train/val/test split (committed, so every machine uses the same one)
- `scripts/feature_checkpoint.ipynb` - proof-of-concept HOG, LBP, and line/corner features
- `scripts/feature_checkpoint.pptx` - feature checkpoint slides
- `scripts/3-simple_model.ipynb` - baselines (majority class, random guessing) and simple-feature logistic regression
- `scripts/4-pretrained_feature.ipynb` - ResNet-50 embeddings + logistic regression
- `scripts/5-DINOv2.ipynb`, `scripts/6-DINOv3.ipynb` - DINOv2 / DINOv3 embeddings + logistic regression
- `scripts/7-ablation_augment5000.ipynb` - ablation: 5,001 vs. 3,070 training rows, for all four features
