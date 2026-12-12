# Dark Fleet (ML Challenge Round 2) - TEAM RED

Per-ship behaviour classification (18 classes) from AIS tracks. Train: Arabian Sea (labelled). Test: Bay of Bengal.
Metric: macro-F1. Final public leaderboard score: **0.3898**.

The competition data is not included in this repository. Place the organiser files
(`*_pings.parquet`, `train_labels.csv`, `vessels.csv`, `ports.csv`, etc.) in the working folder to re-run the scripts.

## Approach

**Features (about 250 per ship, `dfeat.py`)**
- Kinematics: implied vs reported speed, course and heading changes, turn rate, navigation-status mismatches, position jumps, gaps (count, length, location).
- Reception: satellite / terrestrial share, class B share, terrestrial reception far from shore, signal strength vs expected curve.
- Drift: course and speed relative to the current.
- Geography and side tables: distance to ports and anchorages, protected-zone point-in-polygon tests, fishing-sector and licence matching (gear, dates), registry history, port calls, vessel table.
- Geometry: bounding box, radius of gyration, straightness, windowed cumulative turning (circles for purse seining).
- Pair features: ships are put in 30-minute buckets and ships within 3 km are matched; each ship keeps its best partner (contact count, distance, both-slow share, partner type and length).

**Validation for a new sea**
- 5 folds built from latitude quintiles of the ships' median position, not a random split.
- Training uses the original tracks plus 3 degraded copies (`degrade.py`: Gilbert-Elliott dropout fitted to the Bay of Bengal gap statistics); validation uses a degraded copy of the held-out ships.
- Sea-specific features (reception mix, depth, distance to shore, size dimensions) are removed in the "mild" feature set; the "full" set keeps them. Both are used in the ensemble.

**Models**
- LightGBM (class-balanced, shallow trees, strong column subsampling) and one XGBoost model.
- Noisy labels: rows where the out-of-fold model is more than 70% confident against the given label get weight 0.1.
- Pseudo-labels: confident predictions on the unlabelled Bay of Bengal tracks are added as extra training rows. Test tracks are never used as training rows.

**Final prediction**
1. Average of 15 LightGBM runs (mild and full feature sets, different seeds and pseudo-label thresholds), 50/50 between the two feature sets.
2. Mix 0.67 LightGBM + 0.33 XGBoost.
3. Pair gate: for ships with fewer than 2 partner-contact buckets, the four pair classes (fuel transfer, catch transshipment, rescue assist, identity swap) are multiplied by 0.5.
4. Per-class log-bias (`bias_final.npy`, scale 0.75), tuned on out-of-fold probabilities and checked by tuning on 4 folds and scoring on the 5th. Biases for a few unstable classes were capped.

## What made the difference

- Per-class bias tuning with a cross-fold check: public 0.3675 to 0.3793.
- Larger ensemble (seeds, mild + full features, XGBoost): public 0.3793 to 0.3898.
- Local out-of-fold macro-F1 (against noisy labels): 0.331 for the first pipeline, about 0.364 for the final blend.

## What did not help

Wider or interpolated partner search for the pair classes, removing vessel-type features, pair-label smoothing, extra features for trawling vs research_survey, EM class-prior shift, and a small MLP (unstable on the test sea).

## Files

| File | Purpose |
|---|---|
| `dfeat.py` | per-ship feature builder and pair features |
| `run_feats.py` | builds `F_<name>.pkl` (optionally on degraded tracks) |
| `degrade.py` | Gilbert-Elliott dropout used to mimic the Bay of Bengal gap pattern |
| `prep.py` | loads feature tables and labels, drops sea-specific columns (also reads `drop_extra.json`) |
| `pipeline.py` | geography-fold CV, noise weights, pseudo-labelling, submission (v1) |
| `pipeline_fast.py` | faster variant (fewer trees, 1 pseudo-label round) |
| `pipeline_s11/s22/s33.py`, `pipeline_p11/p22/p33.py` | seed variants of `pipeline_fast.py` (p* use pseudo-label threshold 0.85) |
| `pipeline_xgb.py` | XGBoost model |
| `drop_extra.json` | the 27 sea-specific features removed in the "mild" set |
| `noise_w.npy` | per-row noise weights from `pipeline.py cv` |
| `bias_final.npy` | final per-class log-bias |
| `test_probs_*.npy` | test-set probabilities of each model (inputs to the final blend) |
| `final_pipeline.ipynb` | rebuilds `submission_final.csv` and re-checks the validation numbers |
| `submission_final.csv` | the final upload |

Note: the `test_probs_*.npy` model outputs (about 2 MB each) are not included in this repository. `final_pipeline.ipynb` keeps its saved outputs, which show that the final blend reproduces `submission_final.csv` exactly (0 of 15000 labels differ).

## Run order

See the table in `final_pipeline.ipynb`. In short: `run_feats.py` for train, unlabelled, test and 3 degraded train copies; `pipeline.py cv`;
`pipeline.py submit`; `pipeline_fast.py submit` with and without `drop_extra.json`; the seed variants; `pipeline_xgb.py 0`; then the notebook.
Seeds are fixed in each script. "Mild" vs "full" is decided when a script starts, by whether `drop_extra.json` exists.

## Rules

Only the provided data was used; no external AIS or labelled data, no hand-labelling.
