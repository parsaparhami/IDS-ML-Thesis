# Lab Notebook — ML + Explainable AI Network Intrusion Detection System

## 2026-09-16 — Dataset acquisition

### Objective
Download and verify the CIC-IDS2017 MachineLearningCSV dataset for the bachelor thesis.

### Dataset
CIC-IDS2017 — MachineLearningCSV

Source:
University of New Brunswick / Canadian Institute for Cybersecurity

### Files downloaded

| File | Size (bytes) | SHA-256 |
|---|---:|---|
| Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv | 77123859 | 6FF1580F5F81C0AE28A26F7631721018577F5F7C5E0FEAC28B795FCFE7B411EE |
| Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv | 76906168 | CA1824C51BFBB7B3C72290A11BE04366BA8815878C6A1CC5C44CB1CEE269E99B |
| Friday-WorkingHours-Morning.pcap_ISCX.csv | 58316725 | 53A41C24D570EA83B7AC55B2E94DF94E7A8216AEB80A2AF0246B6BC8BB543000 |
| Monday-WorkingHours.pcap_ISCX.csv | 176927918 | 852C4BEB34EDA186F32561FA79DF7A0747E92E1A6535B01270820DD9FFE17F34 |
| Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv | 83102436 | 6BCDA3857C2504676034E3EA57762D38393CC734CB377A726BD5CB153961B1B5 |
| Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv | 52023263 | D67066211FB1689C78406F1506F4C44704ECB92088353D5C96D96D6474EB819D |
| Tuesday-WorkingHours.pcap_ISCX.csv | 135078995 | 52B8692AE8C7D2ED04671FE2B98335693C0A92C7AB157D8C8B534D6523080851 |
| Wednesday-workingHours.pcap_ISCX.csv | 225166395 | 893C27DC968BF7A8ADEF1689F90BE55CA4A4DC3088FB63D6FF247AC56856DF2A |

### Verification
SHA-256 checksums were calculated for all eight CSV files using PowerShell.

### Notes
The raw dataset files are stored under `data/raw/` and are excluded from Git using `.gitignore`.

The raw PCAP files were not downloaded at this stage.

### Next step
Inspect the structure and contents of the eight CSV files without modifying the raw data.

## 2026-09-19 — Dataset structure and class distribution

### Objective
Inspect the structure and label distribution of the eight CIC-IDS2017 MachineLearningCSV files without modifying the raw data.

### Dataset structure

The eight CSV files contain a total of **2,830,743 flow records**.

The inspected files contain **79 columns**:
- 78 traffic-related features
- 1 target column: `Label`

The features describe characteristics of network flows, including:
- flow duration
- forward and backward packet counts
- byte counts
- packet sizes
- packet timing / inter-arrival times
- TCP flag counts
- packet and byte rates

### Class distribution

| Label | Number of samples |
|---|---:|
| BENIGN | 2,273,097 |
| DoS Hulk | 231,073 |
| PortScan | 158,930 |
| DDoS | 128,027 |
| DoS GoldenEye | 10,293 |
| FTP-Patator | 7,938 |
| SSH-Patator | 5,897 |
| DoS slowloris | 5,796 |
| DoS Slowhttptest | 5,499 |
| Bot | 1,966 |
| Web Attack – Brute Force | 1,507 |
| Web Attack – XSS | 652 |
| Infiltration | 36 |
| Web Attack – SQL Injection | 21 |
| Heartbleed | 11 |

### Observations

The dataset is highly imbalanced. `BENIGN` is by far the largest class, while several attack classes contain very few samples.

The smallest classes are:
- Heartbleed: 11 samples
- Web Attack – SQL Injection: 21 samples
- Infiltration: 36 samples

This class imbalance will need to be considered when designing the evaluation methodology. Accuracy alone will not be sufficient to evaluate the intrusion detection models.

The dataset is also organized by capture day and attack scenario. This structure may be relevant when designing train/test splits and investigating whether random splitting produces overly optimistic results.

### Data integrity

The raw CSV files were inspected without modifying them. Any future cleaning or preprocessing will be performed on derived/processed data rather than the original files.

### Next step
Continue dataset inspection by examining missing values, infinite values, and other data-quality issues before beginning preprocessing.

## 2026-10-02 — Raw data quality pass (P1)

- Row-level NaN/Inf check: 2,867 / 2,830,743 rows (0.10%) contain
  at least one NaN or Inf value across the 78 numeric features.
  Worst file: Wednesday-workingHours.pcap_ISCX.csv (1,297 rows).
  Breakdown by label confirmed all affected rows belong to BENIGN
  or large attack classes (DoS Hulk, PortScan, DDoS, Bot,
  FTP-Patator) -- none fall in Heartbleed, SQL Injection, or
  Infiltration.
  Decision: drop all 2,867 affected rows uniformly. No special
  handling needed for rare classes.

- Fwd Header Length.1: confirmed via .equals() to be an exact
  duplicate of Fwd Header Length in all 8 files.
  Decision: drop Fwd Header Length.1.

- Zero-variance check (per file): 8 columns are constant in every
  one of the 8 files -- Bwd PSH Flags, Bwd URG Flags,
  Fwd Avg Bytes/Bulk, Fwd Avg Packets/Bulk, Fwd Avg Bulk Rate,
  Bwd Avg Bytes/Bulk, Bwd Avg Packets/Bulk, Bwd Avg Bulk Rate.
  Decision: drop these 8 (zero information for any classifier).
  Two further columns -- Fwd URG Flags and CWE Flag Count -- are
  constant in 7/8 files but NOT constant in
  Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv.
  Not dropping yet -- investigating whether this is a genuine
  Infiltration-specific signal or just noise (see next entry).

  - Fwd URG Flags / CWE Flag Count: cross-tab against Label in the
  Infiltration file shows all 315 rows with value 1 are BENIGN;
  all 36 Infiltration rows are 0 on both columns. The variation is
  not attack-related -- it's noise from that day's benign traffic.
  Decision: drop both columns.

Final column drop list (11 total): Fwd Header Length.1,
Bwd PSH Flags, Fwd URG Flags, Bwd URG Flags, CWE Flag Count,
Fwd Avg Bytes/Bulk, Fwd Avg Packets/Bulk, Fwd Avg Bulk Rate,
Bwd Avg Bytes/Bulk, Bwd Avg Packets/Bulk, Bwd Avg Bulk Rate.

## 2026-12-17 - First end-to-end cell (reference configuration)

Code: `src/split.py`, `src/metrics.py`, `run.py`, `configs/ref_rf_group.yaml`; 25 unit tests pass. Reference configuration: duplicates removed, Destination Port dropped (66 features), group-by-five-tuple split, class weights "balanced", Random Forest with 100 trees.

Decisions made:
- Duplicate rule: a row is a duplicate if all 66 features AND the label match an earlier row (first one kept). Rows with identical features but different labels are both kept, so label conflicts stay visible. With Destination Port dropped this removes 594,350 of 2,827,876 rows (21%), leaving 2,233,526. With the port included, only 307,618 rows were feature-duplicates, so the port was separating many otherwise identical flows.
- Split: 60/20/20 train/validation/test. This run is scored on the VALIDATION set only; the test set is not touched until the end.
- Primary metrics are binary (BENIGN vs attack): macro-F1 over the two classes, Average Precision (AP, not trapezoidal PR-AUC), False Positive Rate at True Positive Rate 0.95 (FPR@TPR95), and the 2x2 confusion matrix. A separate multiclass macro-F1 function exists for the secondary 7-class task.

Result (seed 42, stratified 500,000-row subsample, validation set, NOT a reportable result): macro-F1 0.9967, AP 0.9994, FPR@TPR95 3.5e-05, confusion matrix [[84838, 96], [75, 14991]]. Group overlap between train/validation/test: 0. Fit time 17.6 s on 300,000 training rows; inference 0.46 s.

Notes: the group split takes about 640 s on the full data (10.6 s for the random split), so splits must be cached per seed before the many-run stages. Heartbleed lands 11/0/0 in train/val/test under the group split and cannot be evaluated; this is reported, not fixed.

## 2026-12-17 - SHAP integrated into run.py

Code: `src/explain.py` (stratified explanation sample, training-drawn background sample, class-1 interventional TreeSHAP values, mean-|SHAP| ranking), `tests/test_explain.py`, `run.py --explain`. Packages added to requirements.txt: shap 0.51.0, numba 0.68.1, llvmlite 0.50.0, slicer 0.0.8, tqdm 4.70.2.

Design decisions:
- SHAP is computed with `feature_perturbation="interventional"` and `model_output="probability"`: each value is a feature's contribution to the model's attack probability. The additivity test (SHAP values plus the expected value equal predict_proba for class 1, tolerance 1e-6) passes.
- Class 1 is selected by its position in `model.classes_`, never by a fixed column.
- The background sample comes from the training rows only. The explained rows come from the VALIDATION set only, stratified by the binary label. The test set is not used.
- Rankings are saved as `results/runs/<run name>_shap_ranking.csv`; the JSON result has a "shap" section with the actual sizes used.

Observations (seed 42, one run each, validation set, NOT reportable results): validation macro-F1 is unchanged by adding SHAP (0.9922 on 20,000 rows, 0.9967 on 500,000). SHAP took about 32 s for 1,000 explained rows with a background of 100 on the 500,000-row subsample. Top features in both runs are backward packet-length features (Bwd Packet Length Std / Mean, Avg Bwd Segment Size; the larger run also Subflow Bwd Bytes and Init_Win_bytes_backward). Top-5 lists differ between the two runs, but the runs differ in data and sample, so this says nothing yet about stability.

Open items: choose the final background size and explanation sample size (the plan says 5,000 explained rows); check how correlated the Bwd packet-length features are; build cluster-level attributions; run the noise-floor protocol (training seed, background sample, explanation sample, 10 repeats each).

## 2026-12-17 - Noise-floor measurement and go/no-go decision

Code: `src/stability.py`, `tests/test_stability.py` (6 tests), `scripts/noise_floor.py`. Settings: reference configuration (duplicates removed, Destination Port dropped, group split, class weights, Random Forest 100 trees), stratified 500,000-row subsample, split seed 42 (one cached split for all runs), SHAP background 100 training rows, 5,000 explained validation rows, 10 repeats per source. Seeds: training seed 100-109, background 200-209, explanation sample 300-309. Each run: about 160-180 s of SHAP; model fit about 15.5 s.

Results (45 pairs per source; "min" and "p5" are the minimum and 5th percentile over pairs):
- a_training_seed: Spearman mean 0.959, min 0.929, p5 0.942; Kendall mean 0.846, min 0.813; top-10 Jaccard mean 0.903, min 0.818.
- b_background: Spearman mean 0.990, min 0.977; Kendall mean 0.935, min 0.900; top-10 Jaccard 1.0 in all pairs.
- c_explanation: Spearman mean 0.999, min 0.998; Kendall mean 0.988, min 0.980; top-10 Jaccard 1.0 in all pairs.

DECISION (gate criterion from thesis-plan-v2: Spearman consistently above 0.9 under reseeding): GO. The mean-|SHAP| ranking is a usable instrument for comparing configurations. Training seed is the dominant source of noise; the background and explanation samples add almost none, so 100 / 5,000 stay as the settings. The thesis proceeds on the original research question (no pivot to explanation instability).

Limitations to carry into the thesis: single reference configuration; the split seed is fixed, so variation caused by different splits or training subsets is not part of this noise floor; rankings are over 66 individually ranked, partly correlated features (cluster-level attribution still to be done); 500,000-row subsample, not the full data.

Next: review the script, commit, fill and freeze the artefact-criterion thresholds N and X in docs/pre-registration.md from these numbers, then the exploratory sweep.

## 2026-12-17 - Pre-registration thresholds, split comparison and grouping statistics

### Thresholds frozen (pre-registration Amendment 1, commit 29d0fa4)
- N = 12 rank positions: 95th percentile of absolute rank differences between reseeded models of the reference configuration (66 features x 45 pairs = 2,970 differences; median 2, 90th percentile 9, 99th percentile 17, maximum 26). Among the 17 features with mean rank 20 or better, the 95th percentile is 6 (observation only, not used).
- X = 0.06 percentage points of macro-F1: twice the sample standard deviation over seeds 0-9 of the reference configuration (500,000-row subsample, validation set). Per-seed macro-F1 ranged from 99.656 % to 99.758 %, mean 99.7010 %, standard deviation 0.0278.
- Scripts: `scripts/compute_n_threshold.py`, `scripts/compute_x_threshold.py`. No cross-configuration result existed when these were fixed.

### Random vs group split on the real data (seed 42, all 2,827,876 rows, before duplicate removal; `scripts/check_splits.py`, output in `results/split_check.txt`)
- Random stratified split: train 1,696,725 / validation 565,575 / test 565,576 rows (60 / 20 / 20 %). Five-tuple groups shared between train and test: 167,823; train and validation: 168,227; validation and test: 86,864. Took 10.6 s.
- Group split (StratifiedGroupKFold, 5 folds then 4): train 1,696,738 / validation 565,578 / test 565,560 rows. Groups shared: 0 for all three pairs. Took 640.6 s, so splits must be cached for the many-run stages.
- Rare classes (train / validation / test): Infiltration 22/7/7 random, 24/5/7 group; SQL Injection 13/4/4 random, 12/4/5 group; Heartbleed 7/2/2 random, 11/0/0 group. Under the group split all 11 Heartbleed flows are in training, so Heartbleed cannot be evaluated; reported, not fixed.

### Grouping statistics (`identified_flows.parquet`, 67 default features with Destination Port; `scripts/measure_groups.py`, also in `docs/data_preparation_log.md`)
- 1,456,266 distinct five-tuples; 983,760 (68 %) have exactly one flow. Flows per group: median 1, mean 1.94, 90th percentile 2, 99th percentile 17, maximum 1,184.
- 307,618 rows duplicate the features of an earlier row, in 95,405 groups; 696 of these groups contain more than one label. With Destination Port dropped, duplicate removal (features plus label) removes 594,350 rows.

Next: generalise `run.py` and the configs to the 16 configurations with cached splits; then the exploratory sweep (96 runs plus 24 corner runs).

## 2026-12-18 - Exploratory sweep (RF + class weights) and factor effects

Code: `src/grid.py`, `src/splitcache.py`, `src/sweep.py`, `scripts/sweep.py`, `src/factor_effects.py`, `scripts/factor_effects.py`, `configs/grid.yaml`. Setup: 8 cells (duplicates kept/removed x port included/dropped x random/group split), seeds 0-2, 24 runs, 500,000-row subsample, SHAP background 100 and 5,000 explained validation rows (same as the noise floor), validation set only. Total 8,627 s (about 6 min per run). Results in `results/sweep/`, analysis in `results/analysis/`.

Performance (descriptive; the two runs of a pair can score different validation rows): cell mean macro-F1 99.68-99.81 %. Controlled minus conventional: duplicates removed -0.055 pp, port dropped -0.073 pp, group split -0.013 pp (seed standard deviation 0.028 pp). Random split shares 17,774-20,569 five-tuple groups between train and test at 500k rows (167,823 on the full data); group split shares 0.

Explanation shift (12 matched pairs per factor; the port ranking is compared on the 66 common features; noise-floor minimums from a_training_seed: Spearman 0.9289, top-10 Jaccard 0.8182):
- duplicates: Spearman mean 0.902 (min 0.823), Kendall mean 0.752, top-10 Jaccard mean 0.532 (min 0.429); 12/12 pairs below the noise floor.
- destination_port: Spearman mean 0.928 (min 0.862), Kendall 0.796, Jaccard 0.738 (min 0.538); 11/12 below.
- split: Spearman mean 0.965 (min 0.940), Kendall 0.856, Jaccard 0.779 (min 0.538); 5/12 below.

Destination Port has rank 1 in all four port-included cells (mean |SHAP| 0.038-0.045), also under the group split. Seed-0 top features with duplicates kept: Init_Win_bytes_forward, Average Packet Size, Total Length of Bwd Packets, Init_Win_bytes_backward; with duplicates removed: Avg Bwd Segment Size, Bwd Packet Length Std, Bwd Packet Length Mean, Total Length of Bwd Packets.

Caveats: exploratory (3 seeds, one model, one imbalance setting, subsample dilutes grouping leakage); the "below noise floor" flag is a screen, not the permutation test; near-twin features (Total Length of Bwd Packets / Subflow Bwd Bytes, Avg Bwd Segment Size / Bwd Packet Length Mean) split SHAP credit, so cluster-level attribution is needed before interpreting rank swaps; thresholds N = 12 and X = 0.06 were not applied here.

Open: define how artefact criterion (i) treats a feature that is absent in the controlled configuration (Destination Port) and record it as Amendment 2 before the full-data runs; add SMOTE and XGBoost; cluster-level SHAP; mechanics table (Init_Win_bytes_*, packet-length features, port).

## 2026-12-18 - Cluster-level explanation comparison (exploratory)

Code: `src/feature_clusters.py`, `tests/test_feature_clusters.py`, `scripts/build_feature_clusters.py`, `scripts/cluster_effects.py`. Clusters frozen in pre-registration Amendment 2 (commit 31f4041): 66 features in 32 clusters (1 - |Spearman| distance, average linkage, cut 0.10, computed on the deduplicated, port-dropped 500,000-row seed-42 population, features only). Cluster score = sum of members' mean |SHAP| (upper bound of the exact cluster attribution). Outputs in `results/analysis/` (feature_clusters.csv, cluster_noise_floor_*, cluster_pairs.csv, cluster_summary.csv).

Cluster-level noise floor (45 pairs per source; Spearman mean / min, top-10 Jaccard min): training seed 0.985 / 0.967, 0.818; background sample 0.991 / 0.983, 0.818; explanation sample 0.9986 / 0.9963, 1.0.

Matched pairs (12 per factor, controlled vs conventional; flag = Spearman below 0.967 or top-10 Jaccard below 0.818):
- duplicates: Spearman mean 0.916 (min 0.861), Kendall mean 0.780 (min 0.698), Jaccard mean 0.649 (min 0.538); 12/12 below the floor (12/12 at feature level).
- destination_port: Spearman 0.952 (min 0.910), Kendall 0.841 (min 0.750), Jaccard 0.770 (min 0.667); 8/12 below (11/12 at feature level).
- split: Spearman 0.980 (min 0.964), Kendall 0.901 (min 0.847), Jaccard 0.823 (min 0.667); 3/12 below (5/12 at feature level).

Observations: cluster C05 (10 backward byte/size features: Total Length of Bwd Packets, Bwd Packet Length Max/Mean, Max Packet Length, Packet Length Mean/Std/Variance, Average Packet Size, Avg Bwd Segment Size, Subflow Bwd Bytes) is rank 1 in all 8 cells at seed 0. Destination Port is rank 2 among 33 clusters in all four port-included cells (rank 1 as a single feature). With duplicates kept the next clusters are C03/C04 and C27 (Init_Win_bytes_forward); with duplicates removed C03/C10 and C28 (Init_Win_bytes_backward). Grouping twins removed part of the apparent shift for the port (11 -> 8 pairs) and split (5 -> 3) but none for duplicates.

Caveats: exploratory (3 seeds, Random Forest + class weights only); pairs also differ in the scored validation rows, so macro-F1 and ranking differences are descriptive and do not isolate causal effects; the 500,000-row subsample dilutes the grouping leakage that the split control targets (random split shared about 18,000 groups here vs 167,823 on the full data); thresholds N and X were not applied; the flag uses the minimum of 45 noise-floor pairs. Unexplained: why Fwd PSH Flags clusters with SYN Flag Count and RST Flag Count with ECE Flag Count (to check for the mechanics table).

Next: SMOTE and XGBoost stages, then the full-data 10-seed headline cells and the permutation test; mechanics table; start thesis prose (weekly writing not yet started).

## 2026-12-19 - SMOTE arm, exact cluster attribution, review triage

Code: `src/resample.py` + `tests/test_resample.py` (SMOTE on training rows, standardized neighbour search, binary labels, k = 5), SMOTE integrated into `src/sweep.py`, `cluster_attribution()` in `src/feature_clusters.py` (exact: sum members' SHAP per row, then mean of the absolute value), `tests/test_cluster_attribution.py`. Packages added: imbalanced-learn 0.14.2, sklearn-compat 0.1.7, xgboost 3.2.0. 75 unit tests pass. Rules fixed in pre-registration Amendment 3 before any SMOTE result.

Status document: `thesis-plan-v2_status-update-2026-12-18.pdf` (plan with a status mark on every step). About 5-6 weeks behind the original dates; plan dates kept.

External review triage. Fix before the headline runs (Amendment 4): common leakage-free evaluation set and an equivalence test (TOST, margin X = 0.06) for H2, because the two runs of a pair score different rows and macro-F1 is saturated; add pipeline-seed variation (subsample, split, model; 10 seeds) to the noise floor and recompute it with exact cluster attribution; criterion (ii) removes the whole cluster; top-weighted rank measure next to the top-10 Jaccard overlap; a small pre-specified list of confirmatory tests; proposed scope cuts (drop MLP and DeepSHAP, headline RF and XGBoost on 4 cells x 10 seeds, RQ-4 on RF only, skip the 7-class task and the corrected-data arm). Parked for the writing stage: binary attack prevalence is 19.7 % (557,646 of 2,830,743), so the precision-recall argument is reworded and FPR at fixed TPR is the deployment-relevant metric; day-by-class table (15 labels) for defense question 1; port rationale in the checklist (ports proxy services and targets); headline-stage wording; five-tuple grouping controls only connection-level leakage; CIC-IDS2017 label and flow-construction errors as a threat to validity; SMOTE interpolates across attack types; re-check Moczkodan and Ragab and the novelty claim in January.

Next: SMOTE pilot, then the 24 SMOTE runs; XGBoost stage; Amendment 4.

## 2026-12-20 - SMOTE sweep and four-factor comparison (exploratory)

Setup: 24 SMOTE runs (8 cells x seeds 0-2, 500,000-row subsample, SHAP background 100, 5,000 explained validation rows), 7,908 s; results in `results/sweep` (48 runs in total with the class-weight runs). SMOTE rules as in pre-registration Amendment 3. The SMOTE runs store the exact cluster attribution (`cluster_attribution` in each JSON); the 24 class-weight runs have only the sum-of-means approximation. 20,000-row pilot example: 11,999 real training rows (9,974 benign, 2,025 attack) plus 7,949 synthetic attack rows, 0.06 s. Analysis: `src/factor_effects.py` now has four factors (imbalance: class weights vs SMOTE); `scripts/factor_effects.py` and `scripts/cluster_effects.py` on 48 runs = 96 matched pairs (24 per factor, both imbalance arms pooled; delta = controlled minus conventional, for imbalance SMOTE minus class weights).

Feature level (24 pairs; Spearman mean (min), top-10 Jaccard mean (min), pairs below the training-seed noise floor of Spearman 0.9289 / Jaccard 0.8182):
- duplicates: delta macro-F1 -0.050 pp, Spearman 0.902 (0.823), Jaccard 0.484 (0.250), 24/24 below.
- destination_port: -0.056 pp, 0.932 (0.862), 0.692 (0.429), 22/24.
- split: -0.011 pp, 0.961 (0.886), 0.732 (0.538), 13/24.
- imbalance: -0.017 pp, 0.953 (0.900), 0.769 (0.429), 12/24.

Cluster level (cluster noise floor Spearman 0.9670 / Jaccard 0.8182; scores are sums of member mean |SHAP|):
- duplicates: Spearman 0.921 (0.861), Kendall 0.784, Jaccard 0.650 (0.429), 24/24 below.
- destination_port: 0.957 (0.910), 0.853, 0.772 (0.538), 16/24.
- split: 0.976 (0.932), 0.895, 0.830 (0.667), 7/24.
- imbalance: 0.977 (0.947), 0.897, 0.840 (0.667), 8/24.

Observations: duplicate removal shifts explanations in every pair at both levels and in both imbalance arms while macro-F1 changes by at most about 0.1 pp; SMOTE vs class weights shifts explanations about as much as the split protocol; Destination Port is the rank-1 feature in all 8 port-included cells (mean |SHAP| 0.038-0.050) and the rank-2 cluster behind C05, which is rank 1 in all 16 cells at seed 0.

Caveats: exploratory (3 seeds, Random Forest only); the two runs of a pair can score different validation rows, so differences are descriptive; macro-F1 is at its ceiling, so near-ties do not by themselves support H2; the 500,000-row subsample dilutes the grouping leakage targeted by the split control; the below-floor flag uses the minimum of 45 reseeding pairs; the seed-0 run-count warning in scripts/factor_effects.py is outdated (it expects 8).

Next: XGBoost stage (SHAP additivity check on the installed versions first), Amendment 4 (headline design), pipeline-seed noise floor, then the headline runs.

## 2026-12-20 - XGBoost sweep and per-model comparison (exploratory)

Setup: 48 XGBoost runs (class-weight arm 357 s, SMOTE arm 711 s; fixed settings in pre-registration Amendment 4: 100 trees, depth 6, learning rate 0.1, hist; scale_pos_weight from training labels in the class-weight arm, 1 in the SMOTE arm; SHAP on the probability scale, background 100, 5,000 explained rows, about 15 s per run). `results/sweep` holds 96 runs (2 models x 2 imbalance arms x 8 cells x seeds 0-2). Additivity of XGBoost SHAP checked on the installed versions (tolerance 1e-6, unit test). Analysis: `scripts/model_summary.py` splits the matched-pair comparisons by model (outputs `results/analysis/model_feature_summary.csv`, `model_cluster_summary.csv`).

Cluster level, pairs below the Random Forest training-seed noise floor (of 24), mean Spearman (min):
- RF: duplicates 24 (0.921, 0.861), destination_port 16 (0.957, 0.910), split 7 (0.976, 0.932), imbalance 8 (0.977, 0.947).
- XGB: duplicates 24 (0.876, 0.801), destination_port 24 (0.905, 0.792), split 18 (0.932, 0.851), imbalance 24 (0.924, 0.857).
Feature level, pairs below the floor: RF 24 / 22 / 13 / 12; XGB 24 / 23 / 19 / 23.

Pooled delta macro-F1 (controlled minus conventional, pp): RF duplicates -0.050, port -0.056, split -0.011, imbalance -0.017; XGB -0.066, -0.095, -0.008, -0.026.
Destination Port: mean rank 1.0 in all RF port-included cells; XGB 1.67-2.33; mean |SHAP| 0.038-0.053 for both models.

Observations: duplicate removal shifts explanations in every pair for both models; XGB explanations shift more than RF, but the flags use the RF noise floor and XGB with fixed settings has no training-seed randomness, so XGB's own noise floor (background sample, explanation sample, pipeline seed) must be measured before comparing; XGB loses more macro-F1 when the port is dropped (-0.095 pp pooled, above X = 0.06; RF -0.056); the port criterion will be judged at the fully controlled corner in the headline runs.

Next: Amendment 5 (headline design: scope cuts, headline cells, common evaluation set and common explained rows, equivalence test for H2, per-model noise floors including the pipeline seed, cluster-level ablation, top-weighted rank measure, confirmatory test list), then the headline runs.

## 2026-12-23 - Headline results (pre-registration Amendment 5), seeds 0-9, full data

Setup: 100 runs (cells C0-C4 x Random Forest, XGBoost x seeds 0-9), 28,085 s. Test set T per seed (about 446,700 rows, group holdout of the population deduplicated on 66 features), pools 1.79-2.34 million rows, zero shared groups between training rows and T in every run. Analysis: `scripts/headline_analysis.py`; output in `results/headline_analysis_output.txt` and `results/headline_analysis/`.

Macro-F1 on T (%), mean over 10 seeds (sd 0.008-0.029): RF C0 99.858, C1 99.839, C2 99.792, C3 99.854, C4 99.756; XGB C0 99.769, C1 99.767, C2 99.660, C3 99.774, C4 99.694. In-protocol validation differs from T by at most 0.063 pp.
H2 equivalence (paired difference to C0 in pp, 90% bootstrap interval, margin +/-0.06): RF C1 -0.018 [-0.020, -0.017] tied; C2 -0.066 [-0.069, -0.063] not tied; C3 -0.003 [-0.006, -0.001] tied; C4 -0.101 [-0.108, -0.095] not tied. XGB C1 -0.002 [-0.009, +0.005] tied; C2 -0.109 [-0.122, -0.097] not tied; C3 +0.005 [-0.002, +0.012] tied; C4 -0.075 [-0.086, -0.064] not tied.
Explanation shift (cluster-level Spearman, within-cell mean vs cross-cell mean, permutation test with 10,000 permutations): confirmatory (Holm over 4): RF C0-C4 0.974 vs 0.927, XGB C0-C4 0.952 vs 0.869, RF C0-C1 0.978 vs 0.964, XGB C0-C1 0.952 vs 0.843; all p = 0.0003, Holm-adjusted 0.0012. Exploratory: C0-C3 RF 0.980 vs 0.981 (p 0.78), XGB 0.972 vs 0.969 (p 0.03); C0-C2 RF 0.980 vs 0.976, XGB 0.962 vs 0.927. Within-cell cluster Spearman across seeds: RF 0.966-0.982 (minimum 0.928 in C4), XGB 0.931-0.972 (minimum 0.830 in C4).
Conclusions (preliminary until C5 and the ablations): H1 supported for duplicate removal and for the fully controlled setup in both models; H2 supported for duplicate removal in both models (performance tied, explanation shifts; the Random Forest effect is small, the XGBoost effect large); the group split alone does not shift explanations (RF) or barely (XGB); dropping Destination Port costs performance beyond the margin.
Criterion (i) candidates (mean rank over seeds, C0 -> C4, drop > 12): RF Min Packet Length 8.3 -> 31.6 (cluster C06), Fwd Packet Length Min 21.3 -> 42.4 (C06), PSH Flag Count 19.3 -> 36.4 (C23); XGB Bwd Packet Length Min 1.9 -> 22.7 (C09), Idle Mean 28.1 -> 42.4 (C31), Flow IAT Mean 24.6 -> 38.4 (C01), Max Packet Length 20.4 -> 33.9 (C05), Idle Max 34.5 -> 46.6 (C31).
Fixed before any ablation run: clusters to ablate under criterion (ii) are RF C06, C23 and XGB C09, C31, C01, C05 (retrain C4 without the cluster, seeds 0-9, macro-F1 on T, compared with the full C4 run of the same seed; criterion (ii) holds if the mean loss is below 0.06 pp).

Caveats: single dataset; fixed hyperparameters, no tuning; same-seed cross-cell pairs share T and the explained rows, so the permutation test is conservative; XGBoost explanations vary more across seeds; only the four confirmatory tests are multiplicity-corrected.

Next: sixth cell C5 for the Destination Port rule (Amendment 6), cluster ablations, mechanics table for criterion (iii), rerun of the analysis, then writing.

## 2026-12-25 - Cell C5, Destination Port rule, cluster ablations

Runs: C5 (duplicates removed, port included, group split) for RF and XGBoost, seeds 0-9 (20 runs, 6,823 s; results/headline now 120 runs); cluster ablations (`src/ablation.py`, `scripts/ablation.py`): 60 retrainings of C4 without one cluster, seeds 0-9, 4,652 s, output in `results/ablation`. Analysis rerun with C5: `results/headline_analysis_output_c5.txt`.

C5 macro-F1 on T: RF 99.837 (paired difference to C0 -0.021 pp [-0.023, -0.018], tied), XGB 99.775 (+0.006 [-0.003, +0.013], tied). Within-cell cluster Spearman: RF 0.9685 (min 0.938), XGB 0.9417 (min 0.888).
Explanation shift, cluster-level Spearman (within-cell mean vs cross-cell mean, exploratory p-values): C0-C5 RF 0.9753 vs 0.9630 (p 0.0003), XGB 0.9570 vs 0.8385 (p 0.0003); C1-C5 RF 0.9709 vs 0.9715 (p 0.70), XGB 0.9363 vs 0.9386 (p 0.87); C0-C3 RF 0.9801 vs 0.9806 (p 0.78), XGB 0.9717 vs 0.9690 (p 0.03); C0-C2 RF 0.9803 vs 0.9764, XGB 0.9617 vs 0.9265.
Destination Port rule (Amendments 2 and 6): C4 minus C5 macro-F1 on T = -0.0806 pp (RF) and -0.0804 pp (XGB); the absolute change exceeds X = 0.06, so criterion (ii) does not hold and the port is not classified as artefact-driven by the pre-registered rule (it is the top single feature by SHAP, and its removal costs about 0.08 pp).
Criterion (ii) by cluster ablation (mean loss in macro-F1 on T when the cluster is removed from C4, 90% bootstrap interval; holds if below 0.06 pp): RF C06 0.0019 [-0.0013, 0.0054], RF C23 -0.0001 [-0.0032, 0.0031], XGB C09 -0.0101 [-0.0238, 0.0042], XGB C31 0.0087 [-0.0000, 0.0185], XGB C01 -0.0163 [-0.0282, -0.0056], XGB C05 0.0108 [-0.0012, 0.0229]. Criterion (ii) holds for all six clusters, including the dominant cluster C05: the information is substitutable by other features, so SHAP importance does not imply necessity and criterion (ii) does not discriminate in this dataset; the decision rests on criterion (iii).

Interpretation: duplicate removal is the main driver of explanation shift (both models); the five-tuple group split alone, and the split after duplicate removal (C1 vs C5), does not shift explanations or performance; H2 holds for duplicate removal (C1 confirmatory, C5 exploratory). Caveats: five-tuple grouping is a weak control (source ports change per connection, 68 % of groups hold a single flow), so a null split effect may reflect coarse grouping; stricter grouping by IP pair is a parked sensitivity check; single dataset, fixed hyperparameters.

Next: attack mechanics table (criterion iii) written and committed before it is applied to the eight candidates; then writing.