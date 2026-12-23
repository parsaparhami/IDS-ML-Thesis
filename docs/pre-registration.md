# Pre-registration — Explanation Shift Under Leakage-Controlled Evaluation

**Project:** ML + Explainable AI Network Intrusion Detection System  
**Working title:** Same Data, Different Conclusions: Measuring Explanation Shift Under Leakage-Controlled Evaluation of Flow-Based Intrusion Detection

**Pre-registration date:** 2026-09-20

---

## 1. Research Question

Do the features a model relies on change when leakage controls are applied, and does explanation divergence expose shortcut reliance that performance metrics do not?

---

## 2. Hypotheses

### H1

SHAP feature-ranking divergence between different evaluation configurations exceeds the within-configuration noise floor.

### H2

SHAP feature-ranking divergence can remain substantial between configurations whose performance, measured by macro-F1, is statistically tied.

### Falsification condition

The hypotheses will not be supported if cross-configuration SHAP rank-correlation distributions cannot be distinguished from the within-configuration variation observed under repeated runs of the same configuration.

---

## 3. Dataset

The primary dataset is the CIC-IDS2017 MachineLearningCSV dataset.

The dataset contains approximately 2.83 million network-flow records and 78 candidate features.

The raw CSV files are stored under:

`data/raw/`

Raw data will not be modified.

Processed versions will be created separately under:

`data/processed/`

---

## 4. Primary Task

The primary classification task is binary:

- BENIGN
- ATTACK

The secondary task will use seven coarse attack families.

Extremely rare classes such as Heartbleed, SQL Injection, and Infiltration will be excluded from the secondary task because their sample counts are too small for reliable evaluation. The exact exclusion and resulting class definitions will be documented before the secondary experiments.

---

## 5. Experimental Factors

The primary experiment uses four binary factors:

### Factor A — Exact duplicate rows

- Kept
- Removed before splitting

### Factor B — Destination Port

- Included
- Dropped

### Factor C — Split protocol

- Random stratified split
- Group-by-five-tuple split

### Factor D — Imbalance handling

- Class weights
- SMOTE applied inside the training pipeline

These factors produce:

2 × 2 × 2 × 2 = 16 configurations.

---

## 6. Models

Six models are planned:

1. Stratified dummy classifier
2. Logistic Regression
3. Decision Tree (maximum depth ≤ 6)
4. Random Forest
5. XGBoost
6. MLP

Random Forest and XGBoost will carry the main factorial experiment.

The other models will be evaluated at selected corner configurations.

---

## 7. Primary Measurements

Each experimental run will record:

- Macro-F1
- PR-AUC
- FPR at TPR = 0.95
- Confusion matrix
- Mean absolute SHAP feature importance
- SHAP feature ranking
- Training time
- Inference time

All headline results will be reported across multiple random seeds rather than from a single run.

---

## 8. SHAP Noise Floor

Before comparing different experimental configurations, SHAP ranking variability will be measured within a fixed reference configuration.

Three sources of variation will be investigated:

1. Training seed
2. SHAP background sample
3. Explanation sample

For each source of variation, pairwise ranking similarity will be measured using:

- Spearman rank correlation
- Kendall rank correlation
- Top-10 Jaccard overlap

The within-configuration variation will provide the baseline against which cross-configuration explanation changes are evaluated.

---

## 9. Cross-Configuration Analysis

For each relevant pair of configurations, SHAP feature rankings will be compared.

The primary comparison will be between the distribution of within-configuration ranking similarity and the distribution of cross-configuration ranking similarity.

A permutation-based statistical test will be used to evaluate whether observed differences are greater than expected under the null hypothesis.

---

## 10. Artefact Criterion

A feature may be classified as potentially artefact-driven only if all predefined criteria are satisfied.

The criteria will include:

1. A sufficiently large change in SHAP ranking after leakage controls are applied.
2. A sufficiently small performance cost when the feature is removed under the controlled protocol.
3. No documented attack mechanism providing a plausible reason for the feature's importance.

The numerical thresholds will be determined after the noise-floor experiment and then fixed before the main analysis.

They will not be changed based on the final results.

---

## 11. Leakage Controls

The following rules will be enforced:

- Duplicate handling occurs before the relevant split.
- Preprocessing is fitted only on training data.
- Resampling occurs only inside the training pipeline.
- Feature selection is performed without access to the test set.
- The test set is not used for hyperparameter tuning.
- SHAP background data comes from training data.
- IP addresses, timestamps, and flow identifiers are not used as model features.
- Group overlap between training and test data is explicitly measured.
- No seed will be selected because it produces a favorable result.
- Configurations will not be removed because their results are unfavorable.

---

## 12. Reproducibility

Every experimental result will record:

- configuration
- model
- random seed
- dataset version
- preprocessing decisions
- relevant hyperparameters
- evaluation protocol

Results will be stored in machine-readable files under:

`results/`

The repository will contain the code necessary to reproduce the reported experiments.

---

## 13. Reporting Negative Results

Results will be reported regardless of whether they support the hypotheses.

In particular:

- H1 may be unsupported.
- H2 may be unsupported.
- SHAP rankings may prove too unstable to detect protocol-level differences.
- Some leakage controls may have little effect.
- Some configurations may perform substantially worse.

Such results will not be removed from the study merely because they do not support the hypotheses.

---

## 14. Planned Experimental Stages

### Noise-floor experiment

10 repeated runs of a fixed reference configuration.

### Exploratory experiment

16 configurations × 2 main models × 3 seeds using a 500k-row subsample.

### Main experiment

Selected configurations × multiple seeds using the full dataset.

### Feature-transfer experiment

Features selected under a conventional evaluation protocol will be evaluated under the controlled protocol and compared with features selected natively under the controlled protocol.

---

## 15. Scope

The primary study will remain focused on:

- CIC-IDS2017
- flow-based intrusion detection
- leakage/evaluation protocols
- ML models
- SHAP explanations

Additional datasets, additional model families, and additional explanation methods will not be added unless explicitly justified and documented as future work or an approved scope change.

---

## 16. Changes to the Pre-registration

Any substantive change to the experimental design after this document is committed will be documented with:

- date
- reason for change
- original decision
- new decision
- potential effect on the study

The original committed version will not be silently rewritten.

---

## 17. Status

This document describes the planned methodology before the main experimental results are collected.

Supervisor approval is pending.

---

## 18. Amendment 1 — Fixed artefact-criterion thresholds and clarifications

**Date:** 2026-12-17. At this date no cross-configuration results exist. Only the reference configuration's noise-floor runs and ten reference-configuration seed runs (all scored on the validation set) have been examined.

**Reason:** Section 10 left the numerical thresholds open until the noise-floor experiment; Section 16 requires documenting changes.

### 18.1 Frozen thresholds

- **N = 12** rank positions.
- **X = 0.06** percentage points of macro-F1.

Rules fixed before the numbers were computed:
- N is the 95th percentile of absolute rank differences between two reseeded models of the reference configuration (all 66 features, all 45 pairs of the 10 training-seed noise-floor runs, 2,970 differences), rounded up. Measured: median 2, 90th percentile 9, 95th percentile 12, 99th percentile 17, maximum 26.
- X is twice the sample standard deviation (ddof=1) of validation macro-F1 over seeds 0-9 of the reference configuration (500,000-row subsample), in percentage points, rounded up to two decimals. Measured: mean 99.7010 %, standard deviation 0.0278, twice that 0.0556, so X = 0.06.

Artefact criterion with the frozen values. A feature is classified as artefact-driven only if ALL of:
1. its mean-|SHAP| rank drops by more than 12 positions when leakage controls are applied, AND
2. removing it (retraining without it under the controlled protocol) lowers the mean validation macro-F1 by less than 0.06 percentage points, AND
3. no documented mechanism in the attack mechanics table predicts its relevance.

Notes: ranks and macro-F1 in criteria 1 and 2 are averaged over the seeds of each configuration. N comes from single-run differences, so it is conservative. Observation, not used for any decision: among the 17 features with mean rank 20 or better, the 95th percentile of the single-run difference is 6.

These thresholds will not be changed after any cross-configuration result has been seen. Any later change requires a new amendment stating its effect.

### 18.2 Clarifications of earlier sections

| Section | Original wording | Clarification | Effect on the study |
|---|---|---|---|
| 7 | PR-AUC | The metric computed is Average Precision (scikit-learn `average_precision_score`) and is reported under that name. | A summary of the same precision-recall curve; no change to the design. |
| 5, Factor A | exact duplicate rows | A row is an exact duplicate if all model features and the label match an earlier row; the first is kept. Rows with identical features but different labels are all kept. | Label conflicts stay in the data and are reported. |
| 8 | within-configuration noise floor | The noise-floor split is fixed (seed 42), so variation caused by different splits is not part of it. | Stated as a limitation; the noise floor covers training seed, background sample and explanation sample only. |
| 11 | test set not used for tuning | All development runs, the noise floor and both thresholds used validation data only. The test set has not been touched. | None. |

---

## 19. Amendment 2 — Feature clusters and treatment of absent features

**Date:** 2026-12-18. Written after the exploratory sweep (24 runs of Random Forest with class weights, 3 seeds) had been examined at feature level (validation macro-F1 per cell, SHAP rankings, factor comparisons), and before any cluster-level result was computed. It changes no hypothesis, no threshold (N = 12, X = 0.06) and no earlier decision.

### 19.1 Feature clusters (frozen)

- Features are grouped by hierarchical clustering on the distance 1 - |Spearman correlation|, computed on the deduplicated, Destination-Port-dropped, 500,000-row reference population (seed 42; feature values only, no labels), average linkage, cut at distance 0.10.
- Result: 66 features in 32 clusters, stored in `results/analysis/feature_clusters.csv`. The clusters are fixed for all configurations and models and are not recomputed per configuration. Destination Port is its own cluster wherever it is present.
- Cluster score: the sum of the members' mean |SHAP| values (an upper bound of the exact cluster attribution; exact per-row cluster sums will be stored for later runs).
- Cluster-level noise floor: the same three measures (Spearman, Kendall, top-10 Jaccard) on cluster rankings of the 10 training-seed noise-floor runs. Cluster-level comparisons test H1 and H2 descriptively and do not use N or X.

### 19.2 Features absent under a control

Criterion (i) is defined only for features present in both the conventional and the controlled configuration. A feature removed by the control itself (Destination Port, dropped in the controlled setting) is classified by criteria (ii) and (iii) only. For it, criterion (ii) is the change in mean validation macro-F1 between the port-included and port-dropped configurations with all other controls applied. Its rank in the conventional configurations is reported descriptively.

---

## 20. Amendment 3 — SMOTE arm, exact cluster attribution, explanation output space

**Date:** 2026-12-19. Written after the exploratory class-weight sweep (24 runs) had been examined and before any SMOTE or XGBoost run result exists. It changes no hypothesis, no threshold (N = 12, X = 0.06) and no cluster definition (Amendment 2).

### 20.1 SMOTE arm (Factor D, level "SMOTE")

- SMOTE is applied only to the real training rows of each run, after the split and after the duplicate and port treatment. Validation and test rows are never resampled.
- Labels are binary (benign versus attack). Synthetic attack rows are generated until both classes have equal size (imbalanced-learn SMOTE, sampling_strategy "auto", k_neighbors = 5, random_state = the run seed).
- Nearest neighbours are searched in standardized feature space (a StandardScaler fitted on that run's real training rows only). Synthetic rows are converted back to the original units, and all models train on original units.
- Fractional values that SMOTE generates in flag and count columns are kept as generated (no rounding).
- No class weights in the SMOTE arm (Random Forest class_weight none, XGBoost scale_pos_weight 1), so the imbalance is corrected once.
- The SHAP background rows are drawn from the real training rows and the explained rows from the real validation rows, never from synthetic rows.
- One shared function (`src/resample.py`) serves every model. Every result stores the original benign and attack counts, the number of synthetic rows, the final training size and the SMOTE time.
- Limitations, to be reported: SMOTE interpolates between different attack types inside the binary attack class, and generated rows with fractional flag or count values are not necessarily physically valid flows.

### 20.2 Exact cluster attribution

From this amendment on, cluster-level attribution is the exact value: for each explained row the members' SHAP values are summed, the absolute value is taken, and it is averaged over the rows (stored as `cluster_attribution` in every run result). The sum of the members' mean |SHAP| used in the exploratory cluster analysis (section 19.1) is kept only for the first 24 runs and is labelled approximate. The cluster-level noise floor used in the headline analysis will be recomputed with the exact value, because the earlier noise-floor runs did not store per-row SHAP values.

### 20.3 Explanation output space

SHAP values for every model are computed on the probability scale (interventional TreeSHAP with a real-training-row background), so each value is a contribution to the model's attack probability. XGBoost uses the same setting. Before any XGBoost ranking is used, the additivity check (SHAP values plus the expected value equal the model's attack probability, tolerance 1e-6) must pass on the installed library versions; a failure will be investigated and recorded, and the explanation settings will not be switched

---

## 21. Amendment 4 — XGBoost settings and tuning status

**Date:** 2026-12-20. Written before any XGBoost run result exists. It changes no hypothesis, threshold, cluster definition or earlier rule.

### 21.1 XGBoost (fixed settings, no tuning)

XGBClassifier (xgboost 3.2.0): n_estimators = 100, max_depth = 6, learning_rate = 0.1, tree_method = "hist", eval_metric = "logloss", n_jobs = -1, random_state = the run seed; every other parameter at the library default. No early stopping and no use of validation data during training.

- Class-weight arm: scale_pos_weight = (number of benign training rows) / (number of attack training rows) of that run, computed from that run's real training labels only.
- SMOTE arm (rules in Amendment 3): scale_pos_weight = 1.
- Explanations: interventional TreeSHAP on the probability scale, background of 100 real training rows, 5,000 real validation rows explained (same as the Random Forest). The additivity check (SHAP values plus the expected value equal the model's attack probability, tolerance 1e-6) passed on the installed library versions on 2026-12-20 (unit test).

### 21.2 Random Forest settings (for completeness)

RandomForestClassifier: n_estimators = 100, class_weight "balanced" in the class-weight arm and none in the SMOTE arm, n_jobs = -1, random_state = the run seed; other parameters at the library default.

### 21.3 Tuning

No hyperparameter tuning is done in the exploratory sweep (all settings above are fixed). Whether the headline runs use validation-set tuning (plan section 4.2) will be decided and recorded in a later amendment before any headline run.

---

## 22. Amendment 5 — Headline design, scope and analysis plan

**Date:** 2026-12-20. Written after the exploratory sweep (96 runs: Random Forest and XGBoost, class weights and SMOTE, seeds 0-2, 500,000-row subsample) had been examined and before any headline run exists. It changes no hypothesis, threshold (N = 12, X = 0.06), cluster definition or earlier rule.

### 22.1 Title and scope

The thesis title is the project title set in the official project definition: "Investigating the effect of leakage-controlled evaluation methods on the performance and explainability of machine learning models in network intrusion detection". The earlier working title is kept for the preprint. The study follows the official definition: models XGBoost, logistic regression, decision tree, random forest and MLP, metrics Macro-F1, PR-AUC (computed as Average Precision), false positive rate at a fixed detection rate and the confusion matrix, SHAP rankings across evaluation conditions, stability of explanations against randomness, and re-examination of shortcut candidates.

- Random Forest and XGBoost carry the factorial design. Dummy (stratified), logistic regression, decision tree and MLP are run at two corner configurations only (fully conventional and fully controlled). The MLP is explained with a model-agnostic SHAP explainer (permutation explainer, probability scale); DeepSHAP is not used.
- Not pursued, and reported as out of scope: experiments on the 7-class secondary task and the optional corrected-data arm. The multiclass metric function remains in the code.

### 22.2 Headline cells (class-weight arm)

Five cells, each run for Random Forest and XGBoost with seeds 0-9 on the full dataset (no subsampling):
C0 conventional (duplicates kept, port included, random split); C1 duplicates removed; C2 port dropped; C3 group split; C4 fully controlled (duplicates removed, port dropped, group split). Each of C1-C3 differs from C0 in exactly one factor. The SMOTE arm remains exploratory (results from the 500,000-row sweep).

### 22.3 Common evaluation set and common explained rows

For each seed, a test set T is the group-by-five-tuple holdout (20% of the groups, stratified by label) of the deduplicated population. All five cells of that seed train on rows outside T's groups, apply their own duplicate, port and split treatment to those rows (the 80% remainder is split 75/25 into train and validation by the cell's own split protocol), and are scored on T once, at the end, with no tuning. For each cell the macro-F1 on its own validation set (in-protocol score) is also reported. The 5,000 explained rows are one stratified sample of T, identical for all cells of a seed; the SHAP background is 100 real training rows of the cell.

### 22.4 H2: equivalence

Two cells are "tied" if the 90% bootstrap interval (10,000 resamples over the 10 seeds) of the paired difference in macro-F1 on T lies inside +/- X = 0.06 percentage points (two one-sided tests). The false positive rate at 95% detection and Average Precision on T are reported alongside. H2 is supported for a pair of cells if they are tied and the explanation divergence is confirmed under 22.5.

### 22.5 Explanation comparison and noise floor

- Unit: exact cluster attribution (Amendment 3); feature-level results are secondary. Measures: Spearman correlation (primary), top-10 Jaccard overlap, weighted Kendall tau (scipy weightedtau, top-weighted); ranks over the 66 shared features or the 32 clusters (Destination Port compared on the shared features, per Amendment 2).
- Noise floor: the similarities between the 10 seeds of the same cell (45 pairs per cell and model); these runs vary population, split, model, background and explained rows together. The component noise floors from the exploratory runs (training seed, background sample, explanation sample; Random Forest only) are reported as context. XGBoost's fixed settings have no training-seed randomness.
- Test: for a pair of cells, the 100 cross-cell similarities are compared with the within-cell similarities by a permutation test (the cell labels of the 20 runs are shuffled, 10,000 permutations, statistic = difference in mean similarity).

### 22.6 Confirmatory tests

The confirmatory family has four tests, all on cluster-level Spearman with Holm correction at 0.05: Random Forest C0 vs C4, XGBoost C0 vs C4, Random Forest C0 vs C1, XGBoost C0 vs C1. All other comparisons are exploratory and labelled as such.

### 22.7 Artefact criterion in practice

Applied with the frozen N and X, per model: (i) a feature's mean rank over seeds in C4 minus its mean rank in C0 is greater than 12; (ii) retraining C4 without the feature's whole cluster lowers mean macro-F1 on T by less than 0.06 percentage points (this ablation is run only for features that meet (i)); (iii) no documented attack mechanism. Destination Port follows Amendment 2.

### 22.8 Tuning and reporting

No hyperparameter tuning in the headline runs (settings of Amendments 4 and 21.2); stated as a limitation. All cells, all seeds and both directions of every comparison are reported.

### 22.9 Implementation details fixed before the first headline run

- The population from which T is drawn is deduplicated on the 66 features without Destination Port plus the label (the strictest duplicate definition), so T contains no duplicates under either feature set; duplicates are detected with a 64-bit row hash.
- Cells with duplicates removed also drop from their pool every row identical (same feature set and label) to a row of T. Cells with duplicates kept keep such copies; this is the leakage the duplicates factor measures.
- The pool is split 75/25 into train and validation with the cell's own protocol; classes with fewer than four rows are merged for stratification only.
- Seeds 0-9. All cells of a seed use the same T and the same explained rows (checked by digest in every result file). Pilot runs on subsamples are not reported as results.

---

## 23. Amendment 6 — Sixth headline cell for the Destination Port rule

**Date:** 2026-12-22. Written while the headline runs of Amendment 5 were in progress; only the seed-0 timing runs of C0 and C4 had been looked at. It changes no hypothesis, threshold or earlier rule.

Amendment 2 defines criterion (ii) for Destination Port as the change in mean macro-F1 between the port-included and port-dropped configurations with all other controls applied. The five cells of Amendment 5 contain the port-dropped configuration (C4) but not its port-included counterpart. A sixth cell is added: **C5 = duplicates removed, port included, group split**, run for Random Forest and XGBoost with seeds 0-9 under the same rules as C0-C4 (sections 22.2-22.9). Criterion (ii) for Destination Port is then, per model, the mean macro-F1 on T of C4 minus that of C5; it holds if the absolute change is below X = 0.06 percentage points. C5 also enters the exploratory comparisons; the confirmatory family (22.6) is unchanged.