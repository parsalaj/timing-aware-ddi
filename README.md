# Timing-aware inpatient drug-drug interaction detection

This repository goes with the article "Timing-Aware Inpatient Drug-Drug Interaction Detection and Interpretable Prioritization for Pharmacist Review at Discharge: A MIMIC-IV Study" by Lajmiri P, Holman M, Moore T, Rounds A, and Damptey VM (ConductScience Journal, in press). Parsa Lajmiri (ORCID https://orcid.org/0009-0000-1648-9742) developed all of the SQL and Python code.

The detection layer flags a drug pair when both drugs were active together for at least two hours and the pair matches one of nine rules. Seven rules cite tables of the 2023 AGS Beers Criteria and two rest on clinical consensus. The modeling layer ranks admissions for pharmacist review at discharge. The analysis used MIMIC-IV v3.1 on BigQuery and covered 358,038 admissions with at least one mapped medication.

This is a retrospective research prototype built on a nine-rule proof-of-concept ruleset. The label records a rule match during the stay and carries no information on patient harm. Prospective, multi-site validation is required before clinical use.

## Files

| File | What it does | Where the output appears |
| --- | --- | --- |
| `S3_detection_logic.sql` | Builds the detection layer and holds the admission-level feature query | Supplementary File S3 and the detection counts |
| `table2_top_pairs.sql` | Gives the order-line pair count, the admission count, and the mean overlap for every flagged drug pair | Table 2 |
| `S9_overlap_sensitivity.sql` | Counts flagged pairs at overlap thresholds of 0, 1, 2, 4, and 8 hours | Supplementary Table S9 |
| `S13_discharge_active.sql` | Counts, for each severity, the admissions with a flagged pair and the admissions where a flagged pair was still co-active in the last 24 hours of the stay | Supplementary Table S13 |
| `S14_colisted_comparator.sql` | Compares timing-aware detection with a co-listing checker | Supplementary Table S14 |
| `train_models.py` | Fits and evaluates the logistic regression, random forest, and XGBoost models, with thresholds, calibration, and bootstrap confidence intervals | Tables 3, 4, and 6, the model rows of Table 5, and Supplementary Tables S4 to S7 and S10 to S12 |
| `count_rules.py` | Applies cutoffs on mapped medication count to the same held-out test set | Supplementary Table S8 and the count-rule rows of Table 5 |

Supplementary Table S9 renames the row counts as pair counts and adds the percentage change in admissions with a major match against the two-hour row. Supplementary Table S13 reports two columns of its query, `admissions_total` and `admissions_active_last_24h`, with their ratio as a percentage. The row-level columns of that query repeat each flagged row once for every co-active window of the same drug pair in the admission, so they overcount and stay out of the published table. Supplementary Table S14 places the co-listing and timing-aware counts side by side for each severity and adds the percentage reductions.

Figures 2 and 3 were drawn from the threshold grid and the calibration bins (Supplementary Tables S10 and S11) and have no script here. The `--save_plots` flag of `train_models.py` writes four quick plots for checking a run (precision-recall, ROC, calibration, and workload).

## Data

MIMIC-IV v3.1 is available from PhysioNet at https://physionet.org/content/mimiciv/3.1/ to credentialed users who complete the required training and sign its data use agreement. This repository holds code only and has no patient-level data. The medication mapping table (S1), the ruleset (S2), and the result tables are in the data record at https://doi.org/10.55157/csd.ddi.2026.001.

## How to run

1. Get credentialed access to MIMIC-IV v3.1 and open it in BigQuery.
2. In the five SQL files, replace `rxguardian-478023.rxguardian` with your own project and dataset.
3. Download `S1_mapping_table.csv` and `S2_ruleset.csv` from the data record. Create a dataset in the US multi-region and load the two files as tables named `rxg_drug_map` and `rxg_rules`, skipping the header row and giving the schema by hand. Every column is a STRING except `min_age` in `rxg_rules`, which is an INT64.
4. Run the four `CREATE` statements in `S3_detection_logic.sql`. The last query in that file is the feature query, and `train_models.py` runs it for you.
5. Run the other four SQL files in any order.
6. Sign in to Google Cloud, for example with `gcloud auth application-default login`, then install the packages and run the models.

```
pip install -r requirements.txt
python train_models.py --project YOUR_PROJECT --dataset YOUR_DATASET --do_cv --bootstrap_ci
python train_models.py --project YOUR_PROJECT --dataset YOUR_DATASET --do_cv --bootstrap_ci --elderly_only
python train_models.py --project YOUR_PROJECT --dataset YOUR_DATASET --do_cv --target readmit_30d
```

The three commands give the main analysis, the age 65 and older analysis, and the exploratory readmission analysis. Every run writes to the same default file names, so move the files between runs or set the path flags such as `--metrics_path`. Every run also writes `rxguardian_cohort_summary.csv`, a descriptive summary of the cohort.

The output files map to the supplementary tables as follows.

- In the main run, `rxguardian_model_metrics.csv` is S4, `rxguardian_bootstrap_ci.csv` is S5, `rxguardian_threshold_table.csv` is S10, `rxguardian_calibration.csv` is S11, and `rxguardian_logistic_coefficients.csv` is S12.
- In the age 65 and older run, `rxguardian_model_metrics.csv` is S6a and `rxguardian_bootstrap_ci.csv` is S6b.
- In the readmission run, `rxguardian_model_metrics.csv` is S7a and `rxguardian_logistic_coefficients.csv` is S7b.

For Supplementary Table S8, add `--export_queue` to the main run and pass the queue file to `count_rules.py`, which writes `rxguardian_count_rules.csv`.

```
python count_rules.py --queue rxguardian_risk_queue.csv
```

`pct_cohort_flagged` is a percentage of the test set in the count-rule table (S8) and a fraction of the test set in `rxguardian_threshold_table.csv` (S10).

`--export_queue` writes one row per admission with `subject_id` and `hadm_id` and prints the top rows on screen. Keep that file, the printed rows, and any `--input_csv` feature file private under the PhysioNet data use agreement.

A fresh run can differ slightly from the published tables. BigQuery returns the feature rows in no fixed order, and the model fits and the bootstrap intervals shift a little with row order. The lab medians come from `APPROX_QUANTILES`, which is approximate.

`python train_models.py --self_test` runs the modeling steps on synthetic data and needs no BigQuery access. Add `--do_cv --bootstrap_ci` to run cross-validation and the bootstrap too. The self test writes the same file names as a real run, so run it in an empty folder.

## Citation

Please cite the article and this repository. `CITATION.cff` has the details.

## License

The code is released under the MIT License. The full text is in `LICENSE`.
