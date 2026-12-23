"""layer 2 modeling script for the timing-aware DDI pipeline.

fits logistic regression, random forest, and xgboost on admission-level features to rank
admissions by likelihood of a major rule match. run the detection SQL
(S3_detection_logic.sql) first if querying BigQuery directly.

usage:
    python train_models.py --project YOUR_PROJECT --dataset YOUR_DATASET --do_cv --bootstrap_ci
    python train_models.py --input_csv features.csv    #offline, no BigQuery needed
    python train_models.py --self_test                 #synthetic end-to-end check

outputs: rxguardian_model_metrics.csv, rxguardian_logistic_coefficients.csv,
rxguardian_threshold_table.csv, rxguardian_cohort_summary.csv, rxguardian_calibration.csv,
rxguardian_risk_queue.csv (--export_queue), rxguardian_bootstrap_ci.csv (--bootstrap_ci),
optional plots (--save_plots).

other flags: --target (has_major|readmit_30d), --elderly_only, --split (grouped|stratified),
--recall_target, --limit, --seed, --n_bootstrap, --top_n, --plots_dir, and a path flag for
each output file (--metrics_path, --coef_path, --threshold_path, --cohort_path,
--calibration_path, --queue_path, --bootstrap_path).

has_major records whether any major rule matched during the admission, so it comes
entirely from the ruleset, and an assert stops the run if a DDI-derived column is listed
as one of its predictors. labs get median imputation plus a missingness indicator.
n_drugs counts mapped medications only.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

#bigquery import is optional so offline runs work
try:
    from google.cloud import bigquery
    HAS_BQ=True
except Exception:
    HAS_BQ=False

from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, brier_score_loss, confusion_matrix, f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

try:
    from xgboost import XGBClassifier
    HAS_XGB=True
except Exception:
    HAS_XGB=False


#ddi-derived columns, kept out of the has_major predictors
DESCRIPTIVE_INTERACTION_COLUMNS=["n_major", "n_moderate", "n_minor", "mean_overlap_hours", "max_overlap_hours", "has_any_interaction"]

N_DRUGS_ONLY_FEATURES=["n_drugs"]

CORE_FEATURES=["n_drugs", "los_hours", "age"]

EXPANDED_FEATURES=["n_drugs", "los_hours", "age", "n_diagnoses", "has_ckd", "has_heart_failure", "has_diabetes", "has_liver_disease", "has_dementia", "has_copd", "creatinine_median", "albumin_median"]

#ddi summaries allowed for readmission since they are known by discharge
READMISSION_FEATURES=EXPANDED_FEATURES+DESCRIPTIVE_INTERACTION_COLUMNS

REQUIRED_BASE_COLUMNS=["subject_id", "hadm_id", "n_drugs", "los_hours", "age", "n_diagnoses",
                       "has_ckd", "has_heart_failure", "has_diabetes", "has_liver_disease",
                       "has_dementia", "has_copd", "creatinine_median", "albumin_median",
                       "n_major", "n_moderate", "n_minor", "mean_overlap_hours", "max_overlap_hours",
                       "has_any_interaction", "has_major", "readmit_30d"]

#objects that must be in the dataset before the feature query runs
REQUIRED_DATASET_OBJECTS=["rxg_source_meds", "rxg_interactions", "rxg_rules"]

#lab itemids: 50912 creatinine, 50862 albumin (50924 is ferritin, excluded)
CREATININE_ITEMID=50912
ALBUMIN_ITEMID=50862
FERRITIN_ITEMID_EXCLUDED=50924

#ruleset metadata mirroring the sql rxg_rules, used for the offline cohort summary
RULESET_METADATA=[("R001", "warfarin + NSAID", "major", "anticoagulant_nsaid_bleeding", None),
                  ("R002", "warfarin + aspirin", "major", "anticoagulant_antiplatelet_bleeding", None),
                  ("R003", "warfarin + SSRI", "major", "warfarin_pk_pd_interaction", None),
                  ("R004", "warfarin + amiodarone", "major", "warfarin_pk_pd_interaction", None),
                  ("R005", "warfarin + TMP-SMX", "major", "warfarin_pk_pd_interaction", None),
                  ("R006", "DOAC + aspirin", "moderate", "anticoagulant_antiplatelet_bleeding", None),
                  ("R007", "opioid + benzodiazepine", "major", "cns_sedation_respiratory", None),
                  ("R008", "NSAID + NSAID (duplicate)", "minor", "duplicate_therapy", None),
                  ("R009", "anticholinergic + anticholinergic", "moderate", "anticholinergic_burden", 65)]


@dataclass
class Args:
    """run settings, filled from the CLI or a notebook."""
    project: Optional[str]=None
    dataset: str="rxguardian"
    target: str="has_major"
    do_cv: bool=False
    elderly_only: bool=False
    split: str="grouped"
    recall_target: float=0.80
    export_queue: bool=False
    save_plots: bool=False
    input_csv: Optional[str]=None
    self_test: bool=False
    limit: Optional[int]=None
    seed: int=42
    queue_path: str="rxguardian_risk_queue.csv"
    metrics_path: str="rxguardian_model_metrics.csv"
    coef_path: str="rxguardian_logistic_coefficients.csv"
    threshold_path: str="rxguardian_threshold_table.csv"
    cohort_path: str="rxguardian_cohort_summary.csv"
    calibration_path: str="rxguardian_calibration.csv"
    plots_dir: str="."
    top_n: int=20
    bootstrap_ci: bool=False
    n_bootstrap: int=1000
    bootstrap_path: str="rxguardian_bootstrap_ci.csv"


def build_feature_query(project_id: str, dataset_id: str, limit: Optional[int]=None) -> str:
    """
    builds the admission-level feature query. creatinine is itemid 50912 and albumin is
    50862. lab nulls stay null here and get imputed downstream. has_major is computed
    from n_major, so n_major stays out of the predictors.
    """
    limit_clause=f"LIMIT {int(limit)}" if limit is not None else ""
    return f"""
    WITH
    med_counts AS (
        SELECT
            subject_id, hadm_id,
            COUNT(DISTINCT generic) AS n_drugs,
            TIMESTAMP_DIFF(MAX(end_time), MIN(start_time), SECOND) / 3600.0 AS los_hours
        FROM `{project_id}.{dataset_id}.rxg_source_meds`
        GROUP BY subject_id, hadm_id
    ),
    inter_counts AS (
        SELECT
            subject_id, hadm_id,
            COUNTIF(severity = 'major')    AS n_major,
            COUNTIF(severity = 'moderate') AS n_moderate,
            COUNTIF(severity = 'minor')    AS n_minor,
            AVG(overlap_hours) AS mean_overlap_hours,
            MAX(overlap_hours) AS max_overlap_hours,
            COUNT(*) AS n_interaction_rows
        FROM `{project_id}.{dataset_id}.rxg_interactions`
        GROUP BY subject_id, hadm_id
    ),
    dx_features AS (
        SELECT
            subject_id, hadm_id,
            COUNT(DISTINCT CONCAT(CAST(icd_version AS STRING), ':', icd_code)) AS n_diagnoses,
            MAX(CASE WHEN (icd_version = 10 AND STARTS_WITH(icd_code, 'N18'))
                      OR (icd_version = 9  AND STARTS_WITH(icd_code, '585')) THEN 1 ELSE 0 END) AS has_ckd,
            MAX(CASE WHEN (icd_version = 10 AND STARTS_WITH(icd_code, 'I50'))
                      OR (icd_version = 9  AND STARTS_WITH(icd_code, '428')) THEN 1 ELSE 0 END) AS has_heart_failure,
            MAX(CASE WHEN (icd_version = 10 AND (STARTS_WITH(icd_code, 'E10') OR STARTS_WITH(icd_code, 'E11') OR STARTS_WITH(icd_code, 'E13')))
                      OR (icd_version = 9  AND STARTS_WITH(icd_code, '250')) THEN 1 ELSE 0 END) AS has_diabetes,
            MAX(CASE WHEN (icd_version = 10 AND REGEXP_CONTAINS(icd_code, r'^K7[0-7]'))
                      OR (icd_version = 9  AND STARTS_WITH(icd_code, '571')) THEN 1 ELSE 0 END) AS has_liver_disease,
            MAX(CASE WHEN (icd_version = 10 AND (STARTS_WITH(icd_code, 'F01') OR STARTS_WITH(icd_code, 'F02') OR STARTS_WITH(icd_code, 'F03') OR STARTS_WITH(icd_code, 'G30')))
                      OR (icd_version = 9  AND (STARTS_WITH(icd_code, '290') OR STARTS_WITH(icd_code, '3310'))) THEN 1 ELSE 0 END) AS has_dementia,
            MAX(CASE WHEN (icd_version = 10 AND STARTS_WITH(icd_code, 'J44'))
                      OR (icd_version = 9  AND (STARTS_WITH(icd_code, '491') OR STARTS_WITH(icd_code, '492') OR STARTS_WITH(icd_code, '496'))) THEN 1 ELSE 0 END) AS has_copd
        FROM `physionet-data.mimiciv_3_1_hosp.diagnoses_icd`
        GROUP BY subject_id, hadm_id
    ),
    lab_features AS (
        SELECT
            subject_id, hadm_id,
            APPROX_QUANTILES(IF(itemid = 50912, valuenum, NULL), 100 IGNORE NULLS)[OFFSET(50)] AS creatinine_median,
            APPROX_QUANTILES(IF(itemid = 50862, valuenum, NULL), 100 IGNORE NULLS)[OFFSET(50)] AS albumin_median
        FROM `physionet-data.mimiciv_3_1_hosp.labevents`
        WHERE itemid IN (50912, 50862) AND valuenum IS NOT NULL AND hadm_id IS NOT NULL
        GROUP BY subject_id, hadm_id
    ),
    admissions_with_next AS (
        SELECT subject_id, hadm_id, admittime, dischtime,
               LEAD(admittime) OVER (PARTITION BY subject_id ORDER BY admittime) AS next_admittime
        FROM `physionet-data.mimiciv_3_1_hosp.admissions`
    ),
    readmission AS (
        SELECT subject_id, hadm_id,
            CASE WHEN next_admittime IS NOT NULL
                  AND DATETIME_DIFF(next_admittime, dischtime, DAY) BETWEEN 0 AND 30
                 THEN 1 ELSE 0 END AS readmit_30d
        FROM admissions_with_next
    ),
    patients AS (
        SELECT subject_id, anchor_age AS age FROM `physionet-data.mimiciv_3_1_hosp.patients`
    )
    SELECT
        mc.subject_id, mc.hadm_id,
        mc.n_drugs, mc.los_hours, p.age,
        COALESCE(dx.n_diagnoses, 0) AS n_diagnoses,
        COALESCE(dx.has_ckd, 0) AS has_ckd,
        COALESCE(dx.has_heart_failure, 0) AS has_heart_failure,
        COALESCE(dx.has_diabetes, 0) AS has_diabetes,
        COALESCE(dx.has_liver_disease, 0) AS has_liver_disease,
        COALESCE(dx.has_dementia, 0) AS has_dementia,
        COALESCE(dx.has_copd, 0) AS has_copd,
        lab.creatinine_median, lab.albumin_median,
        COALESCE(ic.n_major, 0) AS n_major,
        COALESCE(ic.n_moderate, 0) AS n_moderate,
        COALESCE(ic.n_minor, 0) AS n_minor,
        COALESCE(ic.mean_overlap_hours, 0) AS mean_overlap_hours,
        COALESCE(ic.max_overlap_hours, 0) AS max_overlap_hours,
        CASE WHEN COALESCE(ic.n_interaction_rows, 0) > 0 THEN 1 ELSE 0 END AS has_any_interaction,
        CASE WHEN COALESCE(ic.n_major, 0) > 0 THEN 1 ELSE 0 END AS has_major,
        COALESCE(r.readmit_30d, 0) AS readmit_30d
    FROM med_counts mc
    LEFT JOIN inter_counts ic ON mc.subject_id = ic.subject_id AND mc.hadm_id = ic.hadm_id
    LEFT JOIN patients p      ON mc.subject_id = p.subject_id
    LEFT JOIN dx_features dx  ON mc.subject_id = dx.subject_id AND mc.hadm_id = dx.hadm_id
    LEFT JOIN lab_features lab ON mc.subject_id = lab.subject_id AND mc.hadm_id = lab.hadm_id
    LEFT JOIN readmission r   ON mc.subject_id = r.subject_id AND mc.hadm_id = r.hadm_id
    {limit_clause}
    """


def _finalize_frame(df: pd.DataFrame) -> pd.DataFrame:
    """cleanup shared by the BigQuery, CSV, and synthetic loaders."""
    for col in ["has_major", "readmit_30d"]:
        if col in df.columns:
            df[col]=df[col].fillna(0).astype(int)
    if "age" in df.columns:
        df["age"]=df["age"].fillna(df["age"].median())

    #descriptive only, held out of predictors
    df["n_possible_pairs"]=df["n_drugs"]*(df["n_drugs"]-1)/2.0

    if {"has_major", "n_major"}.issubset(df.columns):
        if (df["has_major"]==(df["n_major"]>0).astype(int)).all():
            print("has_major equals (n_major > 0), so the DDI-derived columns "
                  "are kept out of the has_major predictors.")
    return df


def validate_required_tables(client, project_id: str, dataset_id: str) -> None:
    """stop early if the detection SQL has not been run."""
    try:
        rows=client.query(f"SELECT table_name FROM `{project_id}.{dataset_id}.INFORMATION_SCHEMA.TABLES`").to_dataframe()
        present=set(rows["table_name"].str.lower())
    except Exception as e:  #dataset missing or no permission
        raise RuntimeError(f"Could not list tables in `{project_id}.{dataset_id}` ({e}). "
                           f"Run Supplementary File S3 (S3_detection_logic.sql) first.")
    missing=[t for t in REQUIRED_DATASET_OBJECTS if t.lower() not in present]
    if missing:
        raise RuntimeError(f"Missing required BigQuery objects in `{project_id}.{dataset_id}`: {missing}. "
                           f"Run Supplementary File S3 (S3_detection_logic.sql) to create the detection layer.")
    print(f"Validated detection-layer objects in `{project_id}.{dataset_id}`: {REQUIRED_DATASET_OBJECTS}")


def validate_lab_items(client) -> None:
    """looks up the lab itemids in d_labitems and warns on an unexpected label."""
    try:
        df=client.query("SELECT itemid, LOWER(label) AS label FROM "
                        "`physionet-data.mimiciv_3_1_hosp.d_labitems` "
                        f"WHERE itemid IN ({CREATININE_ITEMID}, {ALBUMIN_ITEMID}, {FERRITIN_ITEMID_EXCLUDED})").to_dataframe()
    except Exception as e:
        print(f"WARNING: could not validate lab itemids ({e}); proceeding with 50912/50862.")
        return
    labels=dict(zip(df["itemid"], df["label"]))
    print("Lab itemid validation:", labels)
    if "creatinine" not in labels.get(CREATININE_ITEMID, ""):
        print(f"WARNING: itemid {CREATININE_ITEMID} label is '{labels.get(CREATININE_ITEMID)}'; "
              "expected serum creatinine.")
    if FERRITIN_ITEMID_EXCLUDED in labels and "ferritin" not in labels[FERRITIN_ITEMID_EXCLUDED]:
        print(f"itemid {FERRITIN_ITEMID_EXCLUDED} label is "
              f"'{labels[FERRITIN_ITEMID_EXCLUDED]}' (expected ferritin). It is unused either way.")


def validate_columns(df: pd.DataFrame, required: List[str]=REQUIRED_BASE_COLUMNS) -> None:
    """raise if the loaded table is missing an expected column."""
    missing=[c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Loaded feature table is missing required columns: {missing}")


def query_features(project_id: str, dataset_id: str="rxguardian", limit: Optional[int]=None, validate: bool=True) -> pd.DataFrame:
    if not HAS_BQ:
        raise RuntimeError("google-cloud-bigquery is not installed. Use --input_csv or --self_test.")
    client=bigquery.Client(project=project_id)
    if validate:
        validate_required_tables(client, project_id, dataset_id)
        validate_lab_items(client)
    df=client.query(build_feature_query(project_id, dataset_id, limit=limit)).to_dataframe()
    df=_finalize_frame(df)
    validate_columns(df)
    return df


def load_features_from_csv(path: str) -> pd.DataFrame:
    df=_finalize_frame(pd.read_csv(path))
    validate_columns(df)
    return df


def make_synthetic_features(n: int=6000, seed: int=42) -> pd.DataFrame:
    """
    synthetic cohort with marginals shaped like the real one (drug counts mostly 1-4,
    ~17% synthetic prevalence vs 8.7% real, lab missingness, repeated subject_ids).
    used only to test the code.
    """
    rng=np.random.default_rng(seed)
    #close to the real mix, mostly 1-4 mapped drugs
    n_drugs=rng.choice([1, 2, 3, 4, 5, 6, 7], size=n, p=[0.42, 0.30, 0.14, 0.06, 0.05, 0.02, 0.01])
    age=np.clip(rng.normal(63, 17, n), 18, 95).round().astype(int)
    los_hours=np.clip(rng.gamma(2.0, 40.0, n), 1, 2000)
    n_diagnoses=rng.poisson(11, n)
    creat=np.where(rng.random(n)<0.25, np.nan, np.clip(rng.gamma(2.0, 0.6, n), 0.2, 12))
    alb=np.where(rng.random(n)<0.45, np.nan, np.clip(rng.normal(3.4, 0.6, n), 1.0, 5.5))

    def flag(p):
        return (rng.random(n)<p).astype(int)

    #probability rises with the pair count
    n_pairs=n_drugs*(n_drugs-1)/2.0
    logit=-4.2+0.95*n_pairs+0.01*(age-60)
    p_major=1/(1+np.exp(-logit))
    has_major=(rng.random(n)<p_major).astype(int)
    n_major=np.where(has_major==1, rng.integers(1, 6, n), 0)
    n_moderate=rng.binomial(np.maximum(n_drugs-1, 0), 0.05)
    n_minor=rng.binomial(np.maximum(n_drugs-1, 0), 0.04)
    mean_overlap=np.where(has_major==1, rng.gamma(3, 8, n), 0.0)
    readmit=(rng.random(n)<(0.12+0.01*(n_diagnoses>12))).astype(int)

    #repeat subject_ids so the grouped split gets exercised
    subject_id=rng.integers(10_000, 10_000+int(n*0.7), size=n)
    df=pd.DataFrame({"subject_id": subject_id,
                     "hadm_id": np.arange(20_000, 20_000+n),
                     "n_drugs": n_drugs, "los_hours": los_hours, "age": age,
                     "n_diagnoses": n_diagnoses,
                     "has_ckd": flag(0.12), "has_heart_failure": flag(0.15), "has_diabetes": flag(0.27),
                     "has_liver_disease": flag(0.07), "has_dementia": flag(0.06), "has_copd": flag(0.14),
                     "creatinine_median": creat, "albumin_median": alb,
                     "n_major": n_major, "n_moderate": n_moderate, "n_minor": n_minor,
                     "mean_overlap_hours": mean_overlap, "max_overlap_hours": mean_overlap*1.4,
                     "has_any_interaction": ((n_major+n_moderate+n_minor)>0).astype(int),
                     "has_major": has_major, "readmit_30d": readmit})
    return _finalize_frame(df)


def make_preprocessor(feature_names: List[str]) -> ColumnTransformer:
    """median imputation plus a missingness indicator for each feature that has missing values."""
    numeric=Pipeline(steps=[("imputer", SimpleImputer(strategy="median", add_indicator=True))])
    return ColumnTransformer(transformers=[("num", numeric, feature_names)], remainder="drop", verbose_feature_names_out=False)


def get_feature_sets(target: str) -> Dict[str, List[str]]:
    if target=="has_major":
        return {"n_drugs_only": N_DRUGS_ONLY_FEATURES, "core_3": CORE_FEATURES, "expanded": EXPANDED_FEATURES}
    if target=="readmit_30d":
        return {"core_3": CORE_FEATURES, "expanded_no_ddi": EXPANDED_FEATURES, "expanded_with_ddi": READMISSION_FEATURES}
    raise ValueError("target must be 'has_major' or 'readmit_30d'")


def assert_no_leakage(target: str, feature_names: List[str]) -> None:
    """DDI-derived columns must never enter a has_major model."""
    if target=="has_major":
        leaked=sorted(set(feature_names) & set(DESCRIPTIVE_INTERACTION_COLUMNS))
        if leaked:
            raise AssertionError(f"Columns {leaked} are DDI-derived and cannot be predictors for target='has_major'. "
                                 "They are descriptive only.")


def build_models(y_train: pd.Series, seed: int=42) -> Dict[str, object]:
    models: Dict[str, object]={"logistic_regression": LogisticRegression(class_weight="balanced", max_iter=1000, solver="liblinear", random_state=seed),
                               #n_jobs=1 keeps tree averaging serial so the rf rows stay bit-reproducible
                               "random_forest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=seed, n_jobs=1, min_samples_leaf=5)}
    if HAS_XGB:
        pos=max(int((y_train==1).sum()), 1)
        neg=max(int((y_train==0).sum()), 1)
        models["xgboost"]=XGBClassifier(n_estimators=250, max_depth=3, learning_rate=0.05, subsample=0.85,
                                        colsample_bytree=0.85, reg_lambda=1.0, scale_pos_weight=neg/pos,
                                        eval_metric="logloss", random_state=seed)
    return models


def fit_one_model(model: object, feature_names: List[str]) -> Pipeline:
    return Pipeline(steps=[("preprocess", make_preprocessor(feature_names)), ("model", model)])


def coefficient_table_for_logistic(pipe: Pipeline, feature_names: List[str]) -> pd.DataFrame:
    model=pipe.named_steps["model"]
    preprocess=pipe.named_steps["preprocess"]
    try:
        names=preprocess.get_feature_names_out().tolist()
    except Exception:
        names=feature_names
    coefs=model.coef_.ravel()
    out=pd.DataFrame({"feature": names, "coefficient": coefs, "odds_ratio": np.exp(coefs)})
    return out.sort_values("coefficient", ascending=False).reset_index(drop=True)


def evaluate_predictions(y_true: pd.Series, y_prob: np.ndarray, threshold: float) -> Dict[str, float]:
    y_pred=(y_prob>=threshold).astype(int)
    tn,fp,fn,tp=confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity=tn/(tn+fp) if (tn+fp) else 0.0
    npv=tn/(tn+fn) if (tn+fn) else 0.0
    return {"threshold": float(threshold),
            "n": int(len(y_true)),
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "specificity": specificity,
            "npv": npv,
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_true, y_prob),
            "avg_precision": average_precision_score(y_true, y_prob),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def always_negative_row(y_test: pd.Series, target: str) -> Dict[str, float]:
    y_pred=np.zeros_like(y_test)
    tn,fp,fn,tp=confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
    return {"target": target, "feature_set": "none", "model": "always_negative",
            "eval_type": "test", "threshold_type": "predict_all_negative", "threshold": np.nan,
            "n": int(len(y_test)),
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "specificity": tn/(tn+fp) if (tn+fp) else 0.0,
            "npv": tn/(tn+fn) if (tn+fn) else 0.0,
            "f1": f1_score(y_test, y_pred, zero_division=0),
            "roc_auc": np.nan, "avg_precision": float(np.mean(y_test)),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def choose_threshold_f1(y_true: pd.Series, y_prob: np.ndarray) -> float:
    precision,recall,thresholds=precision_recall_curve(y_true, y_prob)
    f1=(2*precision[:-1]*recall[:-1])/np.maximum(precision[:-1]+recall[:-1], 1e-12)
    if not len(f1):
        return 0.5
    return float(thresholds[int(np.nanargmax(f1))])


def choose_threshold_for_recall(y_true: pd.Series, y_prob: np.ndarray, min_recall: float=0.80) -> float:
    precision,recall,thresholds=precision_recall_curve(y_true, y_prob)
    best=None
    for p, r, t in zip(precision[:-1], recall[:-1], thresholds):
        if r>=min_recall and (best is None or p>best[0]):
            best=(p, r, t)
    return float(best[2]) if best else 0.5


def make_split(df: pd.DataFrame, y: pd.Series, how: str, seed: int):
    """returns (train_idx, test_idx). 'grouped' keeps each subject_id on one side."""
    if how=="grouped" and "subject_id" in df.columns:
        gss=GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
        train_idx,test_idx=next(gss.split(df, y, groups=df["subject_id"]))
        return train_idx, test_idx
    train_idx,test_idx=train_test_split(np.arange(len(df)), test_size=0.2, random_state=seed, stratify=y)
    return train_idx, test_idx


def cv_scores(pipe: Pipeline, X: pd.DataFrame, y: pd.Series, groups, how: str, seed: int):
    scoring=["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]
    if how=="grouped" and groups is not None:
        cv=StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        res=cross_validate(pipe, X, y, cv=cv.split(X, y, groups=groups), scoring=scoring, n_jobs=-1)
    else:
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        res=cross_validate(pipe, X, y, cv=cv, scoring=scoring, n_jobs=-1)
    return scoring, res


def train_and_evaluate(df: pd.DataFrame, target: str="has_major", do_cv: bool=False,
                       elderly_only: bool=False, split: str="grouped",
                       recall_target: float=0.80, seed: int=42) -> Tuple[pd.DataFrame, Dict[str, Pipeline], pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict]:
    """returns metrics_df, fitted_pipelines, coef_table, threshold_table, calibration_df,
    boot_inputs. boot_inputs holds test labels and probabilities for the bootstrap step.
    """
    if elderly_only:
        df=df[df["age"]>=65].copy()
        print(f"Restricted to age >= 65: n={len(df):,}")

    y=df[target].astype(int).reset_index(drop=True)
    df=df.reset_index(drop=True)
    feature_sets=get_feature_sets(target)
    for fs_name, fs in feature_sets.items():
        assert_no_leakage(target, fs)

    train_idx,test_idx=make_split(df, y, split, seed)
    y_train,y_test=y.iloc[train_idx],y.iloc[test_idx]

    print(f"\nSplit = {split} | train={len(train_idx):,} test={len(test_idx):,}")
    print(f"Positive rate: overall {y.mean():.3%} | train {y_train.mean():.3%} | test {y_test.mean():.3%}")

    rows: List[Dict]=[always_negative_row(y_test, target)]
    print("\nAlways-negative baseline (test): "
          f"acc={rows[0]['accuracy']:.3f} recall={rows[0]['recall']:.3f} AP={rows[0]['avg_precision']:.3f}")

    fitted: Dict[str, Pipeline]={}
    coef_table=pd.DataFrame()
    threshold_rows: List[Dict]=[]
    calibration_df=pd.DataFrame()
    test_preds: Dict[Tuple[str, str], np.ndarray]={}   #test probabilities per (feature_set, model)
    primary_fs="expanded" if target=="has_major" else "expanded_with_ddi"

    for fs_name, feature_names in feature_sets.items():
        assert_no_leakage(target, feature_names)
        X_train=df.iloc[train_idx][feature_names]
        X_test=df.iloc[test_idx][feature_names]
        print(f"\n=== Feature set: {fs_name} ({len(feature_names)} features) ===")

        for model_name, base_model in build_models(y_train, seed).items():
            pipe=fit_one_model(base_model, feature_names)
            pipe.fit(X_train, y_train)
            y_prob=pipe.predict_proba(X_test)[:, 1]
            y_train_prob=pipe.predict_proba(X_train)[:, 1]
            test_preds[(fs_name, model_name)]=y_prob   #kept for the bootstrap step

            named_thresholds={"default_0.5": 0.5,
                              "train_f1_optimal": choose_threshold_f1(y_train, y_train_prob),
                              f"train_recall_{recall_target:.2f}": choose_threshold_for_recall(y_train, y_train_prob, recall_target)}
            for tname, thr in named_thresholds.items():
                m=evaluate_predictions(y_test, y_prob, thr)
                m.update({"target": target, "feature_set": fs_name, "model": model_name, "eval_type": "test", "threshold_type": tname})
                rows.append(m)

            d=rows[-3]  #default_0.5 row for this model
            print(f"{model_name:20s} | AUC={d['roc_auc']:.3f} AP={d['avg_precision']:.3f} "
                  f"P={d['precision']:.3f} R={d['recall']:.3f} F1={d['f1']:.3f} spec={d['specificity']:.3f}")

            fitted[f"{fs_name}__{model_name}"]=pipe

            #5-fold cv, logistic only
            if do_cv and model_name=="logistic_regression":
                groups=df["subject_id"] if "subject_id" in df.columns else None
                scoring,res=cv_scores(fit_one_model(build_models(y, seed)["logistic_regression"], feature_names), df[feature_names], y, groups, split, seed)
                for agg, fn in [("cv_mean", np.mean), ("cv_std", np.std)]:
                    rows.append({"target": target, "feature_set": fs_name, "model": model_name,
                                 "eval_type": agg, "threshold_type": "5fold_cv", "threshold": np.nan,
                                 "n": len(df),
                                 "accuracy": fn(res["test_accuracy"]), "precision": fn(res["test_precision"]),
                                 "recall": fn(res["test_recall"]), "specificity": np.nan, "npv": np.nan,
                                 "f1": fn(res["test_f1"]), "roc_auc": fn(res["test_roc_auc"]),
                                 "avg_precision": fn(res["test_average_precision"]),
                                 "tn": np.nan, "fp": np.nan, "fn": np.nan, "tp": np.nan})

            #primary model extras: coefficients, threshold table, calibration
            if fs_name==primary_fs and model_name=="logistic_regression":
                coef_table=coefficient_table_for_logistic(pipe, feature_names)
                threshold_rows=build_threshold_table(y_test, y_prob, named_thresholds, target, fs_name)
                calibration_df=build_calibration(y_test, y_prob, target, fs_name)

    metrics_df=pd.DataFrame(rows)
    metrics_df=metrics_df.sort_values([c for c in ["target", "feature_set", "model", "eval_type", "threshold_type"] if c in metrics_df.columns]).reset_index(drop=True)

    _print_incremental_value(metrics_df, target)
    threshold_table=pd.DataFrame(threshold_rows)
    boot_inputs={"y_test": np.asarray(y_test), "test_preds": test_preds, "default_threshold": 0.5}
    return metrics_df, fitted, coef_table, threshold_table, calibration_df, boot_inputs


def _print_incremental_value(metrics_df: pd.DataFrame, target: str) -> None:
    """prints how much the expanded set adds over n_drugs_only."""
    if target!="has_major":
        return
    sub=metrics_df[(metrics_df["model"]=="logistic_regression") & (metrics_df["eval_type"]=="test") & (metrics_df["threshold_type"]=="default_0.5")]
    def auc(fs):
        r=sub[sub["feature_set"]==fs]
        return float(r["roc_auc"].iloc[0]) if len(r) else np.nan
    def ap(fs):
        r=sub[sub["feature_set"]==fs]
        return float(r["avg_precision"].iloc[0]) if len(r) else np.nan
    base_auc,exp_auc=auc("n_drugs_only"),auc("expanded")
    base_ap,exp_ap=ap("n_drugs_only"),ap("expanded")
    print("\n--- Incremental value of clinical covariates (logistic) ---")
    print(f"  ROC AUC: n_drugs_only={base_auc:.3f} -> expanded={exp_auc:.3f}  (delta {exp_auc-base_auc:+.3f})")
    print(f"  Avg precision: n_drugs_only={base_ap:.3f} -> expanded={exp_ap:.3f}  (delta {exp_ap-base_ap:+.3f})")


def build_threshold_table(y_true, y_prob, named_thresholds, target, feature_set) -> List[Dict]:
    """named operating points plus a threshold grid, each with workload measures."""
    rows=[]
    n=len(y_true)
    points=[(name, thr) for name, thr in named_thresholds.items()]
    points+=[(f"grid_{t:.2f}", float(t)) for t in np.arange(0.05, 0.96, 0.05)]
    for name, thr in points:
        m=evaluate_predictions(y_true, y_prob, thr)
        alerts=m["tp"]+m["fp"]
        rows.append({"target": target, "feature_set": feature_set, "model": "logistic_regression",
                     "threshold_type": name, "threshold": round(float(thr), 4),
                     "precision": m["precision"], "recall": m["recall"], "specificity": m["specificity"],
                     "f1": m["f1"], "accuracy": m["accuracy"],
                     "tn": m["tn"], "fp": m["fp"], "fn": m["fn"], "tp": m["tp"],
                     "alerts": int(alerts), "true_positives_caught": int(m["tp"]),
                     "alerts_per_true_positive": (alerts/m["tp"]) if m["tp"] else np.nan,
                     "pct_cohort_flagged": alerts/n if n else np.nan})
    return rows


def build_calibration(y_true, y_prob, target, feature_set, n_bins: int=10) -> pd.DataFrame:
    try:
        prob_true,prob_pred=calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="quantile")
    except Exception:
        prob_true,prob_pred=np.array([]),np.array([])
    brier=brier_score_loss(y_true, y_prob)
    return pd.DataFrame({"target": target, "feature_set": feature_set, "model": "logistic_regression",
                         "bin": np.arange(len(prob_true)),
                         "mean_predicted_prob": prob_pred, "observed_frequency": prob_true,
                         "brier_score": brier})


def compute_bootstrap_ci(boot_inputs: Dict, target: str="has_major", n_boot: int=1000, seed: int=42) -> pd.DataFrame:
    """
    percentile 95% bootstrap CIs on the held-out test predictions kept from training.
    positives and negatives are resampled separately with replacement, each to its own size,
    with a fixed seed. the same resampled rows are reused across models, so the expanded vs
    n_drugs_only differences are paired. threshold metrics use the fixed 0.5 threshold.
    predictions are reused as they are and no model is refit.
    """
    y=np.asarray(boot_inputs["y_test"]).astype(int)
    preds=boot_inputs["test_preds"]
    thr=float(boot_inputs.get("default_threshold", 0.5))
    rng=np.random.default_rng(seed)
    pos=np.where(y==1)[0]
    neg=np.where(y==0)[0]
    if len(pos)==0 or len(neg)==0:
        return pd.DataFrame()
    #precompute resample indices once so deltas are paired
    boot_idx=[np.concatenate([rng.choice(pos, size=len(pos), replace=True), rng.choice(neg, size=len(neg), replace=True)]) for _ in range(n_boot)]

    def ci(vals):
        a=np.asarray([v for v in vals if v==v], dtype=float)  #drop nan replicates
        if a.size==0:
            return (np.nan, np.nan)
        return (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))

    def auc(yy, pp):
        return roc_auc_score(yy, pp) if (yy.min()!=yy.max()) else np.nan

    rows: List[Dict]=[]

    def add(fs, model, metric, point, vals, note):
        lo,hi=ci(vals)
        rows.append({"target": target, "feature_set": fs, "model": model, "metric": metric,
                     "point_estimate": round(float(point), 6), "ci_low": round(lo, 6),
                     "ci_high": round(hi, 6), "n_bootstrap": n_boot, "split": "test", "notes": note})

    note_strat="stratified bootstrap by label"
    for (fs, model), prob in preds.items():
        prob=np.asarray(prob)
        aucs=[auc(y[ix], prob[ix]) for ix in boot_idx]
        aps=[average_precision_score(y[ix], prob[ix]) if (y[ix].min()!=y[ix].max()) else np.nan for ix in boot_idx]
        add(fs, model, "roc_auc", auc(y, prob), aucs, note_strat)
        add(fs, model, "avg_precision", average_precision_score(y, prob), aps, note_strat)
        #0.5-threshold metrics for expanded logistic, plus xgboost recall
        want_thr=(fs=="expanded" and model=="logistic_regression")
        want_xgb_recall=(fs=="expanded" and model=="xgboost")
        if want_thr or want_xgb_recall:
            yhat_full=(prob>=thr).astype(int)
            metrics=[]
            if want_thr:
                metrics=[("precision@0.5", precision_score), ("recall@0.5", recall_score), ("f1@0.5", f1_score), ("specificity@0.5", None)]
            else:
                metrics=[("recall@0.5", recall_score)]
            for name, fn in metrics:
                vals=[]
                for ix in boot_idx:
                    yy,pp=y[ix],(prob[ix]>=thr).astype(int)
                    if name.startswith("specificity"):
                        tn,fp,fn,tp=confusion_matrix(yy, pp, labels=[0, 1]).ravel()
                        vals.append(tn/(tn+fp) if (tn+fp) else np.nan)
                    else:
                        vals.append(fn(yy, pp, zero_division=0))
                if name.startswith("specificity"):
                    tn,fp,fn,tp=confusion_matrix(y, yhat_full, labels=[0, 1]).ravel()
                    point=tn/(tn+fp) if (tn+fp) else np.nan
                else:
                    point=fn(y, yhat_full, zero_division=0)
                add(fs, model, name, point, vals, "default-threshold metric, threshold fixed at 0.5")

    #paired deltas, expanded vs n_drugs_only on the same resamples
    key_e=("expanded", "logistic_regression")
    key_n=("n_drugs_only", "logistic_regression")
    if key_e in preds and key_n in preds:
        pe,pn=np.asarray(preds[key_e]),np.asarray(preds[key_n])
        dauc,dap=[],[]
        for ix in boot_idx:
            yy=y[ix]
            if yy.min()==yy.max():
                dauc.append(np.nan); dap.append(np.nan); continue
            dauc.append(roc_auc_score(yy, pe[ix])-roc_auc_score(yy, pn[ix]))
            dap.append(average_precision_score(yy, pe[ix])-average_precision_score(yy, pn[ix]))
        note_pair="paired bootstrap, same resampled test rows"
        add("expanded_vs_n_drugs_only", "logistic_regression", "delta_roc_auc", auc(y, pe)-auc(y, pn), dauc, note_pair)
        add("expanded_vs_n_drugs_only", "logistic_regression", "delta_avg_precision", average_precision_score(y, pe)-average_precision_score(y, pn), dap, note_pair)

    return pd.DataFrame(rows)


def build_cohort_summary(df: pd.DataFrame, target: str) -> pd.DataFrame:
    rows: List[Dict]=[]

    def add(metric, value, group="general"):
        rows.append({"group": group, "metric": metric, "value": value})

    add("n_admissions", int(len(df)), "cohort")
    add("has_major_positive_rate", round(float(df["has_major"].mean()), 5), "cohort")
    add("has_major_n_positive", int(df["has_major"].sum()), "cohort")
    if "readmit_30d" in df.columns:
        add("readmit_30d_positive_rate", round(float(df["readmit_30d"].mean()), 5), "cohort")
        add("readmit_30d_n_positive", int(df["readmit_30d"].sum()), "cohort")
    if "subject_id" in df.columns:
        add("n_unique_patients", int(df["subject_id"].nunique()), "cohort")

    for col in ["creatinine_median", "albumin_median", "n_diagnoses"]:
        if col in df.columns:
            add(f"{col}_missing_rate", round(float(df[col].isna().mean()), 5), "missingness")

    for col in ["n_drugs", "age", "los_hours", "n_diagnoses", "creatinine_median", "albumin_median", "n_possible_pairs"]:
        if col in df.columns:
            s=df[col]
            add(f"{col}_mean", round(float(s.mean()), 4), "distribution")
            add(f"{col}_median", round(float(s.median()), 4), "distribution")
            add(f"{col}_p25", round(float(s.quantile(0.25)), 4), "distribution")
            add(f"{col}_p75", round(float(s.quantile(0.75)), 4), "distribution")
            add(f"{col}_min", round(float(s.min()), 4), "distribution")
            add(f"{col}_max", round(float(s.max()), 4), "distribution")

    for col in ["has_ckd", "has_heart_failure", "has_diabetes", "has_liver_disease", "has_dementia", "has_copd"]:
        if col in df.columns:
            add(f"{col}_prevalence", round(float(df[col].mean()), 5), "comorbidity")

    for sev in ["n_major", "n_moderate", "n_minor"]:
        if sev in df.columns:
            add(f"total_{sev}_interaction_rows", int(df[sev].sum()), "detection_layer")
            add(f"admissions_with_{sev.replace('n_', '')}", int((df[sev]>0).sum()), "detection_layer")

    bins=pd.cut(df["n_drugs"], [0, 4, 9, np.inf], labels=["1-4", "5-9", ">=10"])
    for label, count in bins.value_counts().items():
        add(f"mapped_polypharmacy_{label}", int(count), "polypharmacy")

    add("n_rules_implemented", len(RULESET_METADATA), "ruleset")
    sev_counts: Dict[str, int]={}
    cat_counts: Dict[str, int]={}
    for _, _, sev, cat, _ in RULESET_METADATA:
        sev_counts[sev]=sev_counts.get(sev, 0)+1
        cat_counts[cat]=cat_counts.get(cat, 0)+1
    for sev, c in sev_counts.items():
        add(f"rules_severity_{sev}", c, "ruleset")
    for cat, c in cat_counts.items():
        add(f"rules_category_{cat}", c, "ruleset")
    add("rules_age_restricted_ge65", sum(1 for r in RULESET_METADATA if r[4]==65), "ruleset")

    return pd.DataFrame(rows)


def export_risk_queue(df: pd.DataFrame, target: str, feature_sets: Dict[str, List[str]], output_path: str, seed: int=42, top_n: int=20) -> pd.DataFrame:
    """refits the primary logistic model on all rows and writes the admissions ranked by score."""
    if target=="has_major":
        primary_fs,features="expanded",EXPANDED_FEATURES
    else:
        primary_fs,features="expanded_with_ddi",READMISSION_FEATURES
    assert_no_leakage(target, features)

    y=df[target].astype(int)
    pipe=fit_one_model(build_models(y, seed)["logistic_regression"], features)
    pipe.fit(df[features], y)
    risk=pipe.predict_proba(df[features])[:, 1]

    queue=df.copy()
    queue["risk_score"]=risk
    queue["risk_percentile"]=pd.Series(risk).rank(pct=True).to_numpy()
    cols=["subject_id", "hadm_id", "risk_score", "risk_percentile",
          "n_drugs", "n_possible_pairs", "los_hours", "age", "n_diagnoses",
          "creatinine_median", "albumin_median",
          "has_ckd", "has_heart_failure", "has_diabetes", "has_liver_disease", "has_dementia", "has_copd",
          "n_major", "n_moderate", "n_minor", "mean_overlap_hours", "max_overlap_hours",
          "has_major", "readmit_30d"]
    cols=[c for c in cols if c in queue.columns]
    queue=queue[cols].sort_values("risk_score", ascending=False).reset_index(drop=True)
    queue.to_csv(output_path, index=False)
    print(f"\nSaved risk queue ({len(queue):,} admissions) to: {output_path}")
    print(f"Top {top_n} preview:")
    with pd.option_context("display.max_columns", None, "display.width", 200):
        print(queue.head(top_n).to_string(index=False))
    return queue


def save_plots(y_true, y_prob, threshold_table: pd.DataFrame, calibration_df: pd.DataFrame, plots_dir: str):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import roc_curve
    except Exception as e:
        print(f"Plotting skipped ({e}).")
        return
    import os
    os.makedirs(plots_dir, exist_ok=True)

    #pr curve
    p,r,_=precision_recall_curve(y_true, y_prob)
    plt.figure(); plt.plot(r, p); plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.title("Precision-Recall (expanded logistic)"); plt.grid(alpha=.3)
    plt.savefig(f"{plots_dir}/rxguardian_pr_curve.png", dpi=150, bbox_inches="tight"); plt.close()

    #roc curve
    fpr,tpr,_=roc_curve(y_true, y_prob)
    plt.figure(); plt.plot(fpr, tpr); plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("1 - Specificity"); plt.ylabel("Recall"); plt.title("ROC (expanded logistic)"); plt.grid(alpha=.3)
    plt.savefig(f"{plots_dir}/rxguardian_roc_curve.png", dpi=150, bbox_inches="tight"); plt.close()

    #calibration
    if len(calibration_df):
        plt.figure(); plt.plot(calibration_df["mean_predicted_prob"], calibration_df["observed_frequency"], "o-")
        plt.plot([0, 1], [0, 1], "--", color="gray"); plt.xlabel("Mean predicted probability")
        plt.ylabel("Observed frequency"); plt.title("Calibration (expanded logistic)"); plt.grid(alpha=.3)
        plt.savefig(f"{plots_dir}/rxguardian_calibration.png", dpi=150, bbox_inches="tight"); plt.close()

    #workload vs recall
    grid=threshold_table[threshold_table["threshold_type"].str.startswith("grid_")].sort_values("recall")
    if len(grid):
        plt.figure(); plt.plot(grid["recall"], grid["alerts_per_true_positive"], "o-")
        plt.xlabel("Recall"); plt.ylabel("Pharmacist reviews per major interaction caught")
        plt.title("Triage workload vs recall"); plt.grid(alpha=.3)
        plt.savefig(f"{plots_dir}/rxguardian_workload.png", dpi=150, bbox_inches="tight"); plt.close()
    print(f"Saved plots to: {plots_dir}")


def run(args: Args) -> Dict[str, pd.DataFrame]:
    np.random.seed(args.seed)

    if args.self_test:
        print("SELF TEST: building synthetic cohort (results are synthetic and must not be reported).")
        df=make_synthetic_features(seed=args.seed)
    elif args.input_csv:
        print(f"Loading features from CSV: {args.input_csv}")
        df=load_features_from_csv(args.input_csv)
    else:
        if not args.project:
            raise SystemExit("--project is required unless --input_csv or --self_test is used.")
        print("Querying admission-level features from BigQuery...")
        df=query_features(args.project, args.dataset, limit=args.limit)
    print(f"Loaded {len(df):,} admissions; columns: {', '.join(df.columns)}")

    work=df[df["age"]>=65].copy() if args.elderly_only else df

    metrics_df,fitted,coef_table,threshold_table,calibration_df,boot_inputs=train_and_evaluate(work, target=args.target, do_cv=args.do_cv, elderly_only=False,
                                                                                               split=args.split, recall_target=args.recall_target, seed=args.seed)

    cohort=build_cohort_summary(work, args.target)

    bootstrap_df=pd.DataFrame()
    if getattr(args, "bootstrap_ci", False):
        print(f"\nComputing bootstrap 95% CIs ({args.n_bootstrap} stratified resamples, paired deltas)...")
        bootstrap_df=compute_bootstrap_ci(boot_inputs, target=args.target, n_boot=args.n_bootstrap, seed=args.seed)
        if not bootstrap_df.empty:
            bootstrap_df.to_csv(args.bootstrap_path, index=False)
            print(f"Saved bootstrap CIs -> {args.bootstrap_path}")
            print(bootstrap_df.to_string(index=False))

    metrics_df.to_csv(args.metrics_path, index=False); print(f"\nSaved metrics -> {args.metrics_path}")
    cohort.to_csv(args.cohort_path, index=False); print(f"Saved cohort summary -> {args.cohort_path}")
    if not threshold_table.empty:
        threshold_table.to_csv(args.threshold_path, index=False); print(f"Saved threshold table -> {args.threshold_path}")
    if not calibration_df.empty:
        calibration_df.to_csv(args.calibration_path, index=False); print(f"Saved calibration -> {args.calibration_path}")
    if not coef_table.empty:
        coef_table.to_csv(args.coef_path, index=False); print(f"Saved logistic coefficients -> {args.coef_path}")
        print("\nLogistic coefficients / odds ratios (expanded):")
        print(coef_table.to_string(index=False))

    queue=pd.DataFrame()
    if args.export_queue:
        queue=export_risk_queue(work, args.target, get_feature_sets(args.target), args.queue_path, seed=args.seed, top_n=args.top_n)

    if args.save_plots and not threshold_table.empty:
        primary_fs="expanded" if args.target=="has_major" else "expanded_with_ddi"
        features=get_feature_sets(args.target)[primary_fs]
        y=work[args.target].astype(int).reset_index(drop=True)
        wk=work.reset_index(drop=True)
        tr,te=make_split(wk, y, args.split, args.seed)
        pipe=fit_one_model(build_models(y.iloc[tr], args.seed)["logistic_regression"], features)
        pipe.fit(wk.iloc[tr][features], y.iloc[tr])
        save_plots(y.iloc[te], pipe.predict_proba(wk.iloc[te][features])[:, 1], threshold_table, calibration_df, args.plots_dir)

    results={"metrics": metrics_df, "cohort": cohort, "coefficients": coef_table, "threshold_table": threshold_table, "calibration": calibration_df, "queue": queue, "bootstrap": bootstrap_df}
    print_manuscript_summary(results, args.target)
    return results


def print_manuscript_summary(results: Dict[str, pd.DataFrame], target: str) -> None:
    """prints the headline numbers for the manuscript tables."""
    m=results["metrics"]
    print("\n"+"="*72)
    print("SUMMARY OF HEADLINE NUMBERS FOR THE MANUSCRIPT TABLES")
    print("(computed from the data loaded in this run; the table labels refer to the main analysis)")
    print("="*72)

    def cell(fs, model, ttype, col):
        r=m[(m.feature_set==fs) & (m.model==model) & (m.eval_type=="test") & (m.threshold_type==ttype)]
        return float(r[col].iloc[0]) if len(r) else float("nan")

    if target=="has_major":
        print("\n[Table 3] Default-threshold test metrics (acc / prec / recall / spec / F1 / AUC / AP):")
        for fs in ["n_drugs_only", "core_3", "expanded"]:
            print(f"  {fs:14s} LR  "
                  f"acc={cell(fs,'logistic_regression','default_0.5','accuracy'):.3f} "
                  f"P={cell(fs,'logistic_regression','default_0.5','precision'):.3f} "
                  f"R={cell(fs,'logistic_regression','default_0.5','recall'):.3f} "
                  f"spec={cell(fs,'logistic_regression','default_0.5','specificity'):.3f} "
                  f"F1={cell(fs,'logistic_regression','default_0.5','f1'):.3f} "
                  f"AUC={cell(fs,'logistic_regression','default_0.5','roc_auc'):.3f} "
                  f"AP={cell(fs,'logistic_regression','default_0.5','avg_precision'):.3f}")
        for model in ["random_forest", "xgboost"]:
            if (m.model==model).any():
                print(f"  expanded       {model:14s} "
                      f"acc={cell('expanded',model,'default_0.5','accuracy'):.3f} "
                      f"R={cell('expanded',model,'default_0.5','recall'):.3f} "
                      f"AUC={cell('expanded',model,'default_0.5','roc_auc'):.3f}")
    if not results["coefficients"].empty:
        print("\n[Table 4] Expanded logistic coefficients / odds ratios (top rows):")
        print(results["coefficients"].head(6).to_string(index=False))
    if not results["threshold_table"].empty:
        named=results["threshold_table"][~results["threshold_table"].threshold_type.str.startswith("grid_")]
        print("\n[Table 5] Operating points (threshold / P / R / spec / alerts-per-TP / fraction flagged):")
        print(named[["threshold_type", "threshold", "precision", "recall", "specificity", "alerts_per_true_positive", "pct_cohort_flagged"]].to_string(index=False))
    if not results["calibration"].empty:
        print(f"\nBrier score: {results['calibration']['brier_score'].iloc[0]:.4f}")
    print("="*72+"\n")


def main_notebook(project: str=None, dataset: str="rxguardian", **kwargs) -> Dict[str, pd.DataFrame]:
    """entry point for Colab or Jupyter, returns a dict of result DataFrames."""
    args=Args(project=project, dataset=dataset, **kwargs)
    return run(args)


def _parse_cli(argv=None) -> Args:
    p=argparse.ArgumentParser(description="Fits and evaluates the models that rank admissions for pharmacist review.")
    p.add_argument("--project", default=None)
    p.add_argument("--dataset", default="rxguardian")
    p.add_argument("--target", default="has_major", choices=["has_major", "readmit_30d"])
    p.add_argument("--do_cv", action="store_true")
    p.add_argument("--elderly_only", action="store_true")
    p.add_argument("--split", default="grouped", choices=["grouped", "stratified"])
    p.add_argument("--recall_target", type=float, default=0.80)
    p.add_argument("--export_queue", action="store_true")
    p.add_argument("--save_plots", action="store_true")
    p.add_argument("--input_csv", default=None)
    p.add_argument("--self_test", action="store_true")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--queue_path", default="rxguardian_risk_queue.csv")
    p.add_argument("--metrics_path", default="rxguardian_model_metrics.csv")
    p.add_argument("--coef_path", default="rxguardian_logistic_coefficients.csv")
    p.add_argument("--threshold_path", default="rxguardian_threshold_table.csv")
    p.add_argument("--cohort_path", default="rxguardian_cohort_summary.csv")
    p.add_argument("--calibration_path", default="rxguardian_calibration.csv")
    p.add_argument("--plots_dir", default=".")
    p.add_argument("--top_n", type=int, default=20)
    p.add_argument("--bootstrap_ci", action="store_true", help="Compute bootstrap 95%% CIs on the test set.")
    p.add_argument("--n_bootstrap", type=int, default=1000)
    p.add_argument("--bootstrap_path", default="rxguardian_bootstrap_ci.csv")
    ns=p.parse_args(argv)
    return Args(**vars(ns))


def main(argv=None) -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    run(_parse_cli(argv))


if __name__=="__main__":
    main()
