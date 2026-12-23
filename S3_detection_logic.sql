-- supplementary file S3: detection and feature-aggregation SQL (MIMIC-IV v3.1, BigQuery)
-- to run: swap `rxguardian-478023.rxguardian` for your own project.dataset, load
-- S1_mapping_table.csv into rxg_drug_map and S2_ruleset.csv into rxg_rules, then run in order.
-- the last query also uses {project_id}/{dataset_id}/{limit_clause} placeholders.
-- creates tables/views in your dataset only; source MIMIC tables are not modified.

--params (coactive_hours is the overlap threshold)
CREATE OR REPLACE TABLE `rxguardian-478023.rxguardian.rxg_params` AS
SELECT
  2.0 AS coactive_hours,
  5   AS poly_threshold,   --unused here
  65  AS beers_min_age;   --unused here, age gate comes from rules.min_age

--one row per order line, mapped to generic/class
CREATE OR REPLACE VIEW `rxguardian-478023.rxguardian.rxg_source_meds` AS
SELECT
  m.subject_id,
  m.hadm_id,
  m.src_mod,
  m.src_table,
  LOWER(m.raw_name) AS raw_name,
  dm.generic,
  dm.class,
  m.start_time,
  m.end_time,
  m.route
FROM (
  SELECT
    pr.subject_id,
    pr.hadm_id,
    'hosp' AS src_mod,
    'prescriptions' AS src_table,
    pr.drug AS raw_name,
    TIMESTAMP(pr.starttime) AS start_time,
    TIMESTAMP(pr.stoptime)  AS end_time,
    pr.route
  FROM `physionet-data.mimiciv_3_1_hosp.prescriptions` pr
  WHERE pr.hadm_id IS NOT NULL
    AND pr.starttime IS NOT NULL
    AND pr.stoptime  IS NOT NULL
    AND pr.stoptime  > pr.starttime

  UNION ALL

  SELECT
    ie.subject_id,
    ie.hadm_id,
    'icu' AS src_mod,
    'inputevents' AS src_table,
    di.label AS raw_name,
    TIMESTAMP(ie.starttime) AS start_time,
    TIMESTAMP(ie.endtime)   AS end_time,
    'IV' AS route
  FROM `physionet-data.mimiciv_3_1_icu.inputevents` ie
  JOIN `physionet-data.mimiciv_3_1_icu.d_items` di USING (itemid)
  WHERE ie.hadm_id IS NOT NULL
    AND ie.starttime IS NOT NULL
    AND ie.endtime   IS NOT NULL
    AND ie.endtime   > ie.starttime
) AS m
LEFT JOIN `rxguardian-478023.rxguardian.rxg_drug_map` dm
  ON LOWER(m.raw_name) = dm.src_name
WHERE dm.generic IS NOT NULL;

--co-active pairs: one row per overlapping pair of order lines, so a drug pair can repeat within an admission
CREATE OR REPLACE VIEW `rxguardian-478023.rxguardian.rxg_pairs_coactive` AS
WITH p AS (SELECT * FROM `rxguardian-478023.rxguardian.rxg_params`)
SELECT
  a.subject_id,
  a.hadm_id,
  CASE WHEN a.generic < b.generic THEN a.generic ELSE b.generic END AS drug_a,
  CASE WHEN a.generic < b.generic THEN b.generic ELSE a.generic END AS drug_b,
  CASE WHEN a.generic < b.generic THEN a.class   ELSE b.class   END AS class_a,
  CASE WHEN a.generic < b.generic THEN b.class   ELSE a.class   END AS class_b,
  TIMESTAMP_DIFF(
    LEAST(a.end_time, b.end_time),
    GREATEST(a.start_time, b.start_time),
    SECOND
  ) / 3600.0 AS overlap_hours
FROM `rxguardian-478023.rxguardian.rxg_source_meds` a
JOIN `rxguardian-478023.rxguardian.rxg_source_meds` b
  ON a.subject_id = b.subject_id
 AND a.hadm_id   = b.hadm_id
 AND a.generic   < b.generic
WHERE
  GREATEST(a.start_time, b.start_time) < LEAST(a.end_time, b.end_time)
  AND TIMESTAMP_DIFF(
        LEAST(a.end_time, b.end_time),
        GREATEST(a.start_time, b.start_time),
        SECOND
      ) / 3600.0 >= (SELECT coactive_hours FROM p);

--rule matching, incl the age gate for R009
CREATE OR REPLACE VIEW `rxguardian-478023.rxguardian.rxg_interactions` AS
WITH pairs AS (
  SELECT * FROM `rxguardian-478023.rxguardian.rxg_pairs_coactive`
),
rules AS (
  SELECT * FROM `rxguardian-478023.rxguardian.rxg_rules`
),
patients AS (
  SELECT subject_id, anchor_age
  FROM `physionet-data.mimiciv_3_1_hosp.patients`
)
SELECT
  pairs.subject_id,
  pairs.hadm_id,
  pairs.drug_a,
  pairs.drug_b,
  pairs.class_a,
  pairs.class_b,
  pairs.overlap_hours,
  rules.rule_id,
  rules.rule_type,
  rules.severity,
  rules.evidence,
  rules.rationale,
  rules.source,
  rules.min_age
FROM pairs
JOIN rules
ON (
     (rules.rule_type = 'generic+generic' AND (
       (pairs.drug_a = rules.left_generic  AND pairs.drug_b = rules.right_generic) OR
       (pairs.drug_b = rules.left_generic  AND pairs.drug_a = rules.right_generic)
     ))
     OR
     (rules.rule_type = 'generic+class' AND (
       (pairs.drug_a = rules.left_generic  AND pairs.class_b = rules.right_class) OR
       (pairs.drug_b = rules.left_generic  AND pairs.class_a = rules.right_class)
     ))
     OR
     (rules.rule_type = 'class+generic' AND (
       (pairs.class_a = rules.left_class   AND pairs.drug_b = rules.right_generic) OR
       (pairs.class_b = rules.left_class   AND pairs.drug_a = rules.right_generic)
     ))
     OR
     (rules.rule_type = 'class+class' AND (
       (pairs.class_a = rules.left_class   AND pairs.class_b = rules.right_class) OR
       (pairs.class_b = rules.left_class   AND pairs.class_a = rules.right_class)
     ))
   )
JOIN patients ON pairs.subject_id = patients.subject_id
WHERE (rules.min_age IS NULL OR patients.anchor_age >= rules.min_age);

--admission-level features and the has_major label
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
