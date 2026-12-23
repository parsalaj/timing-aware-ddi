-- co-listing comparator behind supplementary table S14 (MIMIC-IV v3.1, BigQuery)
-- run the four CREATE statements in S3_detection_logic.sql first, and swap `rxguardian-478023.rxguardian` for your own project.dataset.
-- colisted_no_timing counts every rule-matched pair of drugs listed in the same admission, with no overlap requirement.
-- timing_aware_2h counts the pairs kept by the two-hour rule. both sides count distinct pair-admissions.
WITH admission_drugs AS (
  SELECT DISTINCT subject_id, hadm_id, generic, class
  FROM `rxguardian-478023.rxguardian.rxg_source_meds`
),
colisted_pairs AS (
  SELECT
    a.subject_id, a.hadm_id,
    a.generic AS drug_a, b.generic AS drug_b,
    a.class   AS class_a, b.class  AS class_b
  FROM admission_drugs a
  JOIN admission_drugs b
    ON  a.subject_id = b.subject_id
    AND a.hadm_id    = b.hadm_id
    AND a.generic    < b.generic
),
colisted_matched AS (
  SELECT DISTINCT p.subject_id, p.hadm_id, p.drug_a, p.drug_b, r.severity
  FROM colisted_pairs p
  JOIN `rxguardian-478023.rxguardian.rxg_rules` r
    ON (
         (r.rule_type = 'generic+generic' AND (
           (p.drug_a = r.left_generic AND p.drug_b = r.right_generic) OR
           (p.drug_b = r.left_generic AND p.drug_a = r.right_generic)))
      OR (r.rule_type = 'generic+class' AND (
           (p.drug_a = r.left_generic AND p.class_b = r.right_class) OR
           (p.drug_b = r.left_generic AND p.class_a = r.right_class)))
      OR (r.rule_type = 'class+generic' AND (
           (p.class_a = r.left_class AND p.drug_b = r.right_generic) OR
           (p.class_b = r.left_class AND p.drug_a = r.right_generic)))
      OR (r.rule_type = 'class+class' AND (
           (p.class_a = r.left_class AND p.class_b = r.right_class) OR
           (p.class_b = r.left_class AND p.class_a = r.right_class)))
       )
  JOIN `physionet-data.mimiciv_3_1_hosp.patients` pt
    ON p.subject_id = pt.subject_id
  WHERE (r.min_age IS NULL OR pt.anchor_age >= r.min_age)
),
timing_aware_matched AS (
  SELECT DISTINCT subject_id, hadm_id, drug_a, drug_b, severity
  FROM `rxguardian-478023.rxguardian.rxg_interactions`
)
SELECT
  'colisted_no_timing'  AS alerting_mode,
  severity,
  COUNT(*)              AS distinct_pair_admissions,
  COUNT(DISTINCT CONCAT(CAST(subject_id AS STRING), '-', CAST(hadm_id AS STRING))) AS admissions
FROM colisted_matched
GROUP BY severity
UNION ALL
SELECT
  'timing_aware_2h'     AS alerting_mode,
  severity,
  COUNT(*)              AS distinct_pair_admissions,
  COUNT(DISTINCT CONCAT(CAST(subject_id AS STRING), '-', CAST(hadm_id AS STRING))) AS admissions
FROM timing_aware_matched
GROUP BY severity
ORDER BY alerting_mode, severity;
