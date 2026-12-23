-- overlap-threshold sensitivity behind supplementary table S9 (MIMIC-IV v3.1, BigQuery)
-- run the four CREATE statements in S3_detection_logic.sql first, and swap `rxguardian-478023.rxguardian` for your own project.dataset.
-- pairs are computed once and then counted at 0, 1, 2, 4, and 8 hours.
-- the 0-hour row means any positive overlap. the 2-hour row reproduces the main detection counts.
WITH overlapping_pairs AS (
  SELECT
    a.subject_id,
    a.hadm_id,
    CASE WHEN a.generic < b.generic THEN a.generic ELSE b.generic END AS drug_a,
    CASE WHEN a.generic < b.generic THEN b.generic ELSE a.generic END AS drug_b,
    CASE WHEN a.generic < b.generic THEN a.class   ELSE b.class   END AS class_a,
    CASE WHEN a.generic < b.generic THEN b.class   ELSE a.class   END AS class_b,
    TIMESTAMP_DIFF(LEAST(a.end_time, b.end_time),
                   GREATEST(a.start_time, b.start_time), SECOND) / 3600.0 AS overlap_hours
  FROM `rxguardian-478023.rxguardian.rxg_source_meds` a
  JOIN `rxguardian-478023.rxguardian.rxg_source_meds` b
    ON  a.subject_id = b.subject_id
    AND a.hadm_id    = b.hadm_id
    AND a.generic    < b.generic
  WHERE GREATEST(a.start_time, b.start_time) < LEAST(a.end_time, b.end_time)
),
matched AS (
  SELECT p.subject_id, p.hadm_id, p.overlap_hours, r.severity
  FROM overlapping_pairs p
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
)
SELECT
  t AS overlap_threshold_hours,
  COUNTIF(severity = 'major')                                    AS major_rows,
  COUNTIF(severity = 'moderate')                                 AS moderate_rows,
  COUNTIF(severity = 'minor')                                    AS minor_rows,
  COUNT(DISTINCT IF(severity = 'major',
        CONCAT(CAST(subject_id AS STRING), '-', CAST(hadm_id AS STRING)), NULL))
                                                                 AS admissions_with_major
FROM matched, UNNEST([0.0, 1.0, 2.0, 4.0, 8.0]) AS t
WHERE overlap_hours >= t
GROUP BY t
ORDER BY t;
