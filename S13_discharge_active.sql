-- admissions with a flagged pair still co-active near discharge, behind supplementary table S13 (MIMIC-IV v3.1, BigQuery)
-- run the four CREATE statements in S3_detection_logic.sql first, and swap `rxguardian-478023.rxguardian` for your own project.dataset.
-- admissions.dischtime is a DATETIME, so it is cast to TIMESTAMP before it is compared with the medication times.
-- returns one row per severity. the published table uses admissions_total and admissions_active_last_24h.
-- the row-level columns repeat each flagged row once per co-active window of the same drug pair, so they overcount.
WITH inter AS (
  SELECT
    i.subject_id, i.hadm_id, i.drug_a, i.drug_b, i.severity,
    TIMESTAMP(a.dischtime) AS dischtime
  FROM `rxguardian-478023.rxguardian.rxg_interactions` i
  JOIN `physionet-data.mimiciv_3_1_hosp.admissions` a
    USING (hadm_id)
  WHERE a.dischtime IS NOT NULL
),
windows AS (
  SELECT
    s.subject_id, s.hadm_id,
    CASE WHEN s.generic < t.generic THEN s.generic ELSE t.generic END AS drug_a,
    CASE WHEN s.generic < t.generic THEN t.generic ELSE s.generic END AS drug_b,
    LEAST(s.end_time, t.end_time) AS coactive_end
  FROM `rxguardian-478023.rxguardian.rxg_source_meds` s
  JOIN `rxguardian-478023.rxguardian.rxg_source_meds` t
    ON  s.subject_id = t.subject_id
    AND s.hadm_id    = t.hadm_id
    AND s.generic    < t.generic
  WHERE GREATEST(s.start_time, t.start_time) < LEAST(s.end_time, t.end_time)
    AND TIMESTAMP_DIFF(LEAST(s.end_time, t.end_time),
                       GREATEST(s.start_time, t.start_time), SECOND) / 3600.0 >= 2.0
),
joined AS (
  SELECT i.severity, i.subject_id, i.hadm_id, i.dischtime, w.coactive_end
  FROM inter i
  JOIN windows w
    ON  i.subject_id = w.subject_id AND i.hadm_id = w.hadm_id
    AND i.drug_a = w.drug_a AND i.drug_b = w.drug_b
)
SELECT
  severity,
  COUNT(*)                                                          AS flagged_rows_total,
  COUNTIF(coactive_end >= dischtime)                                AS rows_active_at_discharge,
  ROUND(100 * SAFE_DIVIDE(COUNTIF(coactive_end >= dischtime), COUNT(*)), 1)
                                                                    AS pct_active_at_discharge,
  COUNTIF(coactive_end >= TIMESTAMP_SUB(dischtime, INTERVAL 24 HOUR))
                                                                    AS rows_active_last_24h,
  ROUND(100 * SAFE_DIVIDE(COUNTIF(coactive_end >= TIMESTAMP_SUB(dischtime, INTERVAL 24 HOUR)),
                          COUNT(*)), 1)                             AS pct_active_last_24h,
  COUNT(DISTINCT CONCAT(CAST(subject_id AS STRING), '-', CAST(hadm_id AS STRING)))
                                                                    AS admissions_total,
  COUNT(DISTINCT IF(coactive_end >= TIMESTAMP_SUB(dischtime, INTERVAL 24 HOUR),
        CONCAT(CAST(subject_id AS STRING), '-', CAST(hadm_id AS STRING)), NULL))
                                                                    AS admissions_active_last_24h
FROM joined
GROUP BY severity
ORDER BY severity;
