-- flagged drug pairs ranked by count, behind Table 2 (MIMIC-IV v3.1, BigQuery)
-- run the four CREATE statements in S3_detection_logic.sql first, and swap `rxguardian-478023.rxguardian` for your own project.dataset.
-- Table 2 shows the ten most frequent pairs with n_interaction_rows, n_unique_admissions, and mean_overlap_hours.
SELECT
  drug_a,
  drug_b,
  severity,
  COUNT(*) AS n_interaction_rows,
  COUNT(DISTINCT CONCAT(CAST(subject_id AS STRING), '-', CAST(hadm_id AS STRING))) AS n_unique_admissions,
  AVG(overlap_hours) AS mean_overlap_hours,
  APPROX_QUANTILES(overlap_hours, 100)[OFFSET(50)] AS median_overlap_hours,
  'rxguardian-478023.rxguardian.rxg_interactions' AS source_view
FROM `rxguardian-478023.rxguardian.rxg_interactions`
GROUP BY drug_a, drug_b, severity
ORDER BY n_interaction_rows DESC;
