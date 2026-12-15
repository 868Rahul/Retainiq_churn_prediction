SELECT model_version, risk, COUNT(*) AS scores, AVG(probability) AS mean_score,
 AVG(latency_ms) AS mean_scoring_ms, COUNT(outcome) AS labeled,
 AVG(CAST(outcome AS FLOAT)) AS observed_churn
FROM prediction_logs GROUP BY model_version, risk ORDER BY model_version, risk;
