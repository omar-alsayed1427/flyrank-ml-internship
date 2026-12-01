-- Each pair describes adjacent seven-day observation and outcome windows.
WITH periods(name, feature_start, feature_end, outcome_start, outcome_end) AS (
    VALUES
        ('develop', DATE '2026-04-01', DATE '2026-04-08', DATE '2026-04-08', DATE '2026-04-15'),
        ('holdout', DATE '2026-04-15', DATE '2026-04-22', DATE '2026-04-22', DATE '2026-04-29')
),
daily AS (
    SELECT report_date, client_hash_id AS client_id, content_hash_id AS content_id,
           gsc_impressions, gsc_clicks, gsc_sum_position
    FROM read_parquet(getvariable('fact_files'))
),
coverage AS (
    SELECT client_hash_id AS client_id, MIN(CAST(gsc_data_start AS DATE)) AS search_start
    FROM read_parquet(getvariable('client_files'))
    GROUP BY client_id
),
page_windows AS (
    SELECT p.name, CAST(d.client_id AS VARCHAR) AS client_id,
           CAST(d.content_id AS VARCHAR) AS content_id,
           CASE WHEN d.report_date < p.feature_end THEN 'feature' ELSE 'outcome' END AS window_name,
           SUM(COALESCE(d.gsc_impressions, 0)) AS impressions,
           SUM(COALESCE(d.gsc_clicks, 0)) AS clicks,
           SUM(d.gsc_sum_position) FILTER (WHERE d.gsc_sum_position > 0)
               / NULLIF(SUM(d.gsc_impressions) FILTER (WHERE d.gsc_sum_position > 0), 0) AS position
    FROM daily d
    JOIN periods p ON (d.report_date >= p.feature_start AND d.report_date < p.feature_end)
                   OR (d.report_date >= p.outcome_start AND d.report_date < p.outcome_end)
    JOIN coverage c ON c.client_id = d.client_id AND c.search_start <= p.feature_start
    WHERE d.client_id IS NOT NULL AND d.content_id IS NOT NULL
    GROUP BY 1, 2, 3, 4
),
observable_clients AS (
    SELECT m.name, m.client_id
    FROM page_windows m
    WHERE m.window_name = 'outcome'
    GROUP BY 1, 2 HAVING SUM(m.impressions) > 0
)
SELECT f.name AS cohort, f.client_id, f.content_id,
       f.impressions AS prior_impressions, f.clicks AS prior_clicks, f.position AS prior_position,
       COALESCE(o.impressions, 0) AS outcome_impressions
FROM page_windows f
JOIN observable_clients c ON c.name = f.name AND c.client_id = f.client_id
LEFT JOIN page_windows o ON o.name = f.name AND o.client_id = f.client_id
                        AND o.content_id = f.content_id AND o.window_name = 'outcome'
WHERE f.window_name = 'feature'
ORDER BY cohort, client_id, content_id
