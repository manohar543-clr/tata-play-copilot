-- Q1: Revenue by plan for successful recharges
SELECT
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue_inr,
    ROUND(AVG(r.amount_inr), 2) AS avg_recharge_inr,
    COUNT(DISTINCT s.subscriber_id) AS distinct_subscribers
FROM recharges AS r
INNER JOIN subscribers AS s
    ON r.subscriber_id = s.subscriber_id
INNER JOIN plans AS p
    ON s.plan_id = p.plan_id
WHERE LOWER(TRIM(r.status)) = 'success'
GROUP BY p.plan_name
ORDER BY total_revenue_inr DESC;


-- Q2: Subscribers who never had a successful recharge
SELECT
    s.*
FROM subscribers AS s
LEFT JOIN recharges AS r
    ON s.subscriber_id = r.subscriber_id
   AND LOWER(TRIM(r.status)) = 'success'
WHERE r.recharge_id IS NULL;


-- Q3: Ranking subscribers within each city by total successful spend
WITH sub_spend AS (
    SELECT
        s.subscriber_id,
        s.city,
        COALESCE(SUM(r.amount_inr), 0) AS total_spent
    FROM subscribers AS s
    INNER JOIN recharges AS r
        ON s.subscriber_id = r.subscriber_id
    WHERE LOWER(TRIM(r.status)) = 'success'
    GROUP BY s.subscriber_id, s.city
)
SELECT
    subscriber_id,
    city,
    total_spent,
    RANK() OVER (PARTITION BY city ORDER BY total_spent DESC) AS spend_rank,
    DENSE_RANK() OVER (PARTITION BY city ORDER BY total_spent DESC) AS dense_spend_rank,
    ROW_NUMBER() OVER (PARTITION BY city ORDER BY total_spent DESC, subscriber_id ASC) AS row_num_rank
FROM sub_spend
ORDER BY city ASC, row_num_rank ASC;


-- Q4: Running total of successful recharges for subscriber TP00010
SELECT
    recharge_id,
    subscriber_id,
    recharge_date,
    amount_inr,
    SUM(amount_inr) OVER (
        ORDER BY recharge_date ASC, recharge_id ASC
    ) AS running_total_inr
FROM recharges
WHERE subscriber_id = 'TP00010'
  AND LOWER(TRIM(status)) = 'success'
ORDER BY recharge_date ASC, recharge_id ASC;