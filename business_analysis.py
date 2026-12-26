import pandas as pd
import duckdb
import json

orders = pd.read_csv("cleaned_orders.csv")
raw = pd.read_csv("orders.csv")
stores = pd.read_csv("stores.csv")
rider = pd.read_csv("cost_rider_by_hour.csv")
assignment = pd.read_csv("experiment_assignment.csv")

with open("cost_sheet.json") as f:
    costs = json.load(f)

con = duckdb.connect()

con.register("orders", orders)
con.register("raw_orders", raw)
con.register("stores", stores)
con.register("rider", rider)
con.register("assignment", assignment)

# Orders since launch
con.execute("""
CREATE VIEW launch AS
SELECT *
FROM orders
WHERE created_at_ist >= '2026-09-28'
""")

# Unit economics calculation
con.execute(f"""
CREATE VIEW economics AS
SELECT l.*,
    {costs["gross_margin_on_goods"]} *
    (l.gmv - l.discount) + l.delivery_fee AS net_revenue,
    r.rider_cost_per_order AS rider_cost,
    {costs["packaging_cost_per_order"]} AS packaging_cost
FROM launch l
JOIN rider r ON l.hour = r.hour
""")

# Total night store costs by city
con.execute(f"""
CREATE VIEW night_cost AS
SELECT city,
    COUNT(*) *
    (SELECT DATE_DIFF(
        'day',
        DATE '2026-09-28',
        MAX(CAST(created_at_ist AS DATE))
    ) + 1 FROM launch) *
    {costs["night_store_cost_per_store_per_night_inr"]}
    AS store_cost
FROM stores
WHERE night_enabled = TRUE
GROUP BY city
""")

# City and hour-band profitability
con.execute("""
CREATE VIEW margin AS
SELECT e.city, e.hour_band,
    COUNT(*) AS order_count,
    SUM(gmv) AS gmv,
    SUM(net_revenue) AS net_revenue,
    SUM(rider_cost) AS rider_cost,
    SUM(packaging_cost) AS packaging_cost,
    CASE WHEN e.hour_band = 'Night'
        THEN MAX(n.store_cost)
        ELSE 0 END AS store_cost
FROM economics e
LEFT JOIN night_cost n ON e.city = n.city
GROUP BY e.city, e.hour_band
""")

queries = {
    "Q1": """
        SELECT COUNT(*) AS delivered_orders
        FROM orders
    """,

    "Q2": """
        SELECT city,
            ROUND(SUM(net_gmv), 2) AS net_gmv
        FROM launch
        GROUP BY city
        ORDER BY net_gmv DESC
    """,

    "Q3": """
        SELECT ROUND(
            100.0 * COUNT(*) FILTER (
                WHERE hour_band = 'Night'
            ) / COUNT(*), 2
        ) AS night_share
        FROM launch
    """,

    "Q4": """
        SELECT hour_band,
            ROUND(AVG(gmv), 2) AS aov
        FROM launch
        GROUP BY hour_band
    """,

    "Q5": """
        SELECT hour_band,
            ROUND(
                AVG(CAST(on_time AS INTEGER)) * 100,
                2
            ) AS on_time_percentage
        FROM launch
        GROUP BY hour_band
    """,

    "Q6": """
        SELECT hour_band,
            ROUND(
                SUM(net_revenue - rider_cost
                    - packaging_cost - store_cost)
                / SUM(order_count), 2
            ) AS margin_per_order
        FROM margin
        GROUP BY hour_band
    """,

    "Q7": """
        SELECT city,
            ROUND(
                (net_revenue - rider_cost
                 - packaging_cost - store_cost)
                / order_count, 2
            ) AS margin_per_order
        FROM margin
        WHERE hour_band = 'Night'
        ORDER BY margin_per_order
        LIMIT 1
    """,

    "Q8": """
        WITH repeat_users AS (
            SELECT customer_id, COUNT(*) AS order_count
            FROM launch
            WHERE hour_band = 'Night'
            GROUP BY customer_id
        )
        SELECT ROUND(
            AVG(CASE WHEN order_count >= 2
                THEN 100.0 ELSE 0 END), 2
        ) AS repeat_rate
        FROM repeat_users
    """,

    "Q9": """
        SELECT hour_band,
            ROUND(
                SUM(refund_amount) * 100.0 / SUM(gmv),
                2
            ) AS refund_rate
        FROM launch
        GROUP BY hour_band
    """,

    "Q10": """
        SELECT COUNT(*) - COUNT(DISTINCT order_id)
            AS duplicates_removed
        FROM raw_orders
    """,

    "Q11": """
        SELECT COUNT(*) AS utc_rows
        FROM raw_orders
        WHERE created_at LIKE '%Z'
    """,

    "Q12": """
        WITH frequencies AS (
            SELECT a.experiment_group,
                COUNT(l.order_id) * 1.0 /
                COUNT(DISTINCT a.customer_id) AS frequency
            FROM assignment a
            LEFT JOIN launch l
                ON a.customer_id = l.customer_id
                AND l.hour_band = 'Night'
            GROUP BY a.experiment_group
        )
        SELECT
            ROUND(MAX(CASE WHEN experiment_group =
                'free_delivery' THEN frequency END), 4)
                AS free_delivery,

            ROUND(MAX(CASE WHEN experiment_group =
                'control' THEN frequency END), 4)
                AS control,

            ROUND(100.0 * (
                MAX(CASE WHEN experiment_group =
                    'free_delivery' THEN frequency END) /
                MAX(CASE WHEN experiment_group =
                    'control' THEN frequency END) - 1
            ), 2) AS lift_percentage
        FROM frequencies
    """
}

# Execute all 12 questions
answers = []

for question, query in queries.items():
    result = con.execute(query).df()

    print("\n", question)
    print(result.to_string(index=False))

    answers.append({
        "Question": question,
        "Answer": result.to_json(orient="records"),
        "SQL_Query": query.strip()
    })

# Save answers and queries
pd.DataFrame(answers).to_csv(
    "business_answers.csv", index=False
)

# Save city-wise unit economics
con.execute("""
SELECT *,
    (net_revenue - rider_cost - packaging_cost
     - store_cost) / order_count AS margin_per_order
FROM margin
""").df().to_csv("unit_economics.csv", index=False)

print("\nAnalysis completed successfully!")