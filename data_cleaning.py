import pandas as pd

df = pd.read_csv("orders.csv")

raw_count = len(df)
exact_duplicates = df.duplicated().sum()

# Standardize city names
city_mapping = {
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "blr": "Bengaluru",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "gurugram": "Gurugram",
    "gurgaon": "Gurugram",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad"
}

df["city"] = df["city"].str.strip().str.lower().map(city_mapping)

# Convert UTC timestamps to IST
utc_mask = df["created_at"].str.endswith("Z")
utc_count = utc_mask.sum()

df["created_at_ist"] = pd.to_datetime(
    df["created_at"].where(~utc_mask),
    format="%Y-%m-%d %H:%M:%S"
)

df.loc[utc_mask, "created_at_ist"] = (
    pd.to_datetime(
        df.loc[utc_mask, "created_at"],
        format="%Y-%m-%dT%H:%M:%SZ"
    ) + pd.Timedelta(hours=5, minutes=30)
)

# Remove duplicate order IDs
df = df.drop_duplicates(subset="order_id").copy()
duplicates_removed = raw_count - len(df)

# Remove test orders
test_count = df["is_test"].sum()
df = df[df["is_test"] == False].copy()

# Separate refund rows
refunds = df[df["status"] == "REFUNDED"].copy()

refunds["order_id"] = refunds["order_id"].str.replace(
    r"-R$", "", regex=True
)

refund_amount = (
    refunds.groupby("order_id")["gmv"]
    .sum()
    .abs()
    .reset_index(name="refund_amount")
)

# Keep delivered orders only
orders = df[df["status"] == "DELIVERED"].copy()

# Attach refunds to original orders
orders = orders.merge(
    refund_amount, on="order_id", how="left"
)

orders["refund_amount"] = orders["refund_amount"].fillna(0)
orders["net_gmv"] = orders["gmv"] - orders["refund_amount"]

# Classify night and day
orders["hour"] = orders["created_at_ist"].dt.hour

orders["hour_band"] = orders["hour"].apply(
    lambda h: "Night" if h < 4 else "Day"
)

# Identify launch period
orders["since_launch"] = (
    orders["created_at_ist"] >= "2026-09-28"
)

# On-time delivery
orders["on_time"] = (
    orders["delivered_minutes"] <= orders["promised_minutes"]
)

# Save cleaned dataset
orders.to_csv("cleaned_orders.csv", index=False)

# Data quality summary
print("Raw rows:", raw_count)
print("Exact duplicates:", exact_duplicates)
print("Total duplicates removed:", duplicates_removed)
print("Raw UTC rows:", utc_count)
print("Test orders removed:", test_count)
print("Refund records:", len(refunds))
print("Cleaned delivered orders:", len(orders))

print("\nCleaning completed successfully!")