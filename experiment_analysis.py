import pandas as pd
import numpy as np
from scipy import stats
import json

orders = pd.read_csv("cleaned_orders.csv")
assignment = pd.read_csv("experiment_assignment.csv")
customers = pd.read_csv("customers.csv")
rider = pd.read_csv("cost_rider_by_hour.csv")

with open("cost_sheet.json") as f:
    costs = json.load(f)

orders["created_at_ist"] = pd.to_datetime(
    orders["created_at_ist"]
)

launch = pd.Timestamp("2026-09-28")

# Pre-launch and post-launch data
pre = orders[orders["created_at_ist"] < launch]

night = orders[
    (orders["created_at_ist"] >= launch) &
    (orders["hour_band"] == "Night")
].copy()

# Calculate night contribution margin
night = night.merge(rider, on="hour")

night["date"] = night["created_at_ist"].dt.normalize()

night["store_orders"] = night.groupby(
    ["store_id", "date"]
)["order_id"].transform("count")

night["margin"] = (
    costs["gross_margin_on_goods"] *
    (night["gmv"] - night["discount"])
    + night["delivery_fee"]
    - night["rider_cost_per_order"]
    - costs["packaging_cost_per_order"]
    - costs["night_store_cost_per_store_per_night_inr"]
      / night["store_orders"]
)

# Randomisation check
users = assignment.merge(
    customers, on="customer_id"
).set_index("customer_id")

group_counts = users["experiment_group"].value_counts()

print("\nRandomisation Check")
print(group_counts)

print("Group size p-value:",
      stats.chisquare(group_counts).pvalue)

print("City balance p-value:",
      stats.chi2_contingency(
          pd.crosstab(
              users["city"],
              users["experiment_group"]
          )
      )[1])

# Pre-launch customer behaviour
pre_summary = pre.groupby("customer_id").agg(
    pre_orders=("order_id", "count"),
    pre_gmv=("gmv", "sum")
)

# Post-launch customer behaviour
night_summary = night.groupby("customer_id").agg(
    night_orders=("order_id", "count"),
    night_gmv=("gmv", "sum"),
    total_margin=("margin", "sum")
)

users = users.join(pre_summary).join(night_summary)

metrics = [
    "pre_orders", "pre_gmv",
    "night_orders", "night_gmv", "total_margin"
]

users[metrics] = users[metrics].fillna(0)

users["conversion"] = (
    users["night_orders"] > 0
).astype(int) * 100

free = users[users["experiment_group"] == "free_delivery"]
control = users[users["experiment_group"] == "control"]

# Welch test and 95% confidence interval
def compare(metric, x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    difference = x.mean() - y.mean()

    vx = x.var(ddof=1) / len(x)
    vy = y.var(ddof=1) / len(y)

    se = np.sqrt(vx + vy)

    df = (vx + vy)**2 / (
        vx**2 / (len(x) - 1)
        + vy**2 / (len(y) - 1)
    )

    critical = stats.t.ppf(0.975, df)

    return {
        "Metric": metric,
        "Free_Delivery": x.mean(),
        "Control": y.mean(),
        "Difference": difference,
        "CI_Lower": difference - critical * se,
        "CI_Upper": difference + critical * se,
        "P_Value": stats.ttest_ind(
            x, y, equal_var=False
        ).pvalue
    }

# Ratio metrics with user-level delta method
def ratio_compare(metric, numerator):
    def calculate(group):
        x = group[numerator]
        y = group["night_orders"]

        ratio = x.sum() / y.sum()
        influence = (x - ratio * y) / y.mean()

        variance = influence.var(ddof=1) / len(group)

        return ratio, variance

    rf, vf = calculate(free)
    rc, vc = calculate(control)

    difference = rf - rc
    se = np.sqrt(vf + vc)

    return {
        "Metric": metric,
        "Free_Delivery": rf,
        "Control": rc,
        "Difference": difference,
        "CI_Lower": difference - 1.96 * se,
        "CI_Upper": difference + 1.96 * se,
        "P_Value": 2 * stats.norm.sf(
            abs(difference / se)
        )
    }

results = [
    compare("Pre-launch orders per user",
            free["pre_orders"], control["pre_orders"]),

    compare("Pre-launch GMV per user",
            free["pre_gmv"], control["pre_gmv"]),

    compare("Conversion %",
            free["conversion"], control["conversion"]),

    compare("Night orders per assigned user",
            free["night_orders"], control["night_orders"]),

    ratio_compare("AOV", "night_gmv"),

    ratio_compare("Margin per order", "total_margin"),

    compare("Margin per assigned user",
            free["total_margin"], control["total_margin"])
]

result = pd.DataFrame(results)

print("\nExperiment Results")
print(result.to_string(index=False))

result.to_csv("experiment_results.csv", index=False)

# Weekly novelty-effect analysis
night["week"] = (
    (night["created_at_ist"] - launch).dt.days // 7
) + 1

weekly_orders = night.groupby(
    ["customer_id", "week"]
).size().unstack(fill_value=0)

weekly_orders = weekly_orders.reindex(
    users.index, fill_value=0
).fillna(0)

weekly_results = []

for week in range(1, 9):
    f = weekly_orders.loc[free.index, week]
    c = weekly_orders.loc[control.index, week]

    row = compare(f"Week {week}", f, c)

    row["Week"] = week
    row["Lift_Percentage"] = (
        (f.mean() / c.mean()) - 1
    ) * 100

    weekly_results.append(row)

weekly = pd.DataFrame(weekly_results)

print("\nWeekly Novelty Effect")
print(weekly.to_string(index=False))

weekly.to_csv("experiment_weekly.csv", index=False)

# Test whether the treatment effect changed
# from Week 1 to Week 8
novelty = compare(
    "Week 8 minus Week 1 change",
    weekly_orders.loc[free.index, 8]
    - weekly_orders.loc[free.index, 1],

    weekly_orders.loc[control.index, 8]
    - weekly_orders.loc[control.index, 1]
)

print("\nNovelty Effect Test")
print(pd.DataFrame([novelty]).to_string(index=False))

pd.DataFrame([novelty]).to_csv(
    "novelty_test.csv", index=False
)

print("\nExperiment analysis completed successfully!")