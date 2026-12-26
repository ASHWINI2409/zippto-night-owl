import streamlit as st
import pandas as pd
import plotly.express as px
import json

st.set_page_config(
    page_title="Zippto Night Owl",
    page_icon="🌙",
    layout="wide"
)

@st.cache_data
def load_data():
    df = pd.read_csv("cleaned_orders.csv")
    rider = pd.read_csv("cost_rider_by_hour.csv")
    assignment = pd.read_csv("experiment_assignment.csv")

    with open("cost_sheet.json") as f:
        costs = json.load(f)

    df["created_at_ist"] = pd.to_datetime(
        df["created_at_ist"]
    )

    launch = pd.Timestamp("2026-09-28")

    df = df[df["created_at_ist"] >= launch].copy()

    df = df.merge(rider, on="hour")
    df = df.merge(assignment, on="customer_id")

    df["week"] = (
        (df["created_at_ist"] - launch).dt.days // 7
    ) + 1

    df["date"] = df["created_at_ist"].dt.normalize()

    df["net_revenue"] = (
        costs["gross_margin_on_goods"] *
        (df["gmv"] - df["discount"])
        + df["delivery_fee"]
    )

    df["packaging_cost"] = costs["packaging_cost_per_order"]
    df["store_cost"] = 0.0

    night = df["hour_band"] == "Night"

    store_orders = df.loc[night].groupby(
        ["store_id", "date"]
    )["order_id"].transform("count")

    df.loc[night, "store_cost"] = (
        costs["night_store_cost_per_store_per_night_inr"]
        / store_orders
    )

    df["margin"] = (
        df["net_revenue"]
        - df["rider_cost_per_order"]
        - df["packaging_cost"]
        - df["store_cost"]
    )

    return df


df = load_data()

st.title("🌙 Zippto Night Owl")
st.caption("Late-night delivery profitability and experiment analysis")

# Sidebar filters
st.sidebar.header("Dashboard Filters")

cities = st.sidebar.multiselect(
    "City",
    sorted(df["city"].unique()),
    default=sorted(df["city"].unique())
)

bands = st.sidebar.multiselect(
    "Hour Band",
    ["Night", "Day"],
    default=["Night", "Day"]
)

weeks = st.sidebar.multiselect(
    "Week Since Launch",
    sorted(df["week"].unique()),
    default=sorted(df["week"].unique())
)

groups = st.sidebar.multiselect(
    "Experiment Group",
    sorted(df["experiment_group"].unique()),
    default=sorted(df["experiment_group"].unique())
)

filtered = df[
    df["city"].isin(cities)
    & df["hour_band"].isin(bands)
    & df["week"].isin(weeks)
    & df["experiment_group"].isin(groups)
]

if filtered.empty:
    st.warning("No orders match the selected filters.")
    st.stop()

# KPI calculations
night_orders = filtered[
    filtered["hour_band"] == "Night"
]

repeat = night_orders.groupby("customer_id").size()

repeat_rate = (
    (repeat >= 2).mean() * 100
    if len(repeat) else None
)

# KPI cards
c1, c2, c3 = st.columns(3)

c1.metric("Delivered Orders", f"{len(filtered):,}")

c2.metric(
    "Net GMV",
    f"₹{filtered['net_gmv'].sum():,.0f}"
)

c3.metric("Average Order Value",
          f"₹{filtered['gmv'].mean():,.2f}")

c4, c5, c6 = st.columns(3)

c4.metric(
    "Contribution Margin / Order",
    f"₹{filtered['margin'].mean():,.2f}"
)

c5.metric(
    "Night Repeat Rate",
    f"{repeat_rate:.2f}%" if repeat_rate is not None else "N/A"
)

c6.metric(
    "On-time Delivery",
    f"{filtered['on_time'].mean() * 100:.2f}%"
)

st.divider()

# Dashboard sections
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Overview",
    "Unit Economics",
    "Experiment",
    "Drill-down",
    "Business Answers"
])

with tab1:

    st.subheader("Weekly Order Trends")

    weekly = filtered.groupby(
        ["week", "hour_band"]
    ).size().reset_index(name="orders")

    fig = px.line(
        weekly,
        x="week",
        y="orders",
        color="hour_band",
        markers=True
    )

    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        city_gmv = filtered.groupby(
            "city", as_index=False
        )["net_gmv"].sum()

        fig = px.bar(
            city_gmv,
            x="city",
            y="net_gmv",
            color="city",
            title="City-wise Net GMV"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:
        performance = filtered.groupby(
            "hour_band", as_index=False
        )["on_time"].mean()

        performance["on_time"] *= 100

        fig = px.bar(
            performance,
            x="hour_band",
            y="on_time",
            color="hour_band",
            title="On-time Delivery %"
        )

        st.plotly_chart(fig, use_container_width=True)

with tab2:

    st.subheader("Contribution Margin Analysis")

    margins = filtered.groupby(
        ["city", "hour_band"],
        as_index=False
    )["margin"].mean()

    fig = px.bar(
        margins,
        x="city",
        y="margin",
        color="hour_band",
        barmode="group",
        title="Margin per Order by City"
    )

    fig.add_hline(y=0)

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Cost Breakdown")

    breakdown = filtered.groupby(
        ["city", "hour_band"]
    )[
        ["net_revenue", "rider_cost_per_order",
         "packaging_cost", "store_cost", "margin"]
    ].mean().round(2)

    st.dataframe(breakdown, use_container_width=True)

with tab3:

    st.subheader("Free Delivery Experiment")

    st.caption(
        "Full randomized experiment results, using all assigned users."
    )

    results = pd.read_csv("experiment_results.csv")

    st.dataframe(results, use_container_width=True)

    weekly = pd.read_csv("experiment_weekly.csv")

    weekly = weekly[weekly["Week"].isin(weeks)]

    fig = px.line(
        weekly,
        x="Week",
        y="Lift_Percentage",
        markers=True,
        title="Weekly Experiment Lift (%)"
    )

    fig.add_hline(y=0)

    st.plotly_chart(fig, use_container_width=True)

    st.info(
        "Free delivery increased night order frequency, "
        "but its effect weakened over the eight weeks."
    )

with tab4:

    st.subheader("City and Store Drill-down")

    selected_city = st.selectbox(
        "Select City",
        sorted(filtered["city"].unique())
    )

    city_data = filtered[
        filtered["city"] == selected_city
    ]

    store_summary = city_data.groupby(
        "store_id", as_index=False
    ).agg(
        orders=("order_id", "count"),
        net_gmv=("net_gmv", "sum"),
        margin_per_order=("margin", "mean")
    )

    fig = px.bar(
        store_summary,
        x="store_id",
        y="margin_per_order",
        color="margin_per_order",
        title="Store-level Profitability"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(store_summary, use_container_width=True)

    st.download_button(
        "Download Filtered Data",
        filtered.to_csv(index=False),
        "filtered_orders.csv",
        mime="text/csv"
    )

with tab5:

    st.subheader("12 Business Questions")

    answers = pd.read_csv("business_answers.csv")

    for _, row in answers.iterrows():
        with st.expander(row["Question"]):
            st.dataframe(
                pd.DataFrame(json.loads(row["Answer"]))
            )
            st.code(row["SQL_Query"], language="sql")

st.divider()

st.caption(
    "Zippto Night Owl | India AI Open – Round 2"
)