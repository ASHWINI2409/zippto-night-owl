import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Zippto Night Owl | Analytics",
    page_icon="🌙",
    layout="wide"
)

ROOT = Path(__file__).resolve().parent
LAUNCH = pd.Timestamp("2026-09-28")

COLORS = {
    "Night": "#8B5CF6",
    "Day": "#14B8A6",
    "free_delivery": "#8B5CF6",
    "control": "#14B8A6"
}

PALETTE = [
    "#14B8A6",
    "#8B5CF6",
    "#F59E0B",
    "#60A5FA"
]

st.markdown("""
<style>
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

.hero {
    color: #f8fafc;
    background: linear-gradient(
        108deg, #111827 4%, #1d3150 60%, #244f59 100%
    );
    padding: 1.55rem 1.8rem;
    border-radius: 18px;
    margin-bottom: 1rem;
}

.hero h1 {
    color: white !important;
    font-size: 2.2rem;
    font-weight: 750;
}

.hero p {
    color: #cbd5e1;
}

[data-testid="stMetric"] {
    padding: 1rem 1.1rem;
    border: 1px solid rgba(148,163,184,.25);
    border-radius: 14px;
    background: rgba(148,163,184,.065);
}

[data-testid="stMetricValue"] {
    font-size: 1.9rem;
    font-weight: 700;
}

.stTabs [data-baseweb="tab"] {
    font-weight: 600;
    padding: .7rem .85rem;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# DATA LOADING
# ==========================================

@st.cache_data
def load_data():

    orders = pd.read_csv(ROOT / "cleaned_orders.csv")

    orders["created_at_ist"] = pd.to_datetime(
        orders["created_at_ist"]
    )

    rider = pd.read_csv(ROOT / "cost_rider_by_hour.csv")

    assignment = pd.read_csv(
        ROOT / "experiment_assignment.csv"
    )

    stores = pd.read_csv(ROOT / "stores.csv")

    with open(ROOT / "cost_sheet.json") as f:
        costs = json.load(f)

    df = orders[
        orders["created_at_ist"] >= LAUNCH
    ].copy()

    df = df.merge(rider, on="hour")

    df = df.merge(
        assignment[["customer_id", "experiment_group"]],
        on="customer_id"
    )

    df["week"] = (
        (df["created_at_ist"] - LAUNCH).dt.days // 7
    ) + 1

    df["date"] = df["created_at_ist"].dt.normalize()

    df["on_time"] = (
        df["delivered_minutes"] <= df["promised_minutes"]
    )

    df["net_revenue"] = (
        costs["gross_margin_on_goods"]
        * (df["gmv"] - df["discount"])
        + df["delivery_fee"]
    )

    df["packaging_cost"] = (
        costs["packaging_cost_per_order"]
    )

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

    eligible = int(
        stores["night_enabled"].sum()
        * ((df["date"].max() - LAUNCH).days + 1)
    )

    observed = df.loc[
        night, ["store_id", "date"]
    ].drop_duplicates().shape[0]

    return orders, df, assignment, eligible, observed


orders, data, assignment, eligible_nights, observed_nights = load_data()


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def money(value, digits=2):
    return f"₹{value:,.{digits}f}"


def distribution(df, keys):

    result = df.groupby(
        keys, observed=True, as_index=False
    ).agg(
        orders=("order_id", "size"),
        gross_gmv=("gmv", "sum"),
        net_gmv=("net_gmv", "sum"),
        aov=("gmv", "mean"),
        margin=("margin", "mean"),
        total_margin=("margin", "sum"),
        on_time=("on_time", "mean"),
        refund=("refund_amount", "sum")
    )

    result["on_time"] *= 100

    result["refund_rate"] = (
        100 * result["refund"] / result["gross_gmv"]
    )

    return result


def show_chart(fig, key, height=350):

    fig.update_layout(
        height=height,
        margin=dict(l=12, r=12, t=30, b=12),
        legend=dict(
            orientation="h",
            y=1.12,
            x=0
        )
    )

    st.plotly_chart(
        fig,
        width="stretch",
        key=key,
        config={"displaylogo": False}
    )


# ==========================================
# SIDEBAR FILTERS
# ==========================================

all_cities = sorted(data["city"].unique().tolist())

all_weeks = sorted(data["week"].unique().tolist())

all_groups = sorted(
    data["experiment_group"].unique().tolist()
)

all_bands = ["Night", "Day"]


def reset_filters():

    st.session_state["city_filter"] = all_cities
    st.session_state["band_filter"] = all_bands
    st.session_state["week_filter"] = all_weeks
    st.session_state["group_filter"] = all_groups
    st.session_state["hour_filter"] = (0, 23)


defaults = {
    "city_filter": all_cities,
    "band_filter": all_bands,
    "week_filter": all_weeks,
    "group_filter": all_groups,
    "hour_filter": (0, 23)
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value


with st.sidebar:

    st.header("Dashboard Filters")

    st.caption("28 Sep – 22 Nov 2026 | IST")

    st.button(
        "Reset All Filters",
        on_click=reset_filters,
        width="stretch"
    )

    cities = st.multiselect(
        "City",
        all_cities,
        key="city_filter"
    )

    bands = st.multiselect(
        "Hour Band",
        all_bands,
        key="band_filter"
    )

    weeks = st.multiselect(
        "Week Since Launch",
        all_weeks,
        key="week_filter"
    )

    groups = st.multiselect(
        "Experiment Group",
        all_groups,
        key="group_filter"
    )

    hours = st.slider(
        "Hour of Day (IST)",
        0,
        23,
        key="hour_filter"
    )

    st.divider()

    st.caption(
        "Night: 00:00–03:59 IST"
    )


filtered = data[
    data["city"].isin(cities)
    & data["hour_band"].isin(bands)
    & data["week"].isin(weeks)
    & data["experiment_group"].isin(groups)
    & data["hour"].between(*hours)
].copy()


# ==========================================
# DASHBOARD HEADER
# ==========================================

st.markdown("""
<div class="hero">
    <h1>🌙 Zippto Night Owl</h1>
    <p>Delivery Profitability, Customer Behaviour
    and Free-Delivery Experiment</p>
</div>
""", unsafe_allow_html=True)


if filtered.empty:

    st.warning(
        "No orders match the selected filters."
    )

    st.stop()


night_filtered = filtered[
    filtered["hour_band"] == "Night"
]

repeat_users = night_filtered.groupby(
    "customer_id"
).size()

repeat_rate = (
    repeat_users.ge(2).mean() * 100
    if len(repeat_users) else None
)


# ==========================================
# KPI CARDS
# ==========================================

c1, c2, c3 = st.columns(3)

c1.metric(
    "Delivered Orders",
    f"{len(filtered):,}"
)

c2.metric(
    "Net GMV",
    money(filtered["net_gmv"].sum(), 0)
)

c3.metric(
    "Average Order Value",
    money(filtered["gmv"].mean())
)

c4, c5, c6 = st.columns(3)

c4.metric(
    "Contribution Margin / Order",
    money(filtered["margin"].mean())
)

c5.metric(
    "Night Repeat Rate",
    f"{repeat_rate:.2f}%"
    if repeat_rate is not None else "N/A"
)

c6.metric(
    "On-time Delivery",
    f"{filtered['on_time'].mean() * 100:.2f}%"
)

st.caption(
    f"Showing {len(filtered):,} of {len(data):,} "
    f"post-launch delivered orders."
)

if len(night_filtered):

    cm = night_filtered["margin"].mean()

    st.info(
        f"Selected Night Margin: {money(cm)} per order | "
        f"{'Loss-making' if cm < 0 else 'Non-negative'}"
    )


# ==========================================
# DASHBOARD TABS
# ==========================================

tabs = st.tabs([
    "Overview",
    "Unit Economics",
    "Experiment",
    "Store Drill-down",
    "Customer Habits",
    "Demand Forecast",
    "Ask the Data",
    "Answers & Quality"
])


# ==========================================
# TAB 1: OVERVIEW
# ==========================================

with tabs[0]:

    st.subheader("Performance Explorer")

    metrics = {
        "Delivered Orders": "orders",
        "Net GMV": "net_gmv",
        "Average Order Value": "aov",
        "Margin per Order": "margin",
        "On-time Delivery": "on_time",
        "Refund Rate": "refund_rate"
    }

    a, b = st.columns(2)

    metric = a.selectbox(
        "Select Metric",
        list(metrics.keys())
    )

    grain = b.radio(
        "Time Period",
        ["Week", "Day"],
        horizontal=True
    )

    field = metrics[metric]

    period = "week" if grain == "Week" else "date"

    trend = distribution(
        filtered,
        [period, "hour_band"]
    ).sort_values(period)

    fig = px.line(
        trend,
        x=period,
        y=field,
        color="hour_band",
        markers=True,
        color_discrete_map=COLORS
    )

    if field == "margin":
        fig.add_hline(y=0, line_dash="dot")

    show_chart(fig, "trend")

    left, right = st.columns(2)

    with left:

        st.subheader("City Ranking")

        city = distribution(
            filtered,
            ["city"]
        ).sort_values(field)

        fig = px.bar(
            city,
            x=field,
            y="city",
            orientation="h",
            color="city",
            color_discrete_sequence=PALETTE,
            text_auto=".3s"
        )

        fig.update_layout(showlegend=False)

        show_chart(fig, "city_ranking")

    with right:

        st.subheader("Night vs Day")

        mix = distribution(
            filtered,
            ["hour_band"]
        )

        mix_metric = st.radio(
            "Compare By",
            ["Orders", "Net GMV"],
            horizontal=True
        )

        field2 = (
            "orders"
            if mix_metric == "Orders"
            else "net_gmv"
        )

        fig = px.pie(
            mix,
            names="hour_band",
            values=field2,
            hole=0.65,
            color="hour_band",
            color_discrete_map=COLORS
        )

        show_chart(fig, "order_mix")

    st.subheader("Hourly Demand")

    hourly = distribution(
        filtered,
        ["hour", "hour_band"]
    )

    fig = px.bar(
        hourly,
        x="hour",
        y="orders",
        color="hour_band",
        color_discrete_map=COLORS
    )

    fig.update_xaxes(dtick=1)

    show_chart(fig, "hourly_demand")


# ==========================================
# TAB 2: UNIT ECONOMICS
# ==========================================

with tabs[1]:

    st.subheader("Contribution Margin by City")

    margins = distribution(
        filtered,
        ["city", "hour_band"]
    )

    fig = px.bar(
        margins,
        x="city",
        y="margin",
        color="hour_band",
        barmode="group",
        color_discrete_map=COLORS,
        text_auto=".2f"
    )

    fig.add_hline(y=0, line_dash="dash")

    show_chart(fig, "city_margin")

    left, right = st.columns(2)

    with left:

        st.subheader("Cost Waterfall")

        scope_options = (
            ["All Selected Orders"]
            + filtered["hour_band"].unique().tolist()
        )

        band = st.selectbox(
            "Cost Analysis Scope",
            scope_options
        )

        scope = (
            filtered
            if band == "All Selected Orders"
            else filtered[
                filtered["hour_band"] == band
            ]
        )

        fig = go.Figure(go.Waterfall(

            measure=[
                "absolute",
                "relative",
                "relative",
                "relative",
                "total"
            ],

            x=[
                "Net Revenue",
                "Rider",
                "Packaging",
                "Store",
                "Margin"
            ],

            y=[
                scope["net_revenue"].mean(),
                -scope["rider_cost_per_order"].mean(),
                -scope["packaging_cost"].mean(),
                -scope["store_cost"].mean(),
                0
            ],

            increasing={
                "marker": {"color": "#14B8A6"}
            },

            decreasing={
                "marker": {"color": "#E76F64"}
            },

            totals={
                "marker": {"color": "#8B5CF6"}
            }

        ))

        show_chart(fig, "waterfall", 380)

    with right:

        st.subheader("Profitability Heatmap")

        heatmap = distribution(
            filtered,
            ["city", "hour"]
        ).pivot(
            index="city",
            columns="hour",
            values="margin"
        )

        fig = go.Figure(
            go.Heatmap(
                z=heatmap.to_numpy(),
                x=heatmap.columns,
                y=heatmap.index,
                colorscale="RdYlGn",
                zmid=0,
                colorbar={"title": "₹ / Order"}
            )
        )

        show_chart(fig, "heatmap", 380)

    cost_breakdown = filtered.groupby(
        ["city", "hour_band"]
    )[
        [
            "net_revenue",
            "rider_cost_per_order",
            "packaging_cost",
            "store_cost",
            "margin"
        ]
    ].mean().round(2)

    st.dataframe(
        cost_breakdown,
        width="stretch"
    )

    st.caption(
        f"Eligible store-nights: {eligible_nights} | "
        f"Observed store-nights: {observed_nights}"
    )

    if eligible_nights != observed_nights:

        st.warning(
            "Use the full SQL margin results to include "
            "fixed costs for zero-order store-nights."
        )


# ==========================================
# TAB 3: EXPERIMENT
# ==========================================

with tabs[2]:

    st.subheader("Free Delivery Experiment")

    st.caption(
        "Full experiment results use all assigned users, "
        "including users with zero orders."
    )

    results = pd.read_csv(
        ROOT / "experiment_results.csv"
    )

    experiment_metrics = results[
        ~results["Metric"].str.startswith("Pre-launch")
    ]

    selected = st.selectbox(
        "Select Experiment Metric",
        experiment_metrics["Metric"]
    )

    row = experiment_metrics[
        experiment_metrics["Metric"] == selected
    ].iloc[0]

    a, b, c = st.columns(3)

    a.metric(
        "Free Delivery",
        f"{row['Free_Delivery']:.4f}"
    )

    b.metric(
        "Control",
        f"{row['Control']:.4f}"
    )

    c.metric(
        "Difference",
        f"{row['Difference']:.4f}"
    )

    left, right = st.columns(2)

    with left:

        fig = go.Figure(go.Bar(

            x=["Free Delivery", "Control"],

            y=[
                row["Free_Delivery"],
                row["Control"]
            ],

            marker_color=[
                "#8B5CF6",
                "#14B8A6"
            ]

        ))

        show_chart(fig, "experiment_comparison")

    with right:

        fig = go.Figure(go.Scatter(

            x=[row["Difference"]],

            y=["Treatment Effect"],

            mode="markers",

            marker={
                "size": 14,
                "color": "#8B5CF6"
            },

            error_x={
                "type": "data",
                "symmetric": False,
                "array": [
                    row["CI_Upper"] - row["Difference"]
                ],
                "arrayminus": [
                    row["Difference"] - row["CI_Lower"]
                ]
            }

        ))

        fig.add_vline(x=0, line_dash="dash")

        show_chart(fig, "confidence_interval")

    st.info(
        f"95% Confidence Interval: "
        f"[{row['CI_Lower']:.4f}, "
        f"{row['CI_Upper']:.4f}]"
        f" | p-value: {row['P_Value']:.3g}"
    )

    st.subheader("Weekly Novelty Effect")

    weekly = pd.read_csv(
        ROOT / "experiment_weekly.csv"
    )

    weekly = weekly[
        weekly["Week"].isin(weeks)
    ]

    style = st.radio(
        "Weekly View",
        [
            "Relative Lift",
            "Confidence Interval",
            "Orders per Assigned User"
        ],
        horizontal=True
    )

    if style == "Relative Lift":

        fig = px.line(
            weekly,
            x="Week",
            y="Lift_Percentage",
            markers=True
        )

        fig.add_hline(y=0, line_dash="dot")

    elif style == "Confidence Interval":

        fig = go.Figure(go.Scatter(

            x=weekly["Week"],

            y=weekly["Difference"],

            mode="lines+markers",

            error_y={
                "type": "data",
                "symmetric": False,

                "array":
                    weekly["CI_Upper"]
                    - weekly["Difference"],

                "arrayminus":
                    weekly["Difference"]
                    - weekly["CI_Lower"]
            }

        ))

        fig.add_hline(y=0, line_dash="dot")

    else:

        melted = weekly.melt(

            id_vars="Week",

            value_vars=[
                "Free_Delivery",
                "Control"
            ],

            var_name="Group",

            value_name="Orders per User"
        )

        fig = px.line(
            melted,
            x="Week",
            y="Orders per User",
            color="Group",
            markers=True
        )

    show_chart(fig, "weekly_experiment")

    with st.expander("Complete Statistical Results"):

        st.dataframe(
            results,
            hide_index=True,
            width="stretch"
        )

        st.dataframe(
            pd.read_csv(ROOT / "novelty_test.csv"),
            hide_index=True,
            width="stretch"
        )


# ==========================================
# TAB 4: STORE DRILL-DOWN
# ==========================================

with tabs[3]:

    st.subheader("Interactive Store Drill-down")

    a, b = st.columns(2)

    city = a.selectbox(
        "Select City",
        sorted(filtered["city"].unique())
    )

    city_data = filtered[
        filtered["city"] == city
    ]

    store = b.selectbox(
        "Select Store",
        ["All Stores"]
        + sorted(city_data["store_id"].unique())
    )

    scope = (
        city_data
        if store == "All Stores"
        else city_data[
            city_data["store_id"] == store
        ]
    )

    x, y, z = st.columns(3)

    x.metric(
        "Store Orders",
        f"{len(scope):,}"
    )

    y.metric(
        "Store Margin / Order",
        money(scope["margin"].mean())
    )

    z.metric(
        "On-time Delivery",
        f"{scope['on_time'].mean() * 100:.2f}%"
    )

    store_summary = distribution(
        city_data,
        ["store_id"]
    ).sort_values("margin")

    fig = px.bar(

        store_summary,

        x="margin",
        y="store_id",

        orientation="h",

        color="margin",

        color_continuous_scale="RdYlGn",

        color_continuous_midpoint=0
    )

    fig.add_vline(x=0)

    show_chart(fig, "store_margin")

    hourly = distribution(
        scope,
        ["hour", "hour_band"]
    )

    fig = px.line(

        hourly,

        x="hour",

        y="margin",

        color="hour_band",

        markers=True,

        color_discrete_map=COLORS
    )

    fig.add_hline(y=0, line_dash="dot")

    show_chart(fig, "store_hourly")

    st.dataframe(
        store_summary.round(2),
        width="stretch",
        hide_index=True
    )

    st.download_button(

        "Download Filtered Orders",

        filtered.to_csv(index=False),

        "filtered_orders.csv",

        mime="text/csv"
    )


# ==========================================
# TAB 5: BONUS CUSTOMER BEHAVIOUR
# ==========================================

with tabs[4]:

    st.subheader("Daytime Ordering Behaviour")

    st.caption(
        "Customer cohorts use the full eight-week launch "
        "window, including customers with zero orders."
    )

    customer_data = assignment[
        ["customer_id", "experiment_group"]
    ].copy()

    night_counts = data[
        data["hour_band"] == "Night"
    ].groupby("customer_id").size()

    day_counts = data[
        data["hour_band"] == "Day"
    ].groupby("customer_id").size()

    pre_counts = orders[

        (orders["created_at_ist"] < LAUNCH)

        & (orders["hour_band"] == "Day")

    ].groupby("customer_id").size()

    customer_data["night_orders"] = (
        customer_data["customer_id"]
        .map(night_counts).fillna(0)
    )

    customer_data["day_orders"] = (
        customer_data["customer_id"]
        .map(day_counts).fillna(0)
    )

    customer_data["pre_day_orders"] = (
        customer_data["customer_id"]
        .map(pre_counts).fillna(0)
    )

    customer_data["cohort"] = np.where(

        customer_data["night_orders"] > 0,

        "Night Users",

        "No Night Orders"
    )

    customer_data = customer_data[
        customer_data["experiment_group"].isin(groups)
    ]

    cohort = customer_data.groupby(
        "cohort", as_index=False
    ).agg(

        users=("customer_id", "size"),

        pre_day_orders=("pre_day_orders", "mean"),

        post_day_orders=("day_orders", "mean")
    )

    cohort["change"] = (
        cohort["post_day_orders"]
        - cohort["pre_day_orders"]
    )

    chart_data = cohort.melt(

        id_vars="cohort",

        value_vars=[
            "pre_day_orders",
            "post_day_orders"
        ],

        var_name="Period",

        value_name="Average Day Orders"
    )

    fig = px.bar(

        chart_data,

        x="cohort",

        y="Average Day Orders",

        color="Period",

        barmode="group",

        color_discrete_sequence=PALETTE,

        text_auto=".2f"
    )

    show_chart(fig, "customer_behaviour")

    st.dataframe(
        cohort.round(3),
        width="stretch",
        hide_index=True
    )

    st.info(
        "This is a descriptive comparison, "
        "not proof that night delivery causes daytime orders."
    )


# ==========================================
# TAB 6: BONUS DEMAND FORECAST
# ==========================================

forecast_data = data[

    (data["hour_band"] == "Night")

    & data["city"].isin(cities)

    & data["experiment_group"].isin(groups)
]

weekly_demand = forecast_data.groupby(
    "week"
).size().reindex(
    all_weeks,
    fill_value=0
)

history = weekly_demand.to_numpy(dtype=float)


def moving_average(train, count):

    return np.repeat(
        np.mean(train[-4:]),
        count
    )


def linear_trend(train, count):

    slope, intercept = np.polyfit(
        np.arange(1, len(train) + 1),
        train,
        1
    )

    return np.maximum(

        0,

        intercept + slope * np.arange(
            len(train) + 1,
            len(train) + count + 1
        )
    )


models = {

    "Last Four-week Average": moving_average,

    "Linear Trend": linear_trend
}

scores = {

    name: np.abs(
        fn(history[:-2], 2) - history[-2:]
    ).mean()

    for name, fn in models.items()
}

best_model = min(scores, key=scores.get)

forecast = models[best_model](history, 4)

future = np.arange(
    len(history) + 1,
    len(history) + 5
)


with tabs[5]:

    st.subheader("Four-Week Night Demand Forecast")

    st.caption(
        "Forecast uses all eight historical night weeks "
        "for selected cities and experiment groups."
    )

    a, b = st.columns(2)

    a.metric(

        "Next Week Forecast",

        f"{forecast[0]:,.0f} Orders"
    )

    b.metric(

        "Next Four Weeks",

        f"{forecast.sum():,.0f} Orders"
    )

    fig = go.Figure()

    fig.add_trace(go.Scatter(

        x=weekly_demand.index,

        y=history,

        mode="lines+markers",

        name="Historical Demand",

        line=dict(
            color="#14B8A6",
            width=3
        )
    ))

    fig.add_trace(go.Scatter(

        x=[weekly_demand.index[-1], *future],

        y=[history[-1], *forecast],

        mode="lines+markers",

        name="Forecast Demand",

        line=dict(

            color="#F59E0B",

            dash="dash",

            width=3
        )
    ))

    fig.add_vline(
        x=8.5,
        line_dash="dot"
    )

    show_chart(fig, "forecast_chart", 400)

    forecast_table = pd.DataFrame({

        "Week": future,

        "Predicted Night Orders":
            np.rint(forecast).astype(int)

    })

    st.dataframe(

        forecast_table,

        width="stretch",

        hide_index=True
    )

    st.caption(
        f"Selected model: {best_model}. "
        f"Holdout MAE: {scores[best_model]:.2f} orders. "
        "Forecast is exploratory because only eight "
        "historical weeks are available."
    )


# ==========================================
# TAB 7: BONUS ASK THE DATA
# ==========================================

def answer_question(question):

    q = question.lower()

    if "experiment" in q or "lift" in q:

        return (
            "Full experiment lift: 14.85%. "
            "Free-delivery frequency: 0.7467. "
            "Control frequency: 0.6501."
        )

    if "forecast" in q:

        return (
            f"Predicted night orders over the next "
            f"four weeks: {forecast.sum():,.0f}."
        )

    if "worst" in q:

        if night_filtered.empty:

            return "No night orders in current selection."

        worst = night_filtered.groupby(
            "city"
        )["margin"].mean().idxmin()

        value = night_filtered[
            night_filtered["city"] == worst
        ]["margin"].mean()

        return (
            f"Worst-performing selected night city: "
            f"{worst}, {money(value)} per order."
        )

    if "repeat" in q:

        return (
            f"Night repeat rate: {repeat_rate:.2f}%."
            if repeat_rate is not None
            else "No night orders in current selection."
        )

    if "refund" in q:

        value = (

            filtered["refund_amount"].sum()

            / filtered["gmv"].sum()

            * 100
        )

        return f"Refund rate: {value:.2f}%."

    if "on-time" in q or "on time" in q:

        return (
            f"On-time delivery: "
            f"{filtered['on_time'].mean() * 100:.2f}%."
        )

    if "margin" in q or "profit" in q:

        if "night" in q:

            if night_filtered.empty:

                return "No selected night orders."

            return (
                f"Night contribution margin per order: "
                f"{money(night_filtered['margin'].mean())}."
            )

        return (
            f"Contribution margin per order: "
            f"{money(filtered['margin'].mean())}."
        )

    if "aov" in q or "average order" in q:

        return (
            f"Average order value: "
            f"{money(filtered['gmv'].mean())}."
        )

    if "night share" in q:

        share = (
            len(night_filtered) / len(filtered) * 100
        )

        return f"Night order share: {share:.2f}%."

    if "gmv" in q:

        return (
            f"Net GMV: "
            f"{money(filtered['net_gmv'].sum())}."
        )

    if "order" in q:

        return (
            f"Total selected delivered orders: "
            f"{len(filtered):,}."
        )

    return (
        "Ask about orders, GMV, AOV, margin, "
        "refund rate, repeat rate, on-time delivery, "
        "experiment lift or demand forecast."
    )


with tabs[6]:

    st.subheader("Ask the Data")

    st.caption(
        "Rule-based interactive data assistant. "
        "No external AI API required."
    )

    prompts = [

        "How many orders?",

        "Night margin?",

        "Worst night city?",

        "Night repeat rate?",

        "Net GMV?",

        "Refund rate?",

        "Experiment lift?",

        "Four-week forecast?"
    ]

    quick = st.selectbox(

        "Suggested Questions",

        prompts
    )

    question = st.text_input(

        "Ask Your Question",

        placeholder="What is the night profit margin?"
    )

    if "chat_history" not in st.session_state:

        st.session_state["chat_history"] = []

    if st.button("Ask", type="primary"):

        q = question.strip() or quick

        st.session_state["chat_history"].append({

            "question": q,

            "answer": answer_question(q)

        })

    if st.button("Clear Chat"):

        st.session_state["chat_history"] = []

    for message in st.session_state[
        "chat_history"
    ][-8:]:

        with st.chat_message("user"):

            st.write(message["question"])

        with st.chat_message("assistant"):

            st.write(message["answer"])


# ==========================================
# TAB 8: DATA QUALITY & BUSINESS ANSWERS
# ==========================================

with tabs[7]:

    st.subheader("Data Quality Audit")

    audit = pd.DataFrame([

        ["Raw Order Rows", 340249],

        ["Exact Duplicates", 1133],

        ["Duplicate IDs Removed", 3702],

        ["UTC Rows Converted", 102224],

        ["City Aliases Corrected", 102359],

        ["Test Orders Removed", 900],

        ["Cancelled Orders Excluded", 8661],

        ["Refund Records Linked", 10005],

        ["Cleaned Delivered Orders", 316981]

    ], columns=["Metric", "Count"])

    st.dataframe(

        audit,

        hide_index=True,

        width="stretch"
    )

    st.subheader("All 12 Business Questions")

    answers = pd.read_csv(
        ROOT / "business_answers.csv"
    )

    questions = st.multiselect(

        "Select Questions",

        answers["Question"].tolist(),

        default=answers["Question"].tolist()
    )

    for _, row in answers[
        answers["Question"].isin(questions)
    ].iterrows():

        with st.expander(row["Question"]):

            st.dataframe(

                pd.DataFrame(
                    json.loads(row["Answer"])
                ),

                hide_index=True,

                width="stretch"
            )

            st.code(

                row["SQL_Query"],

                language="sql"
            )

    st.download_button(

        "Download Business Answers and SQL",

        answers.to_csv(index=False),

        "business_answers.csv",

        mime="text/csv"
    )

    report = ROOT / "Zippto_Night_Owl_Project_Report.pdf"

    if report.exists():

        st.download_button(

            "Download Complete Project Report",

            report.read_bytes(),

            file_name=report.name,

            mime="application/pdf"
        )


st.divider()

st.caption(
    "Zippto Night Owl | India AI Open Round 2 | "
    "Data Analyst (Gen AI)"
)