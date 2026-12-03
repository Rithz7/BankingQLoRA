import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = PROJECT_ROOT / "streamlit_app" / "data" / "service_requests.csv"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from streamlit_app.services.sla_service import calculate_sla_metrics, get_sla_summary

st.set_page_config(
    page_title="Banking Operations | Supervisor",
    page_icon="🏦",
    layout="wide",
)

# --------------------------- Styling ---------------------------
st.markdown("""
<style>
    .stApp { background: #f4f7fb; }
    [data-testid="stHeader"] { background: rgba(244,247,251,0.92); }
    .block-container { padding-top: 1.3rem; padding-bottom: 2rem; max-width: 1600px; }
    .hero {
        background: linear-gradient(115deg, #092c4c 0%, #124d79 58%, #1676a8 100%);
        padding: 22px 26px; border-radius: 15px; color: white; margin-bottom: 18px;
        box-shadow: 0 5px 18px rgba(13,55,88,.13);
    }
    .hero h1 { color: white; font-size: 27px; margin: 0 0 5px 0; }
    .hero p { color: #d8eafa; margin: 0; font-size: 13px; }
    .section-title { color:#16344d; font-size:19px; font-weight:700; margin: 8px 0 12px 0; }
    .metric-card {
        background: white; border: 1px solid #e5ebf2; border-radius: 12px;
        padding: 14px 16px; min-height: 104px; box-shadow: 0 2px 8px rgba(24,54,78,.04);
    }
    .metric-label { color:#66788a; font-size:12px; font-weight:600; margin-bottom:7px; }
    .metric-value { color:#102f49; font-size:29px; font-weight:750; line-height:1.1; }
    .metric-note { color:#8493a1; font-size:11px; margin-top:6px; }
    .panel {
        background:white; border:1px solid #e5ebf2; border-radius:13px;
        padding:16px 18px 10px 18px; box-shadow: 0 2px 8px rgba(24,54,78,.035);
        margin-bottom: 14px;
    }
    .panel h3 { color:#173750; font-size:16px; margin:0 0 8px 0; }
    div[data-testid="stMetric"] {
        background:white; border:1px solid #e5ebf2; padding:12px 14px;
        border-radius:12px; box-shadow:0 2px 8px rgba(24,54,78,.035);
    }
    div[data-testid="stMetricLabel"] { color:#60758a; }
    div[data-testid="stMetricValue"] { color:#123a59; }
    .small-note { color:#718397; font-size:11px; }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_requests():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Request data not found: {DATA_FILE}")
    return pd.read_csv(DATA_FILE, dtype={"request_id": str})


def metric_card(label, value, note=""):
    st.markdown(
        f"""<div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-note">{note}</div></div>""",
        unsafe_allow_html=True,
    )


def panel_title(title):
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)


try:
    requests = load_requests()
    if requests.empty:
        st.warning("There are no service requests to display.")
        st.stop()
    for col in ["status", "priority", "request_type", "assigned_to", "channel"]:
        if col not in requests.columns:
            requests[col] = "Unspecified"
        requests[col] = requests[col].fillna("Unspecified").astype(str)
    sla_all = calculate_sla_metrics(requests)
    summary_all = get_sla_summary(sla_all)
except Exception as exc:
    st.error(f"Unable to load dashboard data: {exc}")
    st.stop()

# --------------------------- Header ---------------------------
st.markdown("""
<div class="hero">
  <h1>🏦 Banking Operations Dashboard</h1>
  <p>Supervisor command centre&nbsp; | &nbsp;Service request performance, team workload and SLA watch</p>
</div>
""", unsafe_allow_html=True)

# --------------------------- Filters ---------------------------
with st.container():
    f1, f2, f3 = st.columns([1.2, 1.2, 1])
    with f1:
        categories = ["All categories"] + sorted(requests["request_type"].unique().tolist())
        selected_category = st.selectbox("Request category", categories)
    with f2:
        agents = ["All employees"] + sorted(requests["assigned_to"].unique().tolist())
        selected_agent = st.selectbox("Assigned employee", agents)
    with f3:
        statuses = ["All statuses"] + sorted(requests["status"].unique().tolist())
        selected_status = st.selectbox("Request status", statuses)

filtered = requests.copy()
if selected_category != "All categories":
    filtered = filtered[filtered["request_type"] == selected_category]
if selected_agent != "All employees":
    filtered = filtered[filtered["assigned_to"] == selected_agent]
if selected_status != "All statuses":
    filtered = filtered[filtered["status"] == selected_status]

filtered_sla = calculate_sla_metrics(filtered)
sla_summary = get_sla_summary(filtered_sla)
status_lower = filtered["status"].str.lower()
priority_lower = filtered["priority"].str.lower()
active_mask = status_lower.isin(["open", "in progress"])

total = len(filtered)
open_n = int((status_lower == "open").sum())
progress_n = int((status_lower == "in progress").sum())
resolved_n = int((status_lower == "resolved").sum())
high_n = int((priority_lower == "high").sum())
overdue_n = int(sla_summary.get("overdue", 0))
due_today_n = int(sla_summary.get("due_today", 0))
due_soon_n = int(sla_summary.get("due_soon", 0))
on_track_n = int(sla_summary.get("on_track", 0))

# --------------------------- KPI cards ---------------------------
panel_title("Operations overview")
k1, k2, k3, k4, k5 = st.columns(5)
with k1: metric_card("TOTAL REQUESTS", total, "In current filtered view")
with k2: metric_card("OPEN REQUESTS", open_n, "Awaiting action")
with k3: metric_card("IN PROGRESS", progress_n, "Currently being handled")
with k4: metric_card("RESOLVED", resolved_n, "Marked as resolved")
with k5: metric_card("HIGH PRIORITY", high_n, "Across selected requests")

st.write("")
panel_title("SLA management at a glance")
s1, s2, s3, s4 = st.columns(4)
with s1: metric_card("OVERDUE", overdue_n, "Active requests past due date")
with s2: metric_card("DUE TODAY", due_today_n, "Requires attention today")
with s3: metric_card("DUE SOON", due_soon_n, "Due within the next day")
with s4: metric_card("ON TRACK", on_track_n, "Active requests with time remaining")

# --------------------------- Charts row 1 ---------------------------
st.write("")
left, right = st.columns([1, 1.35], gap="large")

with left:
    with st.container(border=True):
        st.markdown("### Unresolved requests by status")
        status_counts = (
            filtered[filtered["status"].str.lower().isin(["open", "in progress"])]
            ["status"].value_counts().rename_axis("Status").reset_index(name="Requests")
        )
        if status_counts.empty:
            st.info("No unresolved requests in this filtered view.")
        else:
            fig = px.pie(
                status_counts, names="Status", values="Requests", hole=0.62,
                color="Status",
                color_discrete_map={"Open": "#f4b942", "In Progress": "#2697c7"},
            )
            fig.update_traces(textposition="inside", textinfo="percent+value")
            fig.update_layout(
                showlegend=True, legend_title_text="", height=290,
                margin=dict(l=5, r=5, t=10, b=5),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig, use_container_width=True)

with right:
    with st.container(border=True):
        st.markdown("### Team workload by request status")
        workload = (
            filtered.groupby(["assigned_to", "status"]).size()
            .reset_index(name="Requests")
        )
        if workload.empty:
            st.info("No employee workload data available.")
        else:
            fig = px.bar(
                workload, x="Requests", y="assigned_to", color="status",
                orientation="h", barmode="stack", text="Requests",
                color_discrete_map={
                    "Open": "#2385bd", "In Progress": "#f39b32",
                    "Resolved": "#2ca66f",
                },
                labels={"assigned_to": "Employee", "status": "Status"},
            )
            fig.update_traces(textposition="inside")
            fig.update_layout(
                height=290, margin=dict(l=5, r=10, t=5, b=5),
                legend_title_text="", yaxis_title="", xaxis_title="Number of requests",
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig, use_container_width=True)

# --------------------------- Charts row 2 ---------------------------
left2, right2 = st.columns(2, gap="large")
with left2:
    with st.container(border=True):
        st.markdown("### Requests by category")
        category_counts = (
            filtered["request_type"].value_counts()
            .rename_axis("Category").reset_index(name="Requests")
            .sort_values("Requests", ascending=True)
        )
        if category_counts.empty:
            st.info("No category data available.")
        else:
            fig = px.bar(
                category_counts, x="Requests", y="Category", orientation="h",
                text="Requests", color="Requests",
                color_continuous_scale=["#b9dff1", "#1676ad"],
            )
            fig.update_layout(
                height=300, coloraxis_showscale=False,
                margin=dict(l=5, r=5, t=5, b=5), yaxis_title="", xaxis_title="Requests",
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig, use_container_width=True)

with right2:
    with st.container(border=True):
        st.markdown("### Priority distribution")
        priority_counts = (
            filtered["priority"].value_counts()
            .rename_axis("Priority").reset_index(name="Requests")
        )
        if priority_counts.empty:
            st.info("No priority data available.")
        else:
            fig = px.pie(
                priority_counts, names="Priority", values="Requests", hole=0.55,
                color="Priority",
                color_discrete_map={
                    "High": "#e45b5b", "Medium": "#f2b544", "Low": "#39a879"
                },
            )
            fig.update_traces(textposition="inside", textinfo="label+value")
            fig.update_layout(
                height=300, margin=dict(l=5, r=5, t=5, b=5),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                legend_title_text="",
            )
            st.plotly_chart(fig, use_container_width=True)

# --------------------------- SLA action centre ---------------------------
st.write("")
with st.container(border=True):
    st.markdown("### SLA breach and at-risk requests")
    active_sla = filtered_sla[
        filtered_sla["status"].astype(str).str.lower().isin(["open", "in progress"])
    ].copy()
    escalation = active_sla[
        active_sla["sla_status"].isin(["Overdue", "Due today"])
    ].copy()
    if escalation.empty:
        st.success("No overdue or due-today active requests in the selected view.")
    else:
        st.warning(f"{len(escalation)} active request(s) need supervisor attention.")
        cols = [c for c in [
            "request_id", "request_type", "priority", "assigned_to",
            "sla_due_date", "days_remaining", "sla_status"
        ] if c in escalation.columns]
        st.dataframe(escalation[cols], use_container_width=True, hide_index=True)

# --------------------------- Team table ---------------------------
with st.container(border=True):
    st.markdown("### Employee workload summary")
    if filtered.empty:
        st.info("No requests match the selected filters.")
    else:
        team = (
            filtered.groupby("assigned_to")
            .agg(
                Total_Requests=("request_id", "count"),
                Open=("status", lambda x: (x.str.lower() == "open").sum()),
                In_Progress=("status", lambda x: (x.str.lower() == "in progress").sum()),
                Resolved=("status", lambda x: (x.str.lower() == "resolved").sum()),
                High_Priority=("priority", lambda x: (x.str.lower() == "high").sum()),
            )
            .reset_index()
            .rename(columns={"assigned_to": "Employee"})
            .sort_values("Total_Requests", ascending=False)
        )
        st.dataframe(team, use_container_width=True, hide_index=True)

# --------------------------- Request register ---------------------------
with st.expander("View filtered request register", expanded=False):
    st.dataframe(filtered, use_container_width=True, hide_index=True)
    st.download_button(
        "Download supervisor report (CSV)",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="banking_supervisor_report.csv",
        mime="text/csv",
    )

st.caption(
    "Prototype uses the service_requests.csv sample data. SLA dates are calculated using "
    "calendar days. Resolution-time and SLA-compliance percentages are not displayed because "
    "the dataset does not yet contain actual resolution timestamps. Employee workload is a "
    "request count, not a productivity score. Escalations are highlighted; notifications "
    "are not automated yet."
)
