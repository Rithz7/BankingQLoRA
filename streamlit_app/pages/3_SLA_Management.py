import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = PROJECT_ROOT / "streamlit_app" / "data" / "service_requests.csv"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from streamlit_app.services.sla_service import calculate_sla_metrics, get_sla_summary

st.set_page_config(page_title="SLA Management", page_icon="⏱️", layout="wide")
st.title("⏱️ SLA Management")
st.caption("Banking Operations | Service Level Monitoring")
st.markdown("---")


@st.cache_data
def load_requests():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Service request file not found: {DATA_FILE}")
    return pd.read_csv(DATA_FILE, dtype={"request_id": str})


try:
    requests = load_requests()
    sla_data = calculate_sla_metrics(requests)
    summary = get_sla_summary(sla_data)
except Exception as error:
    st.error(f"Unable to load SLA information: {error}")
    st.stop()

st.subheader("SLA Overview")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Active Requests", summary["active_requests"])
c2.metric("Overdue", summary["overdue"])
c3.metric("Due Today", summary["due_today"])
c4.metric("Due Soon", summary["due_soon"])

c1, c2, c3 = st.columns(3)
c1.metric("On Track", summary["on_track"])
c2.metric("Open Requests", summary["open_requests"])
c3.metric("In Progress", summary["in_progress_requests"])

st.markdown("---")
st.subheader("SLA Monitoring Rules")
st.write("Due date = Created Date + SLA Days. This prototype uses calendar days.")
st.write("**Overdue:** Due date has passed and request is still active.")
st.write("**Due Today:** Request deadline is today.")
st.write("**Due Soon:** Deadline is within the next calendar day.")
st.write("**On Track:** More than one day remains.")
st.info(
    "Resolved requests are excluded from active SLA monitoring. "
    "Historical SLA compliance cannot be confirmed until actual resolution dates are recorded."
)

st.markdown("---")
st.subheader("Filter SLA Requests")

active_data = sla_data[
    sla_data["status"].astype(str).str.lower().isin(["open", "in progress"])
].copy()

f1, f2, f3 = st.columns(3)
with f1:
    sla_options = ["All"] + sorted(active_data["sla_status"].dropna().unique().tolist())
    selected_sla = st.selectbox("SLA Status", sla_options)
with f2:
    priority_options = ["All"] + sorted(active_data["priority"].dropna().unique().tolist())
    selected_priority = st.selectbox("Priority", priority_options)
with f3:
    type_options = ["All"] + sorted(active_data["request_type"].dropna().unique().tolist())
    selected_type = st.selectbox("Request Type", type_options)

filtered = active_data.copy()
if selected_sla != "All":
    filtered = filtered[filtered["sla_status"] == selected_sla]
if selected_priority != "All":
    filtered = filtered[filtered["priority"] == selected_priority]
if selected_type != "All":
    filtered = filtered[filtered["request_type"] == selected_type]

display_columns = [
    "request_id", "customer_id", "request_type", "priority", "status",
    "assigned_to", "created_date", "sla_days", "sla_due_date",
    "days_remaining", "sla_status"
]

st.markdown("---")
st.subheader("SLA Request Details")
st.write(f"Showing {len(filtered)} of {len(active_data)} active requests")
st.dataframe(
    filtered[display_columns],
    use_container_width=True,
    hide_index=True,
    column_config={
        "request_id": "Request ID",
        "customer_id": "Customer ID",
        "request_type": "Request Type",
        "priority": "Priority",
        "status": "Request Status",
        "assigned_to": "Assigned To",
        "created_date": "Created Date",
        "sla_days": "SLA Days",
        "sla_due_date": "SLA Due Date",
        "days_remaining": "Days Remaining",
        "sla_status": "SLA Status",
    }
)

st.markdown("---")
st.subheader("Escalation Candidates")
escalations = active_data[
    active_data["sla_status"].isin(["Overdue", "Due today"])
].copy()

if escalations.empty:
    st.success("No overdue or due-today active requests currently require escalation.")
else:
    st.warning(f"{len(escalations)} active request(s) require immediate attention.")
    st.dataframe(
        escalations[
            ["request_id", "request_type", "priority", "assigned_to",
             "sla_due_date", "days_remaining", "sla_status"]
        ],
        use_container_width=True,
        hide_index=True
    )

with st.expander("Resolved Requests - Historical SLA Review"):
    resolved = sla_data[
        sla_data["status"].astype(str).str.lower() == "resolved"
    ]
    st.write(f"Resolved requests: {len(resolved)}")
    st.dataframe(
        resolved[
            ["request_id", "request_type", "created_date",
             "sla_due_date", "sla_days", "sla_status"]
        ],
        use_container_width=True,
        hide_index=True
    )
    st.caption(
        "Add a resolved_date field in a future version to measure actual "
        "SLA compliance and resolution turnaround time."
    )

st.markdown("---")
download_data = filtered[display_columns].to_csv(index=False).encode("utf-8")
st.download_button(
    "Download SLA Report",
    data=download_data,
    file_name="banking_sla_report.csv",
    mime="text/csv"
)

st.caption(
    "Prototype: SLA calculations use calendar days. Escalation candidates "
    "are identified but notifications and escalation actions are not automated yet."
)
