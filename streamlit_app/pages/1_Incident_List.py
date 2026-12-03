
import streamlit as st
import pandas as pd
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Incident List",
    page_icon="📋",
    layout="wide"
)

# Load service requests
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = PROJECT_ROOT / "streamlit_app" / "data" / "service_requests.csv"


@st.cache_data
def load_requests():
    return pd.read_csv(DATA_FILE)


df = load_requests()

# Page title
st.title("📋 Banking Service Requests")
st.caption("Incident List | Banking Operations Copilot")

st.markdown("---")

# KPI metrics
col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Requests", len(df))
col2.metric("Open Requests", (df["status"] == "Open").sum())
col3.metric("High Priority", (df["priority"] == "High").sum())
col4.metric("Resolved", (df["status"] == "Resolved").sum())

st.markdown("---")

# Search
st.subheader("Search and Filter Requests")

search = st.text_input(
    "Search by Request ID or Customer ID"
)

col1, col2, col3 = st.columns(3)

with col1:
    request_types = ["All"] + sorted(df["request_type"].unique().tolist())
    selected_type = st.selectbox("Request Type", request_types)

with col2:
    priorities = ["All"] + sorted(df["priority"].unique().tolist())
    selected_priority = st.selectbox("Priority", priorities)

with col3:
    statuses = ["All"] + sorted(df["status"].unique().tolist())
    selected_status = st.selectbox("Status", statuses)

# Apply filters
filtered_df = df.copy()

if search:
    filtered_df = filtered_df[
        filtered_df["request_id"].astype(str).str.contains(
            search, case=False, na=False
        )
        |
        filtered_df["customer_id"].astype(str).str.contains(
            search, case=False, na=False
        )
    ]

if selected_type != "All":
    filtered_df = filtered_df[
        filtered_df["request_type"] == selected_type
    ]

if selected_priority != "All":
    filtered_df = filtered_df[
        filtered_df["priority"] == selected_priority
    ]

if selected_status != "All":
    filtered_df = filtered_df[
        filtered_df["status"] == selected_status
    ]

# Display table
st.markdown("---")
st.subheader("Service Request Details")

st.write(f"Showing {len(filtered_df)} of {len(df)} requests")

st.dataframe(
    filtered_df,
    use_container_width=True,
    hide_index=True
)

# Download filtered data
csv_data = filtered_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Filtered Requests",
    data=csv_data,
    file_name="banking_service_requests.csv",
    mime="text/csv"
)
