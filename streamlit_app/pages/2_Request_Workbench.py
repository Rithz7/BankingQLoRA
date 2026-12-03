import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# =========================================================
# 1. PROJECT PATHS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = (
    PROJECT_ROOT
    / "streamlit_app"
    / "data"
    / "service_requests.csv"
)
LANGCHAIN_DIR = PROJECT_ROOT / "langchain_copilot"

# Import the existing, tested LangChain + QLoRA + RAG pipeline.
sys.path.insert(0, str(LANGCHAIN_DIR))
import copilot


# =========================================================
# 2. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Request Workbench",
    page_icon="🛠️",
    layout="wide"
)

st.title("🛠️ Request Workbench")
st.caption("AI-assisted Banking Service Request Resolution")
st.markdown("---")


# =========================================================
# 3. DATA ACCESS
# =========================================================

@st.cache_data
def load_requests():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Service request file not found: {DATA_FILE}"
        )

    data = pd.read_csv(DATA_FILE, dtype={"request_id": str})

    # Resolution tracking: preserve existing values and leave historical
    # resolved requests blank when their actual resolution date is unknown.
    if "resolved_date" not in data.columns:
        data["resolved_date"] = ""
    data["resolved_date"] = data["resolved_date"].fillna("").astype(str)

    required_columns = {
        "request_id",
        "customer_id",
        "request_type",
        "description",
        "channel",
        "priority",
        "status",
        "assigned_to",
        "created_date",
        "sla_days",
    }

    missing = required_columns - set(data.columns)
    if missing:
        raise ValueError(
            "Missing columns in service_requests.csv: "
            + ", ".join(sorted(missing))
        )

    return data


def save_requests(data):
    data.to_csv(DATA_FILE, index=False)
    load_requests.clear()


# =========================================================
# 4. LOAD THE EXISTING BANKING AI PIPELINE ONCE
# =========================================================

@st.cache_resource
def load_banking_chain():
    """
    Load the existing knowledge base and QLoRA V7 model once
    per Streamlit process. Reuse the existing LangChain chain.
    """

    copilot.rag_app.validate_setup()
    knowledge = copilot.rag_app.load_knowledge()
    tokenizer, model = copilot.rag_app.load_model()

    chain = copilot.build_banking_chain(
        knowledge,
        tokenizer,
        model
    )

    return chain


# =========================================================
# 5. LOAD REQUESTS AND SELECT INCIDENT
# =========================================================

try:
    df = load_requests()
except Exception as error:
    st.error(f"Could not load service requests: {error}")
    st.stop()

if df.empty:
    st.warning("No service requests are available.")
    st.stop()

st.subheader("Select Banking Service Request")

request_ids = df["request_id"].astype(str).tolist()

selected_id = st.selectbox(
    "Request ID",
    request_ids
)

selected_rows = df[
    df["request_id"].astype(str) == selected_id
]

if selected_rows.empty:
    st.error("The selected request could not be found.")
    st.stop()

request = selected_rows.iloc[0]


# =========================================================
# 6. DISPLAY REQUEST DETAILS
# =========================================================

st.markdown("---")
st.subheader("Request Details")

col1, col2, col3 = st.columns(3)

col1.metric("Request ID", str(request["request_id"]))
col2.metric("Request Type", str(request["request_type"]))
col3.metric("Priority", str(request["priority"]))

left, right = st.columns(2)

with left:
    st.write("**Customer ID:**", request["customer_id"])
    st.write("**Channel:**", request["channel"])
    st.write("**Assigned To:**", request["assigned_to"])

with right:
    st.write("**Current Status:**", request["status"])
    st.write("**Created Date:**", request["created_date"])
    st.write("**SLA (days):**", request["sla_days"])
    resolved_date = str(request.get("resolved_date", "")).strip()
    st.write("**Resolved Date:**", resolved_date if resolved_date else "Not recorded")

st.write("**Customer Issue:**")
st.info(str(request["description"]))


# =========================================================
# 7. BUILD CATEGORY-AWARE INCIDENT QUESTION
# =========================================================

def build_incident_question(row):
    """
    Include the structured incident type and description.
    The category-specific policy guard in copilot.py can then
    identify ATM, UPI merchant, or UPI fund-transfer cases.
    """

    request_type = str(row["request_type"]).strip()
    description = str(row["description"]).strip()
    request_id = str(row["request_id"]).strip()

    category_instructions = {
        "ATM Failure": (
            "This is a failed ATM cash withdrawal. Apply ATM "
            "failed-transaction rules only. Do not apply UPI rules."
        ),
        "UPI Dispute": (
            "This is a UPI dispute. Determine whether it is a "
            "merchant payment or fund transfer from the issue "
            "description. Do not confuse the two categories."
        ),
        "NEFT Delay": (
            "This is an NEFT transfer issue. Apply NEFT rules only."
        ),
        "Bank Statement": (
            "This is a bank statement service request. Do not "
            "apply ATM, UPI, or NEFT transaction rules."
        ),
        "Account Service": (
            "This is an account service request. Do not apply "
            "ATM, UPI, or NEFT transaction rules."
        ),
    }

    instruction = category_instructions.get(
        request_type,
        "Analyze the request using its stated service category."
    )

    return (
        f"Banking service request ID: {request_id}\n"
        f"Request category: {request_type}\n"
        f"Customer issue: {description}\n\n"
        f"Category instruction: {instruction}\n"
        "Provide a resolution recommendation specifically for "
        "this request. Use the relevant retrieved knowledge and "
        "do not substitute a policy from another transaction type."
    )


# =========================================================
# 8. AI RESOLUTION ASSISTANT
# =========================================================

st.markdown("---")
st.subheader("AI Resolution Assistant")

if st.button(
    "Analyze Request with AI",
    type="primary",
    use_container_width=False
):

    incident_question = build_incident_question(request)

    with st.spinner(
        "Loading the banking AI pipeline and analyzing the request..."
    ):
        try:
            banking_chain = load_banking_chain()

            result = banking_chain.invoke({
                "question": incident_question
            })

            # Keep the analysis associated with this request.
            st.session_state[
                f"analysis_{selected_id}"
            ] = result

        except Exception as error:
            st.error(
                f"AI analysis failed: {type(error).__name__}: {error}"
            )


# =========================================================
# 9. DISPLAY AI RESULT AND SOURCES
# =========================================================

result_key = f"analysis_{selected_id}"

if result_key in st.session_state:

    result = st.session_state[result_key]

    st.success("AI analysis completed.")

    st.markdown("### Resolution Recommendation")
    st.markdown(result["answer"])

    with st.expander("Retrieved Banking Knowledge", expanded=False):
        retrieved = result.get("retrieved", [])

        if not retrieved:
            st.info("No knowledge records were retrieved.")
        else:
            # Use the existing reference display function.
            copilot.rag_app.display_references(retrieved)


# =========================================================
# 10. UPDATE REQUEST STATUS
# =========================================================

st.markdown("---")
st.subheader("Update Request Status")

status_options = [
    "Open",
    "In Progress",
    "Resolved"
]

current_status = str(request["status"])

if current_status not in status_options:
    status_options.append(current_status)

new_status = st.selectbox(
    "Select New Status",
    status_options,
    index=status_options.index(current_status)
)

if st.button("Save Status Update"):

    updated_df = load_requests()

    mask = (
        updated_df["request_id"].astype(str) == selected_id
    )

    if not mask.any():
        st.error("Request not found. No changes were saved.")
    else:
        old_status = str(updated_df.loc[mask, "status"].iloc[0]).strip()
        updated_df.loc[mask, "status"] = new_status

        if new_status == "Resolved" and old_status != "Resolved":
            # Record the date on the first transition into Resolved.
            updated_df.loc[mask, "resolved_date"] = (
                pd.Timestamp.today().date().isoformat()
            )
        elif new_status != "Resolved" and old_status == "Resolved":
            # Clear the date if a resolved request is reopened.
            updated_df.loc[mask, "resolved_date"] = ""

        try:
            save_requests(updated_df)
            st.success(
                f"Request {selected_id} status updated to {new_status}."
            )
            st.rerun()
        except Exception as error:
            st.error(f"Could not save status: {error}")


# =========================================================
# 11. WORKBENCH NOTES
# =========================================================

st.markdown("---")
st.caption(
    "Prototype note: AI recommendations are decision support. "
    "Employees must verify the retrieved policy and approve any "
    "customer-facing action. Status updates and resolution dates are "
    "currently stored in the local CSV file. Historical resolution "
    "dates are left blank when they were not recorded."
)
