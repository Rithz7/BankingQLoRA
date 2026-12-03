from datetime import date, datetime
from pathlib import Path

import pandas as pd


def calculate_sla_metrics(
    requests: pd.DataFrame,
    today: date | None = None,
    due_soon_days: int = 1,
) -> pd.DataFrame:
    """
    Add SLA due date, days remaining, and monitoring status.

    Prototype assumption:
    - sla_days means calendar days.
    - Due date = created_date + sla_days.
    - Open and In Progress requests are actively monitored.
    - Resolved requests are marked closed; actual SLA compliance
      cannot be confirmed until a resolved_date is recorded.
    """

    if today is None:
        today = date.today()

    required_columns = {
        "request_id",
        "status",
        "created_date",
        "sla_days",
    }

    missing = required_columns - set(requests.columns)
    if missing:
        raise ValueError(
            "Missing required SLA columns: "
            + ", ".join(sorted(missing))
        )

    result = requests.copy()

    result["created_date"] = pd.to_datetime(
        result["created_date"],
        errors="coerce"
    ).dt.date

    result["sla_days"] = pd.to_numeric(
        result["sla_days"],
        errors="coerce"
    )

    def due_date_for_row(row):
        created = row["created_date"]
        sla_days = row["sla_days"]

        if pd.isna(created) or pd.isna(sla_days):
            return None

        return created + pd.Timedelta(days=int(sla_days))

    result["sla_due_date"] = result.apply(
        due_date_for_row,
        axis=1
    )

    result["days_remaining"] = result["sla_due_date"].apply(
        lambda due: (due - today).days if due is not None else None
    )

    def status_for_row(row):
        current_status = str(row["status"]).strip().lower()

        if current_status == "resolved":
            return "Closed - resolution date not recorded"

        if current_status not in {"open", "in progress"}:
            return "Needs review"

        days_remaining = row["days_remaining"]

        if days_remaining is None or pd.isna(days_remaining):
            return "Missing SLA data"

        if days_remaining < 0:
            return "Overdue"

        if days_remaining == 0:
            return "Due today"

        if days_remaining <= due_soon_days:
            return "Due soon"

        return "On track"

    result["sla_status"] = result.apply(
        status_for_row,
        axis=1
    )

    return result


def get_sla_summary(sla_data: pd.DataFrame) -> dict:
    """
    Return counts for active SLA monitoring.
    Resolved requests are excluded from active SLA counts.
    """

    active = sla_data[
        sla_data["status"].astype(str).str.lower().isin(
            ["open", "in progress"]
        )
    ]

    return {
        "total_requests": int(len(sla_data)),
        "active_requests": int(len(active)),
        "open_requests": int(
            (active["status"].astype(str).str.lower() == "open").sum()
        ),
        "in_progress_requests": int(
            (
                active["status"].astype(str).str.lower()
                == "in progress"
            ).sum()
        ),
        "overdue": int((active["sla_status"] == "Overdue").sum()),
        "due_today": int((active["sla_status"] == "Due today").sum()),
        "due_soon": int((active["sla_status"] == "Due soon").sum()),
        "on_track": int((active["sla_status"] == "On track").sum()),
        "closed_without_resolution_date": int(
            (
                sla_data["sla_status"]
                == "Closed - resolution date not recorded"
            ).sum()
        ),
    }
