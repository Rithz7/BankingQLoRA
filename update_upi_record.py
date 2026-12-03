import json
import shutil
from pathlib import Path
from datetime import datetime

path = Path("rag/knowledge_base/banking_faqs.json")

# Create a timestamped backup
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
backup = path.with_name(
    f"banking_faqs_before_timeline_fix_{timestamp}.json"
)
shutil.copy2(path, backup)

# Load existing records
with path.open("r", encoding="utf-8-sig") as f:
    records = json.load(f)

# Correct only the RBI UPI record
updated = False

for record in records:
    if record["id"] == "UPI-RBI-01":

        record["text"] = (
            "RBI's framework for failed transactions distinguishes "
            "UPI fund transfers from merchant payments. For a UPI "
            "fund transfer where the payer's account is debited but "
            "the beneficiary's account is not credited, if the "
            "beneficiary cannot be credited, auto-reversal is "
            "required by the beneficiary bank latest by T+1 day. "
            "For a UPI merchant payment where the account is debited "
            "but transaction confirmation is not received at the "
            "merchant location, auto-reversal is required within "
            "T+5 days. T refers to the transaction date (calendar "
            "date). Compensation of Rs.100 per day is payable for "
            "delay beyond the applicable T+1 or T+5 deadline, "
            "subject to the RBI framework's conditions. Where "
            "compensation is due, it is to be credited to the "
            "customer's account without waiting for a complaint "
            "or claim. These are outer limits under the framework, "
            "not a guarantee that every pending transaction will "
            "take this long. Establish the transaction category "
            "before applying a timeline and check current RBI "
            "guidance and approved bank procedures."
        )

        updated = True
        break

if not updated:
    raise ValueError("UPI-RBI-01 record was not found.")

# Save all records
with path.open("w", encoding="utf-8") as f:
    json.dump(records, f, indent=2, ensure_ascii=False)

print("Knowledge base updated successfully.")
print("Backup created:", backup)

# Verify the corrected record
with path.open("r", encoding="utf-8-sig") as f:
    check = json.load(f)

for record in check:
    if record["id"] == "UPI-RBI-01":
        print("\nVerified updated record:")
        print(record["text"])
        break
