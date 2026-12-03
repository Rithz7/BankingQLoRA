import json
import shutil
from pathlib import Path

path = Path("rag/knowledge_base/banking_faqs.json")
backup = path.with_name("banking_faqs_backup.json")

if not path.exists():
    raise FileNotFoundError(path)

if backup.exists():
    print(f"Backup already exists: {backup}")
    print("Keeping the existing backup unchanged.")
else:
    shutil.copy2(path, backup)
    print(f"Backup created: {backup}")

records = json.loads(path.read_text(encoding="utf-8-sig"))
by_id = {r["id"]: r for r in records}

required = {"ATM-01", "NEFT-01", "UPI-01", "UPI-02"}
missing = required - by_id.keys()
if missing:
    raise ValueError(f"Expected records missing: {sorted(missing)}")

by_id["ATM-01"]["text"] = (
    "RBI guidance for a failed ATM or white-label ATM transaction where "
    "the customer's account was debited: banks must re-credit the account "
    "within a maximum of T+5 calendar days, where T is the transaction day. "
    "For delay beyond this period, compensation is ₹100 per day. Customers "
    "should lodge a complaint with the card-issuing bank or ATM-owner bank "
    "at the earliest. Verify the transaction and applicable complaint process. "
    "Source: RBI ATM FAQ."
)

by_id["NEFT-01"]["text"] = (
    "RBI NEFT FAQ: beneficiary credit is expected within two hours from "
    "batch settlement. If credit cannot be afforded, the destination bank "
    "must return the transaction to the originating bank within two hours "
    "of completion of the batch. If neither credit nor return occurs within "
    "the prescribed period, penal interest at the current RBI LAF Repo Rate "
    "plus two percentage points applies for the period of delay, as described "
    "in the RBI FAQ. Verify batch settlement time, transaction status, and "
    "whether the transaction was credited or returned. Do not measure the "
    "two-hour period simply from customer initiation."
)

by_id["UPI-01"]["text"] = (
    "NPCI's UPI FAQ describes a transaction showing Pending where the payer "
    "has been debited but the beneficiary has not been credited. It says the "
    "transaction may be delayed at the beneficiary bank and that the amount "
    "may reach the beneficiary within 48 hours once the bank completes its "
    "daily settlements. Treat this as the FAQ guidance for the described "
    "pending state, not a universal timeline for every UPI failure. Verify "
    "the actual transaction status and applicable RBI framework."
)

by_id["UPI-02"]["text"] = (
    "NPCI's UPI FAQ says that for a failed transaction where the payer's "
    "account was debited, the amount should be refunded. If the refund does "
    "not arrive within one hour, NPCI advises contacting the bank's customer "
    "support. This customer-facing FAQ guidance must not be confused with "
    "the RBI's prescribed auto-reversal timelines for specific failed "
    "transaction categories. Confirm the transaction category and authoritative "
    "status before advising on a timeline."
)

rbi_id = "UPI-RBI-01"
rbi_source = (
    "https://www.rbi.org.in/commonman/Upload/English/Notification/PDFs/"
    "CIRCULAR677EC931A7A65E4D99AA957D8E85BC0A2A.PDF"
)

rbi_text = (
    "RBI's Harmonisation of Turn Around Time framework distinguishes UPI "
    "transaction categories. For a fund transfer where the payer's account "
    "is debited but the beneficiary's account is not credited, if the "
    "beneficiary cannot be credited, auto-reversal is required by the "
    "beneficiary bank latest by T+1 day. For a merchant payment where the "
    "account is debited but transaction confirmation is not received at the "
    "merchant location, the framework specifies auto-reversal within T+5 days. "
    "The applicable category must be established before applying a timeline. "
    "Check the current RBI framework and approved bank procedures."
)

if rbi_id in by_id:
    by_id[rbi_id]["title"] = "RBI framework for UPI failed transaction timelines"
    by_id[rbi_id]["text"] = rbi_text
    by_id[rbi_id]["source"] = rbi_source
else:
    records.append({
        "id": rbi_id,
        "title": "RBI framework for UPI failed transaction timelines",
        "text": rbi_text,
        "source": rbi_source
    })

# Preserve all existing records and other fields.
path.write_text(
    json.dumps(records, ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8"
)

# Re-read the saved file to verify JSON and required fields.
check = json.loads(path.read_text(encoding="utf-8"))
for record in check:
    for field in ("id", "title", "text", "source"):
        if not record.get(field):
            raise ValueError(f"Invalid record {record.get('id')}: missing {field}")

print(f"\nKnowledge base updated and validated: {len(check)} records")
print("Updated IDs: ATM-01, NEFT-01, UPI-01, UPI-02, UPI-RBI-01")
print(f"Backup: {backup}")
