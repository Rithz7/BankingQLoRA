"""
Banking QLoRA V5/V6 evaluation script.

Default: evaluates V6 on the existing 30-question evaluation set.
To evaluate V5, change MODE below from "v6" to "v5" and run again.

Important:
- Uses the SAME evaluation questions and generation prompt for V5 and V6.
- Loads only one adapter per run to reduce GTX 1650 memory pressure.
- Does not train or modify any adapter.
- Saves each generated answer immediately to CSV.
- Refuses to overwrite an existing results CSV.
"""

import csv
import json
import os
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)
from peft import PeftModel


# ============================================================
# Configuration
# ============================================================

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

# Keep this evaluation set unchanged for a fair V5/V6 comparison.
EVAL_FILE = "banking_v2_eval.jsonl"

ADAPTERS = {
    "v5": "./banking_qwen_lora_v5",
    "v6": "./banking_qwen_lora_v6",
}

OUTPUT_FILES = {
    "v5": "banking_v5_evaluation.csv",
    "v6": "banking_v6_evaluation.csv",
}

# Change to "v5" only when you want to evaluate V5 again.
MODE = "v6"

# Keep generation settings identical for V5 and V6.
MAX_NEW_TOKENS = 160


# ============================================================
# Validate inputs before loading the model
# ============================================================

if MODE not in ADAPTERS:
    raise ValueError(f"MODE must be one of {list(ADAPTERS)}; got {MODE!r}.")

ADAPTER_DIR = ADAPTERS[MODE]
OUTPUT_CSV = OUTPUT_FILES[MODE]

if not os.path.isfile(EVAL_FILE):
    raise FileNotFoundError(
        f"Evaluation file not found: {EVAL_FILE}\n"
        "Place the existing banking_v2_eval.jsonl file beside this script."
    )

if not os.path.isfile(os.path.join(ADAPTER_DIR, "adapter_config.json")):
    raise FileNotFoundError(
        f"{MODE.upper()} adapter not found: {ADAPTER_DIR}\n"
        "Train V6 first if you are evaluating V6. Check the adapter folder name."
    )

if os.path.exists(OUTPUT_CSV):
    raise FileExistsError(
        f"Results file already exists: {OUTPUT_CSV}\n"
        "To avoid overwriting earlier results, rename or back up that CSV, "
        "or change OUTPUT_FILES for this run."
    )

eval_records = []
with open(EVAL_FILE, "r", encoding="utf-8") as f:
    for line_no, line in enumerate(f, start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSON in evaluation file on line {line_no}: {exc}"
            ) from exc

        if not isinstance(record, dict):
            raise ValueError(f"Line {line_no} must be a JSON object.")
        if not isinstance(record.get("question"), str) or not record["question"].strip():
            raise ValueError(f"Line {line_no} has a missing/empty question.")
        if not isinstance(record.get("answer"), str) or not record["answer"].strip():
            raise ValueError(f"Line {line_no} has a missing/empty answer.")

        eval_records.append(record)

if not eval_records:
    raise ValueError(f"No evaluation questions found in {EVAL_FILE}.")

print("=" * 72)
print(f"BANKING QLoRA {MODE.upper()} — EVALUATION")
print("=" * 72)
print(f"Base model: {BASE_MODEL}")
print(f"Adapter: {ADAPTER_DIR}")
print(f"Evaluation file: {EVAL_FILE}")
print(f"Questions: {len(eval_records)}")
print(f"Output CSV: {OUTPUT_CSV}")
print("The adapter will not be changed.")
print()


# ============================================================
# Load tokenizer and one 4-bit model
# ============================================================

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print("Loading 4-bit base model...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=bnb_config,
    device_map="auto",
    low_cpu_mem_usage=True,
)

print(f"Loading {MODE.upper()} adapter...")
model = PeftModel.from_pretrained(model, ADAPTER_DIR)
model.eval()
print(f"{MODE.upper()} model loaded successfully.\n")


# ============================================================
# Fixed evaluation prompt — identical for V5 and V6
# ============================================================

SYSTEM_PROMPT = (
    "You are a banking operations assistant. Provide accurate, concise, "
    "operationally useful answers. Never invent bank-specific policies, reason "
    "codes, transaction statuses, or processing outcomes. For simple questions, "
    "give a clear definition followed by a brief explanation. For troubleshooting "
    "questions, provide relevant checks in a logical sequence and explain when "
    "escalation is needed. For a timeout or uncertain payment status, verify the "
    "original transaction using its reference and authoritative system records. "
    "Check request and response details, processing or authorization status, "
    "switch logs, downstream responses, and settlement or reconciliation records "
    "where relevant. Do not recommend a duplicate payment, retry, debit, or reversal "
    "until the original status and applicable approved procedure have been verified. "
    "Do not assume a timeout means a payment failed. Distinguish authorization, "
    "processing, settlement, and reversal. For ATM cash not dispensed after debit, "
    "check the ATM journal, switch response, cash-dispense status, transaction status, "
    "and reconciliation or exception records. For a declined card, check the "
    "authorization response, card status, limits, and applicable risk or control "
    "responses. For a pending NEFT or UPI payment, verify the transaction reference, "
    "processing status, relevant system responses, and applicable settlement or return "
    "status. For reversal failure, verify the original transaction, reversal request "
    "and response, current status, and exception records. For maker-checker controls, "
    "explain that one person initiates or prepares a transaction and a separate "
    "authorized person independently approves it. Answer the exact question. Do not "
    "mix unrelated troubleshooting scenarios, repeat equivalent checks, or pad answers "
    "with generic advice. Never claim an action has been completed or that you accessed "
    "live banking systems. If information is unavailable, state what must be verified. "
    "Bank-specific procedures and current scheme rules must be checked against approved "
    "authoritative sources."
)


def generate_answer(question):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )

    input_device = model.get_input_embeddings().weight.device
    inputs = {key: value.to(input_device) for key, value in inputs.items()}
    input_length = inputs["input_ids"].shape[-1]

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    answer = tokenizer.decode(
        outputs[0][input_length:],
        skip_special_tokens=True,
    ).strip()

    del inputs, outputs
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return answer


# ============================================================
# Evaluate and checkpoint each answer to CSV
# ============================================================

fieldnames = ["question", "expected_answer", "model_answer", "model"]

print(f"Starting {MODE.upper()} evaluation...\n")

with open(
    OUTPUT_CSV,
    "w",
    newline="",
    encoding="utf-8-sig",
) as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    f.flush()

    for index, record in enumerate(eval_records, start=1):
        question = record["question"]
        expected_answer = record["answer"]

        print(f"[{index}/{len(eval_records)}] {question}")

        try:
            answer = generate_answer(question)
        except Exception as exc:
            print(f"\nERROR on question {index}: {exc}")
            print(f"Completed answers, if any, are saved in {OUTPUT_CSV}.")
            raise

        writer.writerow({
            "question": question,
            "expected_answer": expected_answer,
            "model_answer": answer,
            "model": MODE.upper(),
        })
        f.flush()

        print(f"Answer: {answer}\n")

print("=" * 72)
print(f"{MODE.upper()} EVALUATION COMPLETE")
print(f"Questions evaluated: {len(eval_records)}")
print(f"Results saved to: {os.path.abspath(OUTPUT_CSV)}")
print("=" * 72)
