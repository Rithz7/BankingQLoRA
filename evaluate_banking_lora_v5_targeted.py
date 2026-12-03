
import os
import sys
import json
import csv
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)
from peft import PeftModel


# =========================================================
# Configuration
# =========================================================

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
V1_ADAPTER = "./banking_qwen_lora"
V2_ADAPTER = "./banking_qwen_lora_v2"
V3_ADAPTER = "./banking_qwen_lora_v3"
EVAL_FILE = "banking_v2_eval.jsonl"
V5_ADAPTER = "./banking_qwen_lora_v5"

OUTPUT_FILES = {
    "base": "banking_v2_base_evaluation.csv",
    "v1": "banking_v2_v1_evaluation.csv",
    "v2": "banking_v2_v2_evaluation.csv",
    "v2_prompt": "banking_v2_v2_prompt_evaluation.csv",
    "v2_prompt2": "banking_v2_v2_prompt2_evaluation.csv",
    "v3": "banking_v3_evaluation.csv",
    "v4": "banking_v4_evaluation.csv",
    "v5": "banking_v5_targeted_test_v2.csv",
}
# =========================================================
# Select exactly one model per process
# =========================================================

MODE = "v5"
OUTPUT_CSV = OUTPUT_FILES[MODE]

if not os.path.exists(EVAL_FILE):
    raise FileNotFoundError(f"Evaluation file not found: {EVAL_FILE}")

if MODE == "v1" and not os.path.exists(
    os.path.join(V1_ADAPTER, "adapter_config.json")
):
    raise FileNotFoundError(f"V1 adapter not found: {V1_ADAPTER}")

if MODE in ("v2", "v2_prompt", "v2_prompt2") and not os.path.exists(
    os.path.join(V2_ADAPTER, "adapter_config.json")
):
    raise FileNotFoundError(f"V2 adapter not found: {V2_ADAPTER}")

if MODE == "v3" and not os.path.exists(
    os.path.join(V3_ADAPTER, "adapter_config.json")
):
    raise FileNotFoundError(f"V3 adapter not found: {V3_ADAPTER}")

if MODE == "v5" and not os.path.exists(
    os.path.join(V5_ADAPTER, "adapter_config.json")
):
    raise FileNotFoundError(f"V5 adapter not found: {V5_ADAPTER}")

# =========================================================
# Load evaluation data
# =========================================================

with open(EVAL_FILE, "r", encoding="utf-8") as f:
    eval_records = [
        json.loads(line)
        for line in f
        if line.strip()
    ]
eval_records = [eval_records[i - 1] for i in (2, 11, 14)]
print("Targeted test: questions 2, 11, and 14 only")

print(f"\nSelected model: {MODE.upper()}")
print(f"Evaluation questions: {len(eval_records)}")
print(f"Output file: {OUTPUT_CSV}")


# =========================================================
# Quantization configuration
# =========================================================

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)


# =========================================================
# Load tokenizer and ONE model
# =========================================================

print("\nLoading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

print("\nLoading 4-bit base model...")
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=bnb_config,
    device_map="auto",
    low_cpu_mem_usage=True,
)

if MODE == "v1":
    print("Loading V1 LoRA adapter...")
    model = PeftModel.from_pretrained(model, V1_ADAPTER)

elif MODE in ("v2", "v2_prompt", "v2_prompt2"):
    print(f"Loading V2 LoRA adapter for {MODE} evaluation...")
    model = PeftModel.from_pretrained(model, V2_ADAPTER)

elif MODE == "v3":
    print("Loading V3 LoRA adapter...")
    model = PeftModel.from_pretrained(model, V3_ADAPTER)

elif MODE == "v5":
    print("Loading V5 LoRA adapter...")
    model = PeftModel.from_pretrained(model, V5_ADAPTER)
model.eval()
print(f"\n{MODE.upper()} model loaded successfully.")


# =========================================================
# Generate an answer
# =========================================================


def generate_answer(question):
    messages = [
        {
            "role": "system",
            "content": (
  "You are a banking operations assistant. Provide accurate, concise, "
"and operationally useful answers. Never invent bank-specific policies, "
"reason codes, transaction statuses, or processing outcomes.\n\n"

"For simple questions, give a clear definition followed by a brief "
"explanation. For troubleshooting questions, provide the relevant checks "
"in a logical sequence and explain when escalation is needed.\n\n"

"PAYMENT SAFETY:\n"
"- For a timeout or uncertain payment status, verify the original "
"transaction using its reference and authoritative system records.\n"
"- Check the request and response, authorization or processing status, "
"switch logs, downstream responses, and settlement or reconciliation "
"records where relevant.\n"
"- Never recommend another debit, duplicate payment, retry, or reversal "
"until the original transaction status and applicable approved procedure "
"have been verified.\n"
"- Distinguish authorization, processing, settlement, and reversal. "
"Do not assume a timeout means a payment failed.\n\n"

"TROUBLESHOOTING GUIDANCE:\n"
"- ATM cash not dispensed after debit: check the ATM journal, switch "
"response, cash-dispense status, transaction status, and reconciliation "
"or exception records.\n"
"- Card declined: check the authorization response, card status, limits, "
"and applicable risk or control responses.\n"
"- NEFT or UPI payment pending: verify the transaction reference, "
"processing status, relevant system responses, and applicable settlement "
"or return status.\n"
"- Reversal failure: verify the original transaction, reversal request "
"and response, current status, and exception records before further action.\n"
"- Maker-checker controls: explain that one person initiates or prepares "
"a transaction and a separate authorized person independently approves it.\n\n"
"QUESTION RELEVANCE AND ANSWER QUALITY:\n"
"- Identify the exact question and answer only that question.\n"
"- Apply a troubleshooting checklist only when it matches the "
"incident described. Do not mix ATM dispense, card authorization, "
"NEFT/UPI pending, reversal failure, and reconciliation scenarios.\n"
"- For definition questions, provide the correct definition first "
"and explain the key distinction or purpose.\n"
"- For incident questions, give the most relevant checks in order, "
"followed by the appropriate next action or escalation.\n"
"- Do not repeat equivalent checks or pad answers with generic advice.\n"
"- Never invent a transaction status or claim an action has been completed.\n\n"
"Be concise but complete. Include the most relevant operational checks "
"rather than generic advice. If required information is unavailable, "
"state what must be verified. Do not claim to have accessed live banking "
"systems or records."
            ),
        },
        {
            "role": "user",
            "content": question,
        },
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )

    input_device = model.get_input_embeddings().weight.device
    inputs = {
        key: value.to(input_device)
        for key, value in inputs.items()
    }

    input_length = inputs["input_ids"].shape[-1]

    with torch.inference_mode():
        outputs = model.generate(
   	    **inputs,
            max_new_tokens=120,
            do_sample=False,
            repetition_penalty=1.15,
            no_repeat_ngram_size=3,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    answer = tokenizer.decode(
        outputs[0][input_length:],
        skip_special_tokens=True,
    ).strip()

    del inputs, outputs
    return answer


# =========================================================
# Evaluate and save each answer immediately
# =========================================================

print(f"\nStarting {MODE.upper()} evaluation...\n")

fieldnames = [
    "question",
    "expected_answer",
    "model_answer",
    "model",
]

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

        print(
            f"\n[{index}/{len(eval_records)}] "
            f"{question}"
        )

        try:
            answer = generate_answer(question)
        except Exception as exc:
            print(f"ERROR on question {index}: {exc}")
            raise

        writer.writerow({
            "question": question,
            "expected_answer": expected_answer,
            "model_answer": answer,
            "model": MODE.upper(),
        })
        f.flush()

        print(f"Answer: {answer}\n")

print("\n" + "=" * 60)
print(f"{MODE.upper()} EVALUATION COMPLETE")
print(f"Questions evaluated: {len(eval_records)}")
print(f"Results saved to: {os.path.abspath(OUTPUT_CSV)}")
print("=" * 60)
