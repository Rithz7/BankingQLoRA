"""
Banking QLoRA V7 targeted-data training script.

Uses:
  Dataset: banking_v7_targeted_combined_242.jsonl
  Base model: Qwen/Qwen2.5-1.5B-Instruct
  Output adapter: ./banking_qwen_lora_v7

Safety:
- Does not load from or write to the V5 adapter.
- Refuses to overwrite an existing V7 output folder.
- Validates JSONL structure, example count, and duplicate questions before loading the model.
- Requires explicit confirmation before training.

Important: the existing 227 examples received an editorial review pass, not comprehensive
source-by-source validation as bank-approved/gold-standard answers. The 15 new targeted
examples are drafted additions and also require human/source validation.
"""

import json
import os
import sys

import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig


# ============================================================
# Configuration — V7 uses its own dataset and output directory
# ============================================================

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
TRAIN_FILE = "banking_v7_targeted_combined_242.jsonl"
OUTPUT_DIR = "./banking_qwen_lora_v7"
EXPECTED_EXAMPLES = 242

SYSTEM_PROMPT = (
    "You are a banking operations assistant. Provide accurate, practical, "
    "clearly structured guidance for banking operations teams. Distinguish "
    "general guidance from rules that depend on the payment system, jurisdiction, "
    "or bank policy. Do not invent bank-specific procedures. If a case depends "
    "on a bank's approved procedure, scheme rules, cutoff time, or current status, "
    "say so and recommend checking the authoritative source or escalating through "
    "the approved process. For uncertain transaction outcomes, recommend checking "
    "the authoritative transaction status and reconciliation records before advising "
    "the customer or initiating another transaction."
)


# ============================================================
# Pre-flight checks — before loading the model
# ============================================================

print("=" * 72)
print("BANKING QLoRA V7 — PRE-FLIGHT CHECK")
print("=" * 72)

if not os.path.isfile(TRAIN_FILE):
    raise FileNotFoundError(
        f"Training file not found: {TRAIN_FILE}\n"
        "Download banking_v7_targeted_combined_242.jsonl and place "
        "it in the same folder as this script."
    )

if os.path.exists(OUTPUT_DIR):
    raise FileExistsError(
        f"Output folder already exists: {OUTPUT_DIR}\n"
        "To protect existing work, this script will not overwrite it. "
        "If you intentionally want a separate run, change OUTPUT_DIR to a "
        "new folder name in this script."
    )

records = []
with open(TRAIN_FILE, "r", encoding="utf-8") as f:
    for line_no, line in enumerate(f, start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {line_no}: {exc}") from exc

        if not isinstance(item, dict):
            raise ValueError(f"Line {line_no} must contain a JSON object.")

        question = item.get("question")
        answer = item.get("answer")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"Line {line_no} has a missing/empty 'question'.")
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError(f"Line {line_no} has a missing/empty 'answer'.")

        records.append({"question": question.strip(), "answer": answer.strip()})

if len(records) != EXPECTED_EXAMPLES:
    raise ValueError(
        f"Expected {EXPECTED_EXAMPLES} examples, found {len(records)}. "
        "Check the dataset file before training."
    )


def normalize(text):
    return " ".join(text.casefold().split())


normalized_questions = [normalize(r["question"]) for r in records]
if len(set(normalized_questions)) != len(normalized_questions):
    seen = set()
    duplicates = []
    for question in normalized_questions:
        if question in seen and question not in duplicates:
            duplicates.append(question)
        seen.add(question)
    raise ValueError(
        "Duplicate questions found. Training cancelled. Examples: "
        + " | ".join(duplicates[:5])
    )

print(f"Dataset file: {TRAIN_FILE}")
print(f"Validated examples: {len(records)}")
print(f"Output adapter: {OUTPUT_DIR}")
print("V5 and V6 adapters: will not be modified.")
print()
print("DATA QUALITY NOTICE:")
print("- The 242-example file preserves the previous 227 candidate examples and adds 15 targeted examples for NEFT investigation, API timeout/retry safety, and daily reconciliation.")
print("- The previous 65 additions received an editorial review pass; the 15 new targeted examples are drafted for this run and still need human/source validation.")
print("- The full dataset is not comprehensive source-by-source gold-standard validation.")
print("- Public guidance is not a substitute for bank-approved procedures.")
print("- Keep the separate evaluation set unchanged for fair comparison across versions.")
print()

confirmation = input(
    "Have you reviewed the dataset and want to start V7 training? Type YES: "
).strip()

if confirmation != "YES":
    print("Training cancelled. No model was loaded and no adapter was changed.")
    sys.exit(0)


# ============================================================
# Load tokenizer and dataset
# ============================================================

print("\nLoading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

dataset = load_dataset("json", data_files=TRAIN_FILE, split="train")
if len(dataset) != EXPECTED_EXAMPLES:
    raise ValueError(
        f"Dataset library loaded {len(dataset)} rows; expected {EXPECTED_EXAMPLES}."
    )

print(f"V7 training examples: {len(dataset)}")


def format_example(example):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": example["question"]},
        {"role": "assistant", "content": example["answer"]},
    ]
    return {
        "text": tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
    }


dataset = dataset.map(
    format_example,
    remove_columns=dataset.column_names,
)
print("Dataset formatting completed.")


# ============================================================
# 4-bit base model — same core setup as V5 for comparison
# ============================================================

print("\nLoading Qwen base model in 4-bit...")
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
model.config.use_cache = False
print("Model loaded.")
print("Model dtype:", model.dtype)


# ============================================================
# LoRA configuration — unchanged from V5
# ============================================================

lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    bias="none",
    task_type="CAUSAL_LM",
)


# ============================================================
# Training configuration — unchanged from V5
# ============================================================

training_args = SFTConfig(
    output_dir=OUTPUT_DIR,
    num_train_epochs=3,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    learning_rate=2e-4,
    max_length=256,
    logging_steps=1,
    save_steps=50,
    save_total_limit=2,
    gradient_checkpointing=True,
    optim="paged_adamw_8bit",
    fp16=False,
    bf16=False,
    report_to="none",
    remove_unused_columns=False,
)


# ============================================================
# Train and save V7
# ============================================================

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    processing_class=tokenizer,
    peft_config=lora_config,
)

print("\nTrainable parameters:")
trainer.model.print_trainable_parameters()

print("\n" + "=" * 72)
print("STARTING BANKING QLoRA V7 TRAINING")
print("=" * 72)

train_result = trainer.train()

print("\nSaving V7 adapter...")
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

# Save simple training metrics for recordkeeping.
metrics_path = os.path.join(OUTPUT_DIR, "training_metrics.json")
metrics = {
    key: float(value) if isinstance(value, (int, float)) else str(value)
    for key, value in train_result.metrics.items()
}
with open(metrics_path, "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=2)

print("\n" + "=" * 72)
print("BANKING QLoRA V7 TRAINING COMPLETE")
print(f"Adapter saved to: {OUTPUT_DIR}")
print(f"Metrics saved to: {metrics_path}")
print("V5 adapter remains unchanged.")
print("=" * 72)
