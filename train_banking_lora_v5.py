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
# Banking QLoRA V5
# - Uses the separate 138-example candidate dataset.
# - Keeps V2/V3 adapters and datasets unchanged.
# - Uses the same main hyperparameters as V3 for comparison.
# ============================================================

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
TRAIN_FILE = "banking_v5_train_candidate_162.jsonl"
OUTPUT_DIR = "./banking_qwen_lora_v5"
EXPECTED_EXAMPLES = 162

print("=" * 68)
print("BANKING QLoRA V5 — PRE-FLIGHT CHECK")
print("=" * 68)

if not os.path.isfile(TRAIN_FILE):
    raise FileNotFoundError(
        f"Training file not found: {TRAIN_FILE}\n"
        "Copy banking_v5_train_candidate_162.jsonl into this folder first."
    )

if os.path.exists(OUTPUT_DIR):
    raise FileExistsError(
        f"Output folder already exists: {OUTPUT_DIR}\n"
        "To protect existing work, this script will not overwrite it. "
        "Choose a new output folder name only if you intentionally want another run."
    )

# Validate JSONL before loading the large model.
records = []
with open(TRAIN_FILE, "r", encoding="utf-8") as f:
    for line_no, line in enumerate(f, start=1):
        if not line.strip():
            continue
        import json
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {line_no}: {exc}") from exc

        if not isinstance(item, dict):
            raise ValueError(f"Line {line_no} must be a JSON object.")
        if not isinstance(item.get("question"), str) or not item["question"].strip():
            raise ValueError(f"Line {line_no} has a missing/empty 'question'.")
        if not isinstance(item.get("answer"), str) or not item["answer"].strip():
            raise ValueError(f"Line {line_no} has a missing/empty 'answer'.")
        records.append(item)

if len(records) != EXPECTED_EXAMPLES:
    raise ValueError(
        f"Expected {EXPECTED_EXAMPLES} examples, found {len(records)}. "
        "Check the candidate dataset before training."
    )

def normalize(text):
    return " ".join(text.casefold().split())

questions = [normalize(r["question"]) for r in records]
if len(set(questions)) != len(questions):
    raise ValueError("Duplicate questions found in the candidate dataset.")

print(f"Dataset file: {TRAIN_FILE}")
print(f"Validated examples: {len(records)}")
print(f"Output adapter: {OUTPUT_DIR}")
print()
print("IMPORTANT DATA QUALITY CHECK:")
print("- The merged 162-example candidate includes the existing 138-example candidate plus 24 V5 pilot examples.")
print("- The existing 138 examples have not all been independently verified against")
print("  authoritative public references or bank-approved procedures.")
print("- The 24 new pilot examples were selected by an initial review, but some are caveated.")
print("- Do not proceed unless you have reviewed ALL 162 examples and accept that public guidance is not a substitute for bank SOPs.")
print()
confirmation = input(
    "Have you reviewed and approved ALL 162 training examples? Type YES to continue: "
).strip()

if confirmation != "YES":
    print("Training cancelled. No model was loaded and no adapter was changed.")
    sys.exit(0)

# Load tokenizer and dataset only after pre-flight confirmation.
print("\nLoading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

dataset = load_dataset("json", data_files=TRAIN_FILE, split="train")
print(f"V5 training examples: {len(dataset)}")

def format_example(example):
    messages = [
        {
            "role": "system",
            "content": (
                "You are a banking operations assistant. "
                "Provide accurate, practical and structured guidance for banking "
                "operations teams. Distinguish general guidance from rules that "
                "depend on the payment system, jurisdiction, or bank policy. "
                "Do not invent bank-specific procedures; state when an approved "
                "procedure or escalation is required."
            ),
        },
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

dataset = dataset.map(format_example, remove_columns=dataset.column_names)
print("Dataset formatting completed.")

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
)
model.config.use_cache = False
print("Model dtype:", model.dtype)

lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    bias="none",
    task_type="CAUSAL_LM",
)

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

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    processing_class=tokenizer,
    peft_config=lora_config,
)

print("\nTrainable parameters:")
trainer.model.print_trainable_parameters()

print("\n" + "=" * 68)
print("STARTING BANKING QLoRA V5 TRAINING")
print("=" * 68)
trainer.train()

print("\nSaving V5 adapter...")
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("\n" + "=" * 68)
print("BANKING QLoRA V5 TRAINING COMPLETE")
print(f"Adapter saved to: {OUTPUT_DIR}")
print("=" * 68)
