import torch

from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
)

from peft import (
    LoraConfig,
    prepare_model_for_kbit_training,
)

from trl import SFTTrainer, SFTConfig


# ============================================================
# Configuration
# ============================================================

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

DATASET_FILE = "banking_train.jsonl"

OUTPUT_DIR = "./banking_qwen_lora"

MAX_SEQ_LENGTH = 256


# ============================================================
# GPU information
# ============================================================

print("=" * 60)
print("BANKING QLoRA TRAINING")
print("=" * 60)

print("GPU:", torch.cuda.get_device_name(0))
print(
    "Total VRAM:",
    round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2),
    "GB"
)


# ============================================================
# Load tokenizer
# ============================================================

print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True,
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token


# ============================================================
# 4-bit quantization
# ============================================================

print("Configuring 4-bit quantization...")

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

# ============================================================
# Load model
# ============================================================

print("Loading Qwen model...")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.float16,
    trust_remote_code=True,
)
print("Model dtype:", model.dtype)
model.config.use_cache = False

# Prepare quantized model for LoRA training
model = prepare_model_for_kbit_training(model)


# ============================================================
# LoRA configuration
# ============================================================

print("Configuring LoRA...")

lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,

    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
    ],

    bias="none",
    task_type="CAUSAL_LM",
)


# ============================================================
# Load dataset
# ============================================================

print("Loading banking dataset...")

dataset = load_dataset(
    "json",
    data_files=DATASET_FILE,
    split="train",
)

print("Training examples:", len(dataset))


# ============================================================
# Convert examples into Qwen chat format
# ============================================================

def format_example(example):

    messages = [
        {
            "role": "user",
            "content": example["instruction"],
        },
        {
            "role": "assistant",
            "content": example["response"],
        },
    ]

    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )


# ============================================================
# Training arguments
# ============================================================

training_args = SFTConfig(
    output_dir=OUTPUT_DIR,

    num_train_epochs=3,

    per_device_train_batch_size=1,

    gradient_accumulation_steps=8,

    learning_rate=2e-4,

    logging_steps=1,

    save_strategy="steps",
    save_steps=20,

    fp16=False,
    bf16=False,

    gradient_checkpointing=True,

    optim="paged_adamw_8bit",

    report_to="none",

    remove_unused_columns=False,

    max_length=MAX_SEQ_LENGTH,
)
# ============================================================
# Trainer
# ============================================================

trainer = SFTTrainer(
    model=model,

    args=training_args,

    train_dataset=dataset,

    peft_config=lora_config,

    processing_class=tokenizer,

    formatting_func=format_example,
)
# ============================================================
# Train
# ============================================================

print("\nStarting QLoRA training...")
print("=" * 60)

print("Trainable parameters:")

trainable = 0
total = 0

for name, param in model.named_parameters():
    total += param.numel()

    if param.requires_grad:
        trainable += param.numel()

print("Trainable:", trainable)
print("Total:", total)
print(
    "Trainable %:",
    100 * trainable / total
)

trainer.train()


# ============================================================
# Save adapter
# ============================================================

print("\nSaving LoRA adapter...")

trainer.save_model(OUTPUT_DIR)

tokenizer.save_pretrained(OUTPUT_DIR)


# ============================================================
# Final GPU memory
# ============================================================

print("\nTraining complete!")

print(
    "Peak GPU memory:",
    round(
        torch.cuda.max_memory_allocated() / 1024**3,
        2
    ),
    "GB"
)

print("Adapter saved to:", OUTPUT_DIR)