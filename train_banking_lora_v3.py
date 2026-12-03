import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig

# V3 uses a separate dataset and output folder. V2 remains untouched.
BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
TRAIN_FILE = "banking_v3_train_candidate_135.jsonl"
OUTPUT_DIR = "./banking_qwen_lora_v3"

# Load tokenizer and data
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

dataset = load_dataset("json", data_files=TRAIN_FILE, split="train")
print(f"V3 training examples: {len(dataset)}")
if len(dataset) != 135:
    raise ValueError(f"Expected 135 V3 examples, found {len(dataset)}. Check {TRAIN_FILE}.")

def format_example(example):
    messages = [
        {
            "role": "system",
            "content": "You are a banking operations assistant. Provide accurate, practical and structured guidance for banking operations teams.",
        },
        {"role": "user", "content": example["question"]},
        {"role": "assistant", "content": example["answer"]},
    ]
    return {
        "text": tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
    }

dataset = dataset.map(format_example, remove_columns=dataset.column_names)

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
trainer.model.print_trainable_parameters()
trainer.train()
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"V3 adapter saved to: {OUTPUT_DIR}")
