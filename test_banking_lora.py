import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER = "./banking_qwen_lora"

# ---------------------------------------------------------
# 1. 4-bit configuration
# ---------------------------------------------------------
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

# ---------------------------------------------------------
# 2. Tokenizer
# ---------------------------------------------------------
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

# ---------------------------------------------------------
# 3. Load BASE MODEL independently
# ---------------------------------------------------------
print("\nLoading BASE model...")

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=bnb_config,
    device_map="auto",
)

base_model.eval()

print("Base model loaded.")

# ---------------------------------------------------------
# 4. Load a SECOND copy for LoRA
# ---------------------------------------------------------
print("\nLoading model for Banking QLoRA...")

lora_base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=bnb_config,
    device_map="auto",
)

lora_base_model.eval()

# ---------------------------------------------------------
# 5. Attach LoRA adapter
# ---------------------------------------------------------
print("Loading Banking QLoRA adapter...")

lora_model = PeftModel.from_pretrained(
    lora_base_model,
    ADAPTER,
)

lora_model.eval()

print("QLoRA adapter loaded successfully!")


# ---------------------------------------------------------
# 6. Generation function
# ---------------------------------------------------------
def generate(model, question):

    messages = [
        {
            "role": "system",
            "content": (
                "You are a banking operations assistant. "
                "Provide practical and accurate guidance for "
                "banking operations teams."
            ),
        },
        {
            "role": "user",
            "content": question,
        },
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        return_tensors="pt",
        add_generation_prompt=True,
    )

    # Move input tensors to the model device
    inputs = {
        key: value.to(model.device)
        for key, value in inputs.items()
    }

    input_length = inputs["input_ids"].shape[-1]

    with torch.no_grad():

        outputs = model.generate(
            **inputs,
            max_new_tokens=120,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    response = tokenizer.decode(
        outputs[0][input_length:],
        skip_special_tokens=True,
    )

    return response.strip()


# ---------------------------------------------------------
# 7. Test questions
# ---------------------------------------------------------

questions = [

    "What is RTGS in banking?",

    "What should an operations team do when an ATM transaction "
    "times out after the customer's account has been debited?",

    "What is idempotency in payment processing?",

    "What is ISO 8583 used for?",

    "A payment has timed out but the customer says the money was "
    "deducted. What should the operations team check?",
]


# ---------------------------------------------------------
# 8. Compare Base vs QLoRA
# ---------------------------------------------------------

for i, question in enumerate(questions, 1):

    print("\n" + "=" * 80)
    print(f"QUESTION {i}")
    print("=" * 80)

    print(f"\n{question}")

    print("\n--- BASE MODEL ---")

    base_answer = generate(
        base_model,
        question,
    )

    print(base_answer)

    print("\n--- BANKING QLoRA ---")

    lora_answer = generate(
        lora_model,
        question,
    )

    print(lora_answer)