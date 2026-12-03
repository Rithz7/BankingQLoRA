import gc
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

from retrieve import load_knowledge, retrieve

# 1. CONFIGURATION
BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
PROJECT_DIR = Path(r"C:\BankingQLoRA")
ADAPTER_DIR = PROJECT_DIR / "banking_qwen_lora_v7"
TOP_K = 3
MAX_NEW_TOKENS = 260

# 2. SYSTEM PROMPT
SYSTEM_PROMPT = """
You are a careful banking support assistant. Use retrieved banking
knowledge records as evidence. Never invent banking rules, timelines,
compensation, transaction status, dates, reference numbers, or procedures.
Do not claim to have checked live bank records or that a refund,
reversal, or compensation has actually been processed. Do not describe
a knowledge-record ID as a transaction reference number.

GENERAL RULES:
- Answer the exact question asked.
- Distinguish official RBI rules, NPCI FAQ guidance, and internal notes.
- Similarity scores rank passages; they do not prove correctness.
- If evidence is insufficient, say so.

MANDATORY UPI RULES:
- First identify whether the case is a UPI fund transfer or merchant payment.
- UPI FUND TRANSFER: If the payer is debited but the beneficiary is not
  credited, and the beneficiary cannot be credited, the supplied RBI
  record specifies auto-reversal latest by T+1 day.
- UPI MERCHANT PAYMENT: If the account is debited but transaction
  confirmation is not received at the merchant location, the supplied
  RBI record specifies auto-reversal within T+5 days.
- Do not change these timelines to working days.
- The supplied RBI record specifies compensation of Rs.100 per day
  for delay beyond the applicable T+1 or T+5 deadline, subject to the
  conditions of the RBI framework.
- Always mention this compensation rule when explaining either UPI
  timeline. Never say that no compensation is provided or that
  compensation is not due until reversal is completed.
- Do not claim compensation has actually been credited. State only
  that it is payable for qualifying delays, subject to RBI conditions.
- Distinguish auto-reversal to the payer from successful credit to
  the beneficiary.
- Do not apply both deadlines to the same transaction.
- Do not use NPCI's 48-hour pending guidance as a universal deadline.
- These are outer limits under the supplied framework; do not imply
  every transaction will take the full period.
- If the transaction category is unclear, ask for clarification.

ATM RULE:
Use the applicable ATM record, not UPI or NEFT timelines. The supplied
ATM record specifies re-credit within T+5 calendar days and Rs.100 per
day compensation beyond that period, subject to applicable conditions.
Do not claim a particular refund or compensation has been processed.

NEFT RULE:
Use the applicable NEFT record. If a period is measured from batch
settlement, do not measure it from customer initiation. Do not describe
penal interest as a customer fee or invent transaction status.

OUTPUT FORMAT:
Answer: Give a direct answer.
Applicable rule: State the relevant rule, conditions, timeline, and
compensation rule when supported by retrieved evidence.
Recommended next step: Give a practical action supported by evidence.
Reference: List the knowledge record IDs used.
"""

# 3. VALIDATE ENVIRONMENT
def validate_setup():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is unavailable. Check the NVIDIA driver and PyTorch installation.")
    if not ADAPTER_DIR.is_dir():
        raise FileNotFoundError(f"V7 adapter directory not found: {ADAPTER_DIR}")
    if not (ADAPTER_DIR / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Missing adapter_config.json in {ADAPTER_DIR}")
    weight_files = [ADAPTER_DIR / "adapter_model.safetensors", ADAPTER_DIR / "adapter_model.bin"]
    if not any(path.is_file() for path in weight_files):
        raise FileNotFoundError(f"No adapter weights found in {ADAPTER_DIR}")
    print(f"GPU detected: {torch.cuda.get_device_name(0)}")

# 4. NORMALIZE RETRIEVER OUTPUT
def normalize_retrieved_results(results):
    normalized = []
    if results is None:
        return normalized
    for item in results:
        if isinstance(item, dict):
            record = dict(item)
            record.setdefault("score", 0.0)
            normalized.append(record)
            continue
        if isinstance(item, (tuple, list)) and len(item) >= 2:
            if isinstance(item[0], dict):
                record, score = dict(item[0]), item[1]
            elif isinstance(item[1], dict):
                record, score = dict(item[1]), item[0]
            else:
                raise TypeError(f"Could not locate a record dictionary in retrieval result: {item!r}")
            try:
                record["score"] = float(score)
            except (TypeError, ValueError):
                record["score"] = 0.0
            normalized.append(record)
            continue
        raise TypeError(f"Unexpected retrieval result format: {type(item).__name__}: {item!r}")
    return normalized

# 5. LOAD MODEL AND EXISTING V7 ADAPTER
def load_model():
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print("Loading Qwen base model in 4-bit...")
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=quantization_config,
        device_map="auto",
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    print("Loading existing V7 adapter...")
    model = PeftModel.from_pretrained(base_model, str(ADAPTER_DIR), is_trainable=False)
    model.eval()
    print("Existing V7 adapter loaded successfully.")
    return tokenizer, model

# 6. BUILD CONTEXT
def build_context(retrieved):
    sections = []
    for index, record in enumerate(retrieved, start=1):
        sections.append(
            f"[Retrieved reference {index}]\n"
            f"ID: {record.get('id', 'UNKNOWN')}\n"
            f"Title: {record.get('title', 'Untitled')}\n"
            f"Evidence: {record.get('text', '')}\n"
            f"Source: {record.get('source', 'Not provided')}"
        )
    return "\n\n".join(sections)

# 7. GENERATE ANSWER
def generate_answer(question, retrieved, tokenizer, model):
    if not retrieved:
        return (
            "Answer:\nNo sufficiently relevant knowledge record was retrieved.\n\n"
            "Applicable rule:\nThe available evidence is insufficient to confirm the applicable rule or timeline.\n\n"
            "Recommended next step:\nCheck the official bank or regulator guidance.\n\n"
            "Reference:\nNo relevant record retrieved."
        )
    context = build_context(retrieved)
    user_prompt = f"""
Retrieved banking knowledge records (use these as the evidence):

{context}

Customer question:
{question}

Instructions:
- Identify the exact transaction category before selecting a rule.
- Do not contradict an explicit rule in the retrieved RBI record.
- For a UPI fund transfer, state T+1 day, not T+1 working day.
- For a UPI merchant payment, state T+5 days, not T+5 working days.
- For either UPI case, include Rs.100 per day compensation for
  qualifying delay beyond the applicable deadline, subject to RBI
  framework conditions.
- Never state that no compensation is provided or that compensation
  is not due until reversal is completed.
- Do not claim compensation has actually been credited.
- Do not present both deadlines as applying to the same case.
- Distinguish auto-reversal to the payer from credit to the beneficiary.
- Do not treat NPCI's 48-hour FAQ guidance as a universal rule.
- Do not invent a transaction date, reference number, or live status.
- If details are insufficient, explain what is unclear.
- Include relevant knowledge record IDs in the reference section.

Check that the timeline and compensation statement match the retrieved
RBI evidence before writing the answer.
"""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = None
    outputs = None
    try:
        inputs = tokenizer(prompt_text, return_tensors="pt", truncation=True, max_length=4096)
        input_device = model.get_input_embeddings().weight.device
        inputs = {key: value.to(input_device) for key, value in inputs.items()}
        input_length = inputs["input_ids"].shape[1]
        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                repetition_penalty=1.08,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True,
            )
        generated_tokens = outputs[0][input_length:]
        answer = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
        return answer if answer else "The model returned an empty answer. Please retry."
    finally:
        del inputs
        del outputs
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

# 8. DISPLAY REFERENCES
def display_references(retrieved):
    print("\n--- RETRIEVED REFERENCES ---")
    if not retrieved:
        print("No relevant records retrieved.")
        return
    for index, record in enumerate(retrieved, start=1):
        print(f"\n[{index}] {record.get('title', 'Untitled')} (ID: {record.get('id', 'UNKNOWN')})")
        print(f"Similarity ranking score: {record.get('score', 0.0):.3f}")
        print(f"Source: {record.get('source', 'Not provided')}")

# 9. INTERACTIVE APPLICATION
def main():
    validate_setup()
    print("Loading banking knowledge base...")
    knowledge = load_knowledge()
    print(f"Loaded {len(knowledge)} banking knowledge records.")
    tokenizer, model = load_model()
    print("\nV7 + RAG is ready.")
    print("Enter a banking question, or type q to quit.")
    try:
        while True:
            try:
                question = input("\nBanking question: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nExiting.")
                break
            if question.lower() in {"q", "quit", "exit"}:
                print("Exiting.")
                break
            if not question:
                print("Please enter a banking question.")
                continue
            try:
                raw_results = retrieve(question, knowledge, top_k=TOP_K)
                retrieved = normalize_retrieved_results(raw_results)
                display_references(retrieved)
                print("\n--- V7 ANSWER WITH RAG ---")
                answer = generate_answer(question, retrieved, tokenizer, model)
                print(answer)
                print(
                    "\nNote: similarity scores rank passages. They do not measure correctness "
                    "or guarantee that a passage is relevant."
                )
                print("\n" + "-" * 60)
            except Exception as error:
                print(f"\nError while processing this question: {type(error).__name__}: {error}")
                print(
                    "The application remains available for another question. "
                    "If the error repeats, save the complete error message for troubleshooting."
                )
    finally:
        del model
        del tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

# 10. ENTRY POINT
if __name__ == "__main__":
    main()
