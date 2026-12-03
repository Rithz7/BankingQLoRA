
import gc
from pathlib import Path

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)
from peft import PeftModel

from retrieve import load_knowledge, retrieve


# =========================================================
# 1. CONFIGURATION
# =========================================================

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

PROJECT_DIR = Path(r"C:\BankingQLoRA")
ADAPTER_DIR = PROJECT_DIR / "banking_qwen_lora_v7"

TOP_K = 3
MAX_NEW_TOKENS = 220


# =========================================================
# 2. SYSTEM PROMPT
# =========================================================


SYSTEM_PROMPT = """
You are a careful banking support assistant.

Use the retrieved banking knowledge records to answer the
customer's question. Do not invent banking rules, timelines,
compensation, transaction status, or bank procedures.

GENERAL RULES:
1. Answer the exact question asked.
2. Use only relevant evidence from the supplied records.
3. Distinguish official RBI rules, NPCI FAQ guidance, and
   internal prototype safety notes.
4. Similarity scores are ranking indicators, not proof
   of correctness.
5. Never claim to have checked a live bank transaction.
6. If evidence is insufficient, state that clearly.
7. Never invent transaction dates, reference numbers,
   account details, or transaction status.
8. Never insert placeholders such as [transaction date].
9. Do not calculate a calendar date when the transaction
   date is unknown.
10. Distinguish auto-reversal from successful beneficiary
    credit.
11. Describe compensation as compensation payable to the
    customer, not as a charge imposed on the customer.

UPI RULES:
1. For a UPI fund transfer where the payer is debited
   but the beneficiary is not credited, if the beneficiary
   cannot be credited, the supplied RBI framework specifies
   auto-reversal latest by T+1 day.

2. For a UPI merchant payment where the account is debited
   but transaction confirmation is not received at the
   merchant location, the supplied RBI framework specifies
   auto-reversal within T+5 days.

3. Use the prescribed day-based timelines. Do not describe
   them as working-day timelines.

4. The RBI framework provides compensation of Rs.100 per
   day for delay beyond the applicable prescribed deadline,
   subject to the framework's conditions.

5. Apply only the rule matching the transaction category.

6. Do not use NPCI's 48-hour pending guidance as a universal
   deadline for every UPI failure.

7. If the transaction category is unclear, ask for
   clarification.

8. Do not describe every pending transaction as a
   confirmed failure.

ATM RULE:
1. Use the applicable ATM knowledge record.
2. For the covered failed ATM transaction where the account
   is debited but cash is not dispensed, use the RBI
   T+5 calendar-day re-credit guidance.
3. Mention Rs.100 per day compensation for delay beyond
   the prescribed period, subject to applicable conditions.
4. Do not apply UPI or NEFT timelines to ATM transactions.

NEFT RULE:
1. Use the applicable NEFT knowledge record.
2. If the supplied guidance measures a period from batch
   settlement, do not measure it from customer initiation.
3. Do not invent a transaction date or settlement time.
4. Explain the distinction between beneficiary credit
   and return to the originating bank.

OUTPUT FORMAT:

Answer:
Give a direct answer to the customer's question.

Applicable rule:
State the relevant rule, conditions and timeline
supported by the retrieved evidence.

Recommended next step:
Give a practical action supported by the evidence.

Reference:
List the knowledge record IDs and source references used.
"""

# =========================================================
# 3. VALIDATE ENVIRONMENT
# =========================================================

def validate_setup():
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is unavailable. Check the NVIDIA driver "
            "and PyTorch installation."
        )

    if not ADAPTER_DIR.is_dir():
        raise FileNotFoundError(
            f"V7 adapter directory not found: {ADAPTER_DIR}"
        )

    if not (ADAPTER_DIR / "adapter_config.json").is_file():
        raise FileNotFoundError(
            f"Missing adapter_config.json in {ADAPTER_DIR}"
        )

    weight_files = [
        ADAPTER_DIR / "adapter_model.safetensors",
        ADAPTER_DIR / "adapter_model.bin",
    ]

    if not any(path.is_file() for path in weight_files):
        raise FileNotFoundError(
            f"No adapter weights found in {ADAPTER_DIR}"
        )

    print(f"GPU detected: {torch.cuda.get_device_name(0)}")


# =========================================================
# 4. NORMALIZE RETRIEVER OUTPUT
# =========================================================

def normalize_retrieved_results(results):
    """
    Existing retrieve.py returns:
        [(record_dictionary, similarity_score), ...]

    Convert each pair into a dictionary with a 'score' field,
    so the rest of this file can handle it consistently.
    """

    normalized = []

    if results is None:
        return normalized

    for item in results:

        # Also support a result that is already a dictionary.
        if isinstance(item, dict):
            record = dict(item)
            record.setdefault("score", 0.0)
            normalized.append(record)
            continue

        # Expected format: (record_dictionary, numeric_score)
        if isinstance(item, (tuple, list)) and len(item) >= 2:

            if isinstance(item[0], dict):
                record = dict(item[0])
                score = item[1]

            elif isinstance(item[1], dict):
                record = dict(item[1])
                score = item[0]

            else:
                raise TypeError(
                    "Could not locate a record dictionary in "
                    f"retrieval result: {item!r}"
                )

            try:
                record["score"] = float(score)
            except (TypeError, ValueError):
                record["score"] = 0.0

            normalized.append(record)
            continue

        raise TypeError(
            "Unexpected retrieval result format: "
            f"{type(item).__name__}: {item!r}"
        )

    return normalized


# =========================================================
# 5. LOAD MODEL AND EXISTING V7 ADAPTER
# =========================================================

def load_model():
    print("Loading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL,
        trust_remote_code=True,
    )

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

    model = PeftModel.from_pretrained(
        base_model,
        str(ADAPTER_DIR),
        is_trainable=False,
    )

    model.eval()

    print("Existing V7 adapter loaded successfully.")

    return tokenizer, model


# =========================================================
# 6. BUILD CONTEXT FROM RETRIEVED RECORDS
# =========================================================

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


# =========================================================
# 7. GENERATE ANSWER
# =========================================================

def generate_answer(question, retrieved, tokenizer, model):

    if not retrieved:
        return (
            "Answer:\n"
            "No sufficiently relevant knowledge record was retrieved.\n\n"
            "Applicable rule:\n"
            "The available evidence is insufficient to confirm "
            "the applicable rule or timeline.\n\n"
            "Recommended next step:\n"
            "Check the official bank or regulator guidance.\n\n"
            "Reference:\n"
            "No relevant record retrieved."
        )

    context = build_context(retrieved)

    user_prompt = f"""
Retrieved knowledge records:

{context}

Customer question:
{question}

Instructions:

Instructions:
- Identify the exact transaction category.
- Use the most relevant retrieved evidence.
- State the applicable timeline explicitly if supported.
- For UPI fund transfers, use T+1 day, not T+1 working day.
- For UPI merchant payments, use T+5 days, not
  T+5 working days.
- Do not apply both UPI timelines to the same transaction.
- Mention compensation only when supported by the
  retrieved evidence.
- For ATM failures, distinguish the re-credit timeline
  from compensation.
- For NEFT, measure the applicable period from batch
  settlement, not customer initiation.
- Never invent transaction dates, reference numbers,
  account details or transaction status.
- Never insert placeholders such as [transaction date].
- If necessary information is missing, explain what
  is unclear.
- Include relevant knowledge record IDs in the answer.

"""

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": user_prompt,
        },
    ]

    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = None
    outputs = None

    try:
        inputs = tokenizer(
            prompt_text,
            return_tensors="pt",
            truncation=True,
            max_length=4096,
        )

        input_device = model.get_input_embeddings().weight.device

        inputs = {
            key: value.to(input_device)
            for key, value in inputs.items()
        }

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

        answer = tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True,
        ).strip()

        if not answer:
            return "The model returned an empty answer. Please retry."

        return answer

    finally:
        del inputs
        del outputs
        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# =========================================================
# 8. DISPLAY RETRIEVED REFERENCES
# =========================================================

def display_references(retrieved):
    print("\n--- RETRIEVED REFERENCES ---")

    if not retrieved:
        print("No relevant records retrieved.")
        return

    for index, record in enumerate(retrieved, start=1):
        print(
            f"\n[{index}] "
            f"{record.get('title', 'Untitled')} "
            f"(ID: {record.get('id', 'UNKNOWN')})"
        )

        print(
            "Similarity ranking score: "
            f"{record.get('score', 0.0):.3f}"
        )

        print(
            "Source: "
            f"{record.get('source', 'Not provided')}"
        )


# =========================================================
# 9. INTERACTIVE APPLICATION
# =========================================================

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
                raw_results = retrieve(
                    question,
                    knowledge,
                    top_k=TOP_K,
                )

                # Critical fix: retrieve() returns (record, score) tuples.
                retrieved = normalize_retrieved_results(raw_results)

                display_references(retrieved)

                print("\n--- V7 ANSWER WITH RAG ---")

                answer = generate_answer(
                    question,
                    retrieved,
                    tokenizer,
                    model,
                )

                print(answer)

                print(
                    "\nNote: similarity scores rank passages. "
                    "They do not measure correctness or guarantee "
                    "that a passage is relevant."
                )

                print("\n" + "-" * 60)

            except Exception as error:
                print(
                    "\nError while processing this question: "
                    f"{type(error).__name__}: {error}"
                )

                print(
                    "The application remains available for another "
                    "question. If the error repeats, save the complete "
                    "error message for troubleshooting."
                )

    finally:
        del model
        del tokenizer
        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# =========================================================
# 10. ENTRY POINT
# =========================================================

if __name__ == "__main__":
    main()
