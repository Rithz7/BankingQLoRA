import sys
import gc
from pathlib import Path

import torch

from langchain_core.runnables import (
    RunnableLambda,
    RunnablePassthrough,
)

# =========================================================
# 1. PROJECT PATHS AND EXISTING APPLICATION IMPORT
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAG_DIR = PROJECT_ROOT / "rag"

# Preserve the existing import used by answer_with_rag.py.
if str(RAG_DIR) not in sys.path:
    sys.path.insert(0, str(RAG_DIR))

import answer_with_rag as rag_app


# =========================================================
# 2. RECORD HELPERS
# =========================================================

def unwrap_record(item):
    """
    Extract a knowledge record from common retriever result
    formats such as (record, score) or a record dictionary.
    """

    if isinstance(item, tuple) and item:
        return item[0]

    if isinstance(item, dict):
        # Some retrievers wrap the source record.
        for key in ("record", "document", "metadata"):
            value = item.get(key)
            if isinstance(value, dict) and any(
                k in value for k in ("id", "record_id", "knowledge_id")
            ):
                return value

    return item


def get_record_id(item):
    """
    Read the record ID from a dictionary or a wrapped record.
    """

    record = unwrap_record(item)

    if not isinstance(record, dict):
        return None

    for key in ("id", "record_id", "knowledge_id", "faq_id"):
        value = record.get(key)
        if value is not None:
            return str(value)

    metadata = record.get("metadata")
    if isinstance(metadata, dict):
        for key in ("id", "record_id", "knowledge_id", "faq_id"):
            value = metadata.get(key)
            if value is not None:
                return str(value)

    return None


def find_knowledge_record(knowledge, target_id):
    """
    Find one exact record in the full knowledge base.
    """

    for item in knowledge:
        if get_record_id(item) == target_id:
            return unwrap_record(item)

    return None


def contains_record(retrieved, target_id):
    return any(
        get_record_id(item) == target_id
        for item in (retrieved or [])
    )


# =========================================================
# 3. TRANSACTION CATEGORY CLASSIFICATION
# =========================================================

def classify_transaction_category(question):
    """
    Identify a clearly stated transaction category.

    Returns:
        atm
        merchant
        fund_transfer
        None
    """

    q = str(question).lower()

    # ATM takes precedence so an ATM withdrawal cannot be
    # misclassified as a UPI fund transfer.
    atm_terms = (
        "atm",
        "cash not dispensed",
        "cash was not dispensed",
        "cash not received",
        "cash was not received",
        "cash withdrawal",
        "cash dispense",
        "cash dispensed",
        "atm failure",
        "failed atm",
    )

    if any(term in q for term in atm_terms):
        return "atm"

    merchant_terms = (
        "merchant",
        "merchant payment",
        "merchant location",
        "merchant did not receive",
        "merchant confirmation",
        "shop payment",
        "qr payment",
        "pos payment",
    )

    if any(term in q for term in merchant_terms):
        return "merchant"

    fund_transfer_terms = (
        "fund transfer",
        "upi transfer",
        "beneficiary",
        "person to person",
        "person-to-person",
        "p2p",
        "account to account",
        "account-to-account",
    )

    if any(term in q for term in fund_transfer_terms):
        return "fund_transfer"

    return None


# =========================================================
# 4. CATEGORY-SPECIFIC KNOWLEDGE RETRIEVAL
# =========================================================

CATEGORY_RECORD_IDS = {
    "atm": "ATM-01",
    "merchant": "UPI-RBI-01",
    "fund_transfer": "UPI-RBI-01",
}


def retrieve_banking_documents(inputs):
    """
    Run the existing TF-IDF retriever through LangChain.

    For clearly classified ATM/UPI policy requests, ensure the
    corresponding exact policy record is included even if it
    falls outside the retriever's normal top-k results.
    """

    question = inputs["question"]
    knowledge = inputs["knowledge"]

    raw_results = rag_app.retrieve(
        question,
        knowledge,
        top_k=rag_app.TOP_K
    )

    retrieved = rag_app.normalize_retrieved_results(
        raw_results
    )

    category = classify_transaction_category(question)
    required_id = CATEGORY_RECORD_IDS.get(category)

    if required_id and not contains_record(retrieved, required_id):
        exact_record = find_knowledge_record(knowledge, required_id)

        if exact_record is not None:
            # Append the plain record dictionary. The existing
            # display_references() function expects dictionaries
            # and calls record.get(...), not tuple entries.
            retrieved.append(exact_record)

    return retrieved


# =========================================================
# 5. DETERMINISTIC POLICY ANSWERS
# =========================================================

def build_policy_answer(category):
    """
    Concise policy answers grounded in the corresponding
    knowledge-base records.
    """

    if category == "atm":
        return (
            "Applicable rule: Failed ATM Transaction.\n\n"
            "When a customer's account is debited but cash is "
            "not dispensed by the ATM, the amount should be "
            "re-credited to the customer's account within "
            "T+5 calendar days.\n\n"
            "If the amount is not re-credited within this "
            "five-calendar-day period, compensation of "
            "Rs.100 per day applies for the delay, in accordance "
            "with the applicable RBI guidelines.\n\n"
            "This is a failed ATM cash-withdrawal case. "
            "The UPI T+1 fund-transfer rule and UPI T+5 "
            "merchant-payment rule do not apply."
        )

    if category == "merchant":
        return (
            "Applicable rule: UPI Merchant Payment.\n\n"
            "When the payer's account is debited but the "
            "transaction confirmation is not received at the "
            "merchant location, the transaction falls under "
            "the UPI merchant-payment category. The auto-reversal "
            "is required within T+5 days, where T is the "
            "transaction date.\n\n"
            "If the reversal is delayed beyond the applicable "
            "T+5 deadline, compensation of Rs.100 per day applies, "
            "subject to the conditions of the RBI framework. "
            "The reversal should be processed without waiting "
            "for a customer complaint or claim.\n\n"
            "This is the merchant-payment rule; the T+1 fund-transfer "
            "rule does not apply to this case."
        )

    if category == "fund_transfer":
        return (
            "Applicable rule: UPI Fund Transfer.\n\n"
            "When the payer's account is debited but the "
            "beneficiary's account is not credited, and the "
            "beneficiary cannot be credited, the auto-reversal "
            "is required latest by T+1 day, where T is the "
            "transaction date.\n\n"
            "If the reversal is delayed beyond the applicable "
            "T+1 deadline, compensation of Rs.100 per day applies, "
            "subject to the conditions of the RBI framework. "
            "The reversal should be processed without waiting "
            "for a customer complaint or claim.\n\n"
            "This is the fund-transfer rule; the T+5 merchant-payment "
            "rule does not apply to this case."
        )

    return None


# =========================================================
# 6. LANGCHAIN ANSWER GENERATION FUNCTION
# =========================================================

def generate_banking_answer(inputs):
    """
    Use deterministic policy answers for explicitly classified
    ATM/UPI cases when the exact supporting record is present.

    Use the existing QLoRA V7 model for all other questions.
    If a required policy record is missing, do not let the model
    guess a different transaction category.
    """

    question = inputs["question"]
    retrieved = inputs["retrieved"]

    tokenizer = inputs["tokenizer"]
    model = inputs["model"]

    category = classify_transaction_category(question)
    required_id = CATEGORY_RECORD_IDS.get(category)

    if category is not None and required_id is not None:

        if contains_record(retrieved, required_id):
            answer = build_policy_answer(category)
        else:
            answer = (
                "I could not locate the required supporting "
                f"knowledge-base record ({required_id}) for this "
                "transaction category. No policy timeline or "
                "compensation answer has been generated. Please "
                "check the knowledge base or refer the case for "
                "manual policy verification."
            )

    else:
        # Preserve QLoRA V7 generation for other banking questions.
        answer = rag_app.generate_answer(
            question,
            retrieved,
            tokenizer,
            model
        )

    return {
        "question": question,
        "retrieved": retrieved,
        "answer": answer
    }


# =========================================================
# 7. BUILD LANGCHAIN PIPELINE
# =========================================================

def build_banking_chain(knowledge, tokenizer, model):

    retrieval_runnable = RunnableLambda(
        lambda inputs: retrieve_banking_documents(
            {
                "question": inputs["question"],
                "knowledge": knowledge
            }
        )
    )

    generation_runnable = RunnableLambda(
        lambda inputs: generate_banking_answer(
            {
                **inputs,
                "tokenizer": tokenizer,
                "model": model
            }
        )
    )

    chain = (
        RunnablePassthrough.assign(
            retrieved=retrieval_runnable
        )
        | generation_runnable
    )

    return chain


# =========================================================
# 8. MAIN APPLICATION
# =========================================================

def main():

    tokenizer = None
    model = None

    try:

        print("\n========================================")
        print("       BANKING OPERATIONS COPILOT")
        print("       LangChain + QLoRA V7 + RAG")
        print("========================================")

        rag_app.validate_setup()

        print("\nLoading banking knowledge base...")
        knowledge = rag_app.load_knowledge()

        print(
            f"Loaded {len(knowledge)} banking knowledge records."
        )

        # Confirm that the exact policy records needed by the
        # deterministic guards are available in the knowledge base.
        for record_id in ("ATM-01", "UPI-RBI-01"):
            found = find_knowledge_record(knowledge, record_id)
            print(
                f"{record_id}: "
                f"{'available' if found is not None else 'NOT FOUND'}"
            )

        print("\nLoading existing QLoRA V7 model...")
        tokenizer, model = rag_app.load_model()

        print("\nModel loaded successfully.")

        banking_chain = build_banking_chain(
            knowledge,
            tokenizer,
            model
        )

        print("\nLangChain pipeline initialized.")
        print("\nBanking Copilot is ready!")
        print("Type 'exit' to quit.")

        while True:

            try:
                question = input(
                    "\nEnter banking question: "
                ).strip()

            except (EOFError, KeyboardInterrupt):
                print("\nExiting application.")
                break

            if question.lower() in {"exit", "quit", "q"}:
                print("Exiting Banking Copilot.")
                break

            if not question:
                print("Please enter a question.")
                continue

            try:
                result = banking_chain.invoke(
                    {"question": question}
                )

                print("\n--- RETRIEVED REFERENCES ---")
                rag_app.display_references(result["retrieved"])

                print("\n--- BANKING COPILOT ANSWER ---")
                print(result["answer"])

                print("\n" + "=" * 60)

            except Exception as error:
                print(
                    "\nQuestion processing error:",
                    type(error).__name__,
                    str(error)
                )
                print("You can try another question.")

    finally:

        if model is not None:
            del model

        if tokenizer is not None:
            del tokenizer

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print("\nModel resources released.")


if __name__ == "__main__":
    main()
