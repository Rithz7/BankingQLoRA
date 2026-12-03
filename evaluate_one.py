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
            pad_token_id=tokenizer.eos_token_id,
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
