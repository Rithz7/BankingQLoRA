import json
import sys
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parent
KB_PATH = ROOT / "knowledge_base" / "banking_faqs.json"

TOPIC_RECORDS = {
    "neft": {"NEFT-01", "SAFE-01"},
    "upi": {"UPI-01", "UPI-02", "UPI-RBI-01", "SAFE-01"},
    "atm": {"ATM-01", "SAFE-01"},
}

def load_knowledge():
    with KB_PATH.open("r", encoding="utf-8-sig") as f:
        records = json.load(f)

    if not records:
        raise ValueError(f"No knowledge records found in {KB_PATH}")

    for record in records:
        for field in ("id", "title", "text", "source"):
            if not record.get(field):
                raise ValueError(f"Record is missing {field}: {record}")

    return records

def detect_topic(question):
    q = question.lower()

    if "neft" in q:
        return "neft"
    if "upi" in q or "unified payments interface" in q:
        return "upi"
    if "atm" in q or "cash withdrawal" in q:
        return "atm"

    return None

def retrieve(question, records, top_k=3):
    documents = [f"{r['title']} {r['text']}" for r in records]

    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        sublinear_tf=True
    )
    matrix = vectorizer.fit_transform(documents)
    query_vector = vectorizer.transform([question])
    scores = cosine_similarity(query_vector, matrix).ravel()

    topic = detect_topic(question)

    if topic:
        allowed_ids = TOPIC_RECORDS[topic]
        candidates = [
            i for i, record in enumerate(records)
            if record["id"] in allowed_ids
        ]
    else:
        candidates = list(range(len(records)))

    ranked = sorted(candidates, key=lambda i: scores[i], reverse=True)

    # Keep useful matches. Always include the best topic-specific record
    # when the question explicitly identifies that topic.
    selected = [i for i in ranked if scores[i] >= 0.04][:top_k]

    if topic and ranked:
        core_ids = {
            "neft": {"NEFT-01"},
            "upi": {"UPI-01", "UPI-02", "UPI-RBI-01"},
            "atm": {"ATM-01"},
        }[topic]

        if not any(records[i]["id"] in core_ids for i in selected):
            best_core = next(
                (i for i in ranked if records[i]["id"] in core_ids),
                None
            )
            if best_core is not None:
                selected = [best_core] + selected[:top_k - 1]

    return [(records[i], float(scores[i])) for i in selected]

def main():
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        question = input("Enter a banking question: ").strip()

    if not question:
        print("Please provide a question.")
        return

    records = load_knowledge()
    results = retrieve(question, records)

    print(f"\nQuestion: {question}")
    print("\n--- RETRIEVED REFERENCES ---")

    if not results:
        print("No relevant passage found. Do not guess; consult approved sources.")
        return

    for rank, (record, score) in enumerate(results, start=1):
        print(f"\n[{rank}] {record['title']} | ID: {record['id']}")
        print(f"Similarity ranking score: {score:.3f}")
        print(record["text"])
        print(f"Source: {record['source']}")

    print(
        "\nNote: similarity scores rank passages; they do not measure "
        "confidence or guarantee correctness."
    )

if __name__ == "__main__":
    main()
