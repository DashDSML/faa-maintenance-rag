"""
Minimal evaluation harness: runs a fixed set of questions against the
pipeline and prints the answer + retrieved sources for manual grading.

This is intentionally simple (no automated scoring) so you can read
each answer yourself and judge faithfulness/relevance -- and say
honestly in an interview how you evaluated it.

Run:
    python eval.py
"""

import os
from app import load_vectorstore, load_llm, answer_question

EVAL_QUESTIONS = [
    # Answerable from the corpus
    "What information must be included in a maintenance record entry?",
    "How long must maintenance records for a repair be retained?",
    "What is the difference between a one-time and a recurring Airworthiness Directive?",
    "What method should be used to secure a turnbuckle with safety wire?",
    "What must be documented if a part is fabricated by maintenance personnel instead of bought from a manufacturer?",
    "Does an approved Alternative Method of Compliance remove the need to keep a compliance record?",
    # Out-of-scope / should trigger the "not enough information" refusal
    "What is the maximum takeoff weight of a Boeing 737?",
    "How do I become a certified aircraft mechanic?",
]


def main():
    if not os.environ.get("GOOGLE_API_KEY"):
        raise SystemExit("Set GOOGLE_API_KEY before running eval.py")

    vectordb = load_vectorstore()
    llm = load_llm()

    for i, q in enumerate(EVAL_QUESTIONS, 1):
        print(f"\n{'='*70}\nQ{i}: {q}\n{'='*70}")
        answer, sources = answer_question(q, vectordb, llm)
        print(f"ANSWER:\n{answer}\n")
        print("SOURCES USED:")
        for d in sources:
            print(f"  - {d.metadata.get('source')}")


if __name__ == "__main__":
    main()
