# scripts/generate_rag_vs_sft_answers.py

"""
Generates answers for the same set of questions
using 
1. Retrieval-Augmented Generation (RAG)
2. Supervised Fine-Tuned (SFT) model
"""

import json
import os
import argparse
from datetime import datetime
from typing import List, Dict
from tqdm import tqdm
from app.rag_engine import answer_with_rag
from app.sft_engine import answer_with_sft

# CLI
def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate RAG vs SFT answers for evaluation"
    )
    parser.add_argument(
        "--input",
        type=str,
        default="data/eval_cand.jsonl",
        help="Path to evaluation questions (JSONL)"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="reports/v3",
        help="Directory to save generated answers"
    )
    return parser.parse_args()

def load_questions(path: str) -> List[Dict]:
    """Load evaluation questions from a JSONL file."""
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_jsonl(path: str, records: List[Dict]) -> None:
    """Save a list of records into a JSONL file."""
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            json.dump(record, f, ensure_ascii=False)
            f.write("\n")

# Main Pipeline
def main() -> None:
    args = parse_args()

    input_path = args.input
    output_dir = args.output_dir
    output_path = os.path.join(output_dir, "generated_answers.jsonl")

    os.makedirs(output_dir, exist_ok=True)

    eval_data = load_questions(input_path)
    results = []

    for entry in tqdm(eval_data, desc="Generating RAG vs SFT answers"):
        question = entry["question"]

        # ---- RAG Inference ----
        rag_output = answer_with_rag(question)

        # ---- SFT Inference ----
        sft_output = answer_with_sft(question)

        record = {
            "timestamp": datetime.now().isoformat(),
            "question": question,
            "rag_answer": rag_output,
            "sft_answer": sft_output,
            "reference": entry.get("reference", "")
        }

        results.append(record)

    save_jsonl(output_path, results)
    print(f"Answer generation completed. Saved to: {output_path}")


if __name__ == "__main__":
    main()
