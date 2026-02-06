# automated_pipeline.py

"""
Conceptual automated pipeline for continual learning and query routing.

Illustrates:
- Incremental data monitoring for fine-tune triggering
- Heuristic-based routing between RAG and SFT
- A view of training pipelines integrate with an LLM system
"""

import os
import json
import re
from typing import Set


PDF_FOLDER = r"..."
PDF_TRACK_FILE = "logs/pdf_seen.json"
PDF_TRIGGER_THRESHOLD = 20


# Load the set of PDFs that have already been processed
# Prevents duplicate triggering 
def load_seen_pdfs() -> Set[str]:

    if os.path.exists(PDF_TRACK_FILE):
        with open(PDF_TRACK_FILE, "r", encoding="utf-8") as f:
            return set(json.load(f))
    return set()


def save_seen_pdfs(pdf_set: Set[str]) -> None:

    os.makedirs(os.path.dirname(PDF_TRACK_FILE), exist_ok=True)
    with open(PDF_TRACK_FILE, "w", encoding="utf-8") as f:
        json.dump(sorted(pdf_set), f, indent=2)


# Trigger Detection
# Detect newly added PDFs and trigger fine-tuning once a threshold is exceeded
def check_pdf_trigger():

    current_pdfs = {f for f in os.listdir(PDF_FOLDER) if f.endswith(".pdf")}
    seen_pdfs = load_seen_pdfs()

    new_pdfs = current_pdfs - seen_pdfs
    print(f"[CHECK] Detected {len(new_pdfs)} new PDF files.")

    if len(new_pdfs) >= PDF_TRIGGER_THRESHOLD:
        print("[TRIGGER] Fine-tune threshold reached.")
        run_finetune_pipeline(new_pdfs)

        seen_pdfs.update(new_pdfs)
        save_seen_pdfs(seen_pdfs)
    else:
        print("[INFO] Threshold not reached. No action taken.")


# Query Routing (RAG vs SFT)
def classify_query(query: str) -> str:

    rag_keywords = [
        "paper", "dataset", "benchmark", "model", "architecture",
        "f1 score", "accuracy", "baseline", "citation", "reference",
    ]

    sft_patterns = [
        r"\bwhy\b",
        r"\bhow\b",
        r"compare",
        r"advantage.*disadvantage",
        r"do you think",
    ]

    query_lower = query.lower()

    if any(keyword in query_lower for keyword in rag_keywords):
        return "RAG"

    if any(re.search(pattern, query_lower) for pattern in sft_patterns):
        return "SFT"

    return "SFT"


# Fine-tuning Pipeline
# In the current project, this step maps to:
# - Data preparation (PDF → chunks → SFT samples)
# - LoRA fine-tuning (train_lora.py)
def run_finetune_pipeline(new_pdfs):

    print("[PIPELINE] Starting conceptual fine-tune pipeline.")
    print(f"[PIPELINE] Processing {len(new_pdfs)} new PDFs.")
    os.system("python train_lora.py")
    print("[PIPELINE] Fine-tuning completed (conceptual).")


# Entry Point 
if __name__ == "__main__":
    check_pdf_trigger()

    demo_queries = [
        "What is adversarial attack?",
        "How does adversarial training improve robustness?",
        "Compare the baseline model with the new architecture.",
    ]

    for query in demo_queries:
        route = classify_query(query)
        print(f"Query: {query}\n→ Routed to: {route}\n")
