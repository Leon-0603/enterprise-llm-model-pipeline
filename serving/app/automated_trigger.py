# app/automated_trigger.py

"""
Automated data-driven trigger for SFT (LoRA) fine-tuning.

Demonstrates a conceptual pipeline for:
- Monitoring newly added PDF documents
- Converting documents into training-ready SFT samples
- Triggering an offline fine-tuning when data exceeds the threshold
"""

import os
import time
import glob
import json
from pathlib import Path
import fitz  # PyMuPDF


PDF_FOLDER = "./pdfs"
OUTPUT_DATASET_PATH = "./datasets/finetune_dataset.jsonl"
PDF_TRIGGER_THRESHOLD = 20
CHECK_INTERVAL_SECONDS = 60


# Extract raw text from a PDF file
# Simplified version of scripts/data_preparation/pdf_loader.py
def pdf_to_text(pdf_path: str) -> str:

    doc = fitz.open(pdf_path)
    pages = [page.get_text("text") for page in doc]
    return "\n".join(pages).strip()

# Split text into chunks
# Simplified version of scripts/data_preparation/chunk_text.py
def chunk_text(text: str, max_tokens: int = 300):

    words = text.split()
    for i in range(0, len(words), max_tokens):
        yield " ".join(words[i:i + max_tokens])


# Dataset Construction (SFT)
# Generate QA pairs from text chunks.
def generate_qa_pairs(chunks):
   
    qa_pairs = []
    for chunk in chunks:
        qa_pairs.append({
            "question": f"Summarize the following content:\n{chunk[:50]}...",
            "answer": chunk,
        })
    return qa_pairs

# Append generated QA pairs to an SFT JSONL dataset.
def append_sft_jsonl(qa_pairs, output_path: str):

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "a", encoding="utf-8") as f:
        for qa in qa_pairs:
            record = {
                "messages": [
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": qa["question"]},
                    {"role": "assistant", "content": qa["answer"]},
                ]
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


# Conceptual Fine-tune Trigger Logic
def run_finetune_pipeline(new_pdfs):

    print("[INFO] Starting offline SFT data preparation pipeline...")

    for pdf_path in new_pdfs:
        text = pdf_to_text(pdf_path)
        chunks = list(chunk_text(text))
        qa_pairs = generate_qa_pairs(chunks)
        append_sft_jsonl(qa_pairs, OUTPUT_DATASET_PATH)

        print(f"[INFO] Added {len(qa_pairs)} SFT samples from {pdf_path}")

    print("[INFO] Triggering LoRA fine-tuning job (conceptual).")
    os.system("python train_lora.py")

# Monitor the PDF directory and trigger fine-tuning
# when the data threshold is reached.
def check_pdf_trigger():

    pdfs = glob.glob(os.path.join(PDF_FOLDER, "*.pdf"))
    pdf_count = len(pdfs)

    if pdf_count >= PDF_TRIGGER_THRESHOLD:
        print(f"[TRIGGER] Detected {pdf_count} PDFs. Triggering fine-tune pipeline.")
        run_finetune_pipeline(pdfs)
    else:
        print(f"[INFO] Detected {pdf_count} PDFs. Waiting for threshold ({PDF_TRIGGER_THRESHOLD}).")



# Entry Point
if __name__ == "__main__":
    while True:
        check_pdf_trigger()
        time.sleep(CHECK_INTERVAL_SECONDS)
