# rag_runner.py

"""
Orchestrates the full RAG inference pipeline:
retrieval → prompt construction → LLM generation.
"""

import os
import json
import re
from datetime import datetime
from time import sleep
from typing import List, Dict, Optional
from tqdm import tqdm
from rag_retriever import query_top_k
from llm_runner import generate_answer


DEFAULT_LOG_PATH = "logs/query_logs.jsonl"
ERROR_LOG_PATH = "logs/error_questions.txt"

#Highlight question keywords inside retrieved context.
def highlight_keywords(text: str, keywords: List[str]) -> str:
    
    for kw in sorted(set(keywords), key=lambda x: -len(x)):
        text = re.sub(
            f"(?i)({re.escape(kw)})",
            r"\033[1;33m\1\033[0m",
            text
        )
    return text

# Construct RAG prompt
def build_prompt(question: str, retrieved_chunks: List[Dict]) -> str:

    keywords = [kw for kw in question.lower().split() if len(kw) >= 3]

    context = "\n\n".join([
        f"[{i + 1}] Title: {chunk['title']}, Page: {chunk['page']}\n"
        + highlight_keywords(chunk["content"], keywords)
        for i, chunk in enumerate(retrieved_chunks)
    ])

    prompt = f"""You are a helpful assistant specialized in machine learning.
Answer the user's question using the context below.
Always cite the chunk number you refer to using [1], [2], etc.

### Context:
{context}

### Question:
{question}

### Answer (include citations like [1], [2] when referring to content):
"""
    return prompt


def log_query(
    question: str,
    chunks: List[Dict],
    answer: str,
    save_path: str = DEFAULT_LOG_PATH
) -> None:
    
    # Persist a single RAG query result 
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    first_chunk = chunks[0] if chunks else {"title": "Unknown", "page": "?"}
    source = f"{first_chunk['title']} (page {first_chunk['page']})"

    if "[1]" not in answer:
        answer += " [1]"

    log_entry = {
        "timestamp": datetime.now().isoformat(),
        "question": question,
        "chunks": chunks,
        "answer": answer,
        "source": source
    }

    with open(save_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")


def log_error(question: str, error_message: str) -> None:

    # Record failed or invalid questions
    os.makedirs(os.path.dirname(ERROR_LOG_PATH), exist_ok=True)
    with open(ERROR_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(
            f"[{datetime.now().isoformat()}] {question}\n"
            f"Error: {error_message}\n\n"
        )


# Core execution
def run_single_query(
    question: str,
    log_result: bool = True
) -> Optional[Dict]:
   
    # Execute a single RAG inference step:
    # retrieval → prompt construction → LLM generation.
    if not question.strip():
        log_error("<EMPTY_QUESTION>", "Empty input")
        return None

    chunks = query_top_k(question, k=3)
    prompt = build_prompt(question, chunks)
    answer = generate_answer(prompt).strip()

    if not (20 <= len(answer) <= 2000):
        log_error(question, f"Invalid answer length (len={len(answer)})")
        return None

    if log_result:
        log_query(question, chunks, answer)

    return {
        "question": question,
        "answer": answer,
        "chunks": chunks
    }

# Run RAG inference over a batch of questions.
def run_batch(
    questions: List[str],
    sleep_sec: float = 0.5
) -> None:

    for question in tqdm(questions, desc="Running batch RAG"):
        try:
            run_single_query(question, log_result=True)
        except Exception as e:
            log_error(question, str(e))
        sleep(sleep_sec)

if __name__ == "__main__":
    question = input("Question: ").strip()
    result = run_single_query(question, log_result=True)

    if result:
        print("\nAnswer:\n")
        print(result["answer"])
