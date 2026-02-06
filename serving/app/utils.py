# utils.py

"""
Heuristic routing: 
decides whether a query should go through
RAG or SFT based on keyword heuristics.
"""

# Decide which pipeline to use: 'rag' or 'sft'
def select_pipeline(question: str) -> str:

    sft_keywords = [
        "why", "how", "reason", "impact",
        "advantage", "challenge", "compare", "infer"
    ]
    rag_keywords = [
        "cite", "study", "author", "definition",
        "paper", "reference", "section", "page", "figure"
    ]

    q = question.lower()

    if any(k in q for k in sft_keywords):
        return "sft"
    if any(k in q for k in rag_keywords):
        return "rag"

    # Defaults to RAG
    return "rag"
