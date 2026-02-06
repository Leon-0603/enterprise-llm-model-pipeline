# rag_engine.py

"""
Application Layer

Acts between the API layer
and the core RAG pipeline.
"""

from rag_runner import run_single_query

# Answer question using the RAG pipeline
def answer_with_rag(question: str) -> str:
   
    result = run_single_query(question, log_result=False)
    if result is None:
        return "Failed to generate answer."
    return result["answer"]
