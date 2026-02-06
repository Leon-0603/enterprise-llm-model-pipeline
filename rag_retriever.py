# rag_retriever.py

"""
For semantic retrieval 
Using sentence embeddings and FAISS similarity search
"""

import pickle
import faiss
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Tuple

# Embedding & index configuration
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
FAISS_INDEX_PATH = "embeddings/faiss_index.index"
METADATA_PATH = "embeddings/metadata.pkl"


#  Load FAISS index

def load_index_and_metadata() -> Tuple[faiss.Index, list]:
    
    index = faiss.read_index(FAISS_INDEX_PATH)
    with open(METADATA_PATH, "rb") as f:
        metadata = pickle.load(f)
    return index, metadata

# Retrieve top-k most relevant document chunks for a given question

def query_top_k(question: str, k: int = 3) -> List[Dict]:
   
    model = SentenceTransformer(EMBED_MODEL_NAME)
    index, metadata = load_index_and_metadata()

    question_vec = model.encode([question])
    _, indices = index.search(question_vec, k)

    results = []
    for idx in indices[0]:
        chunk = metadata[idx]
        results.append({
            "content": chunk["content"],
            "title": chunk.get("title", "Unknown"),
            "page": chunk.get("page", "?"),
            "source": chunk.get("source", "Unknown")
        })

    return results
