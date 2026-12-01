"""
Local RAG Knowledge Base Tool backed by Pickled CheckThat! Vectorstore (`vectorstore/index.pkl`).
Provides instant, zero-OOM semantic/lexical retrieval over verified CheckThat! evidence documents.
"""

import os
import pickle
import numpy as np
from src.document_loader import Document

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
INDEX_PKL_PATH = os.path.join(BASE_DIR, "vectorstore", "index.pkl")
DATASET_PKL_PATH = os.path.join(BASE_DIR, "vectorstore", "checkthat_dataset.pkl")

_cached_index = None
_cached_dataset = None


def _ensure_pickle_files():
    """Build pickle files automatically if they are missing on disk."""
    if not os.path.exists(INDEX_PKL_PATH) or not os.path.exists(DATASET_PKL_PATH):
        try:
            from src.build_pickle_kb import build_pickle_artifacts
            build_pickle_artifacts()
        except Exception as e:
            print(f"[RAG TOOL WARNING] Could not auto-build pickle KB: {e}")


def load_pickle_index() -> dict:
    """Load and cache the pickled RAG index from vectorstore/index.pkl."""
    global _cached_index
    if _cached_index is not None:
        return _cached_index

    _ensure_pickle_files()
    if os.path.exists(INDEX_PKL_PATH):
        try:
            with open(INDEX_PKL_PATH, "rb") as f:
                _cached_index = pickle.load(f)
                return _cached_index
        except Exception as e:
            print(f"[RAG TOOL ERROR] Failed to load {INDEX_PKL_PATH}: {e}")
    return {}


def load_checkthat_dataset_pkl() -> list:
    """Load and cache the pickled CheckThat! benchmark dataset from vectorstore/checkthat_dataset.pkl."""
    global _cached_dataset
    if _cached_dataset is not None:
        return _cached_dataset

    _ensure_pickle_files()
    if os.path.exists(DATASET_PKL_PATH):
        try:
            with open(DATASET_PKL_PATH, "rb") as f:
                _cached_dataset = pickle.load(f)
                return _cached_dataset
        except Exception as e:
            print(f"[RAG TOOL ERROR] Failed to load {DATASET_PKL_PATH}: {e}")
    return []


def get_kb_stats() -> dict:
    """Return metadata about the loaded pickle knowledge base."""
    idx = load_pickle_index()
    dataset = load_checkthat_dataset_pkl()
    return {
        "pickle_kb_loaded": bool(idx),
        "kb_documents_count": idx.get("doc_count", len(idx.get("documents", []))),
        "dataset_claims_count": len(dataset),
        "index_file": "vectorstore/index.pkl",
        "dataset_file": "vectorstore/checkthat_dataset.pkl",
    }


def retrieve_from_pickle_kb(query: str, top_k: int = 5, min_score: float = 0.08) -> list:
    """
    Tool: Query the pickled CheckThat! RAG Knowledge Base (`vectorstore/index.pkl`).
    Returns a list of Document objects matching the query above `min_score`.
    """
    idx = load_pickle_index()
    if not idx:
        return []

    vectorizer = idx.get("vectorizer")
    tfidf_matrix = idx.get("tfidf_matrix")
    raw_docs = idx.get("documents", [])

    if vectorizer is None or tfidf_matrix is None or not raw_docs:
        return []

    try:
        query_vec = vectorizer.transform([query])
        scores = (tfidf_matrix * query_vec.T).toarray().flatten()
        ranked_indices = np.argsort(scores)[::-1]

        matched_docs = []
        for i in ranked_indices[:top_k]:
            score = float(scores[i])
            if score < min_score:
                continue
            item = raw_docs[i]
            meta = dict(item.get("metadata", {}))
            meta["kb_score"] = round(score, 4)
            matched_docs.append(
                Document(
                    page_content=item.get("page_content", ""),
                    metadata=meta,
                )
            )
        return matched_docs
    except Exception as e:
        print(f"[RAG TOOL ERROR] Retrieval failed: {e}")
        return []
