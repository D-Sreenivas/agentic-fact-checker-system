"""
Build Pickle Knowledge Base & CheckThat! Dataset Artifacts.

Generates lightweight, zero-OOM pickle files in `vectorstore/`:
  1. vectorstore/index.pkl             -> Pickled RAG documents + TF-IDF vectorizer + matrix
  2. vectorstore/checkthat_dataset.pkl -> Pickled CheckThat! benchmark claims & evidence
"""

import json
import os
import pickle
import sys

from sklearn.feature_extraction.text import TfidfVectorizer

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.document_loader import Document

DATASET_JSON_PATH = os.path.join(BASE_DIR, "data", "checkthat_dataset.json")
RAW_DOCS_DIR = os.path.join(BASE_DIR, "data", "documents")
VECTORSTORE_DIR = os.path.join(BASE_DIR, "vectorstore")
INDEX_PKL_PATH = os.path.join(VECTORSTORE_DIR, "index.pkl")
DATASET_PKL_PATH = os.path.join(VECTORSTORE_DIR, "checkthat_dataset.pkl")


def load_checkthat_dataset() -> list:
    """Load the CheckThat!-inspired fact-checking dataset from JSON."""
    if not os.path.exists(DATASET_JSON_PATH):
        raise FileNotFoundError(f"Dataset file not found: {DATASET_JSON_PATH}")
    with open(DATASET_JSON_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def build_pickle_artifacts():
    """Build and save vectorstore/index.pkl and vectorstore/checkthat_dataset.pkl."""
    os.makedirs(VECTORSTORE_DIR, exist_ok=True)

    dataset = load_checkthat_dataset()
    documents = []
    seen_titles = set()

    # 1. Add CheckThat! verified evidence documents
    for row in dataset:
        title = row.get("evidence_title", "CheckThat Evidence")
        url = row.get("source_url", "https://checkthat.gitlab.io/")
        category = row.get("category", "General")
        evidence_text = row.get("evidence_text", "")
        claim = row.get("claim", "")
        label = row.get("label", "UNCERTAIN")

        content = (
            f"Title: {title}\n"
            f"Category: {category}\n"
            f"Source: {url}\n"
            f"Reference Claim ({label}): {claim}\n"
            f"Content: {evidence_text}"
        )

        documents.append(
            Document(
                page_content=content,
                metadata={
                    "title": title,
                    "url": url,
                    "category": category,
                    "source_type": "CheckThat-RAG (.pkl)",
                    "dataset_id": row.get("id", ""),
                    "label": label,
                },
            )
        )
        seen_titles.add(title.lower())

    # 2. Add local raw text documents from data/documents/
    if os.path.exists(RAW_DOCS_DIR):
        for filename in sorted(os.listdir(RAW_DOCS_DIR)):
            if not filename.endswith(".txt"):
                continue
            filepath = os.path.join(RAW_DOCS_DIR, filename)
            with open(filepath, "r", encoding="utf-8") as f:
                raw_text = f.read().strip()
            if not raw_text:
                continue

            # Extract title line if present
            first_line = raw_text.splitlines()[0].replace("Title:", "").strip()
            if first_line.lower() in seen_titles:
                continue

            documents.append(
                Document(
                    page_content=raw_text,
                    metadata={
                        "title": first_line or filename,
                        "url": f"local://data/documents/{filename}",
                        "category": "Local Knowledge Base",
                        "source_type": "Local-KB (.pkl)",
                    },
                )
            )
            seen_titles.add(first_line.lower())

    # 3. Fit TF-IDF vectorizer & precompute matrix for instant RAG retrieval
    texts = [doc.page_content for doc in documents]
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    tfidf_matrix = vectorizer.fit_transform(texts)

    # Store plain dict payload so unpickling has zero fragile class-path issues
    serializable_docs = [
        {"page_content": d.page_content, "metadata": d.metadata}
        for d in documents
    ]

    index_payload = {
        "documents": serializable_docs,
        "vectorizer": vectorizer,
        "tfidf_matrix": tfidf_matrix,
        "source": "CheckThat! Fact-Checking Knowledge Base",
        "doc_count": len(serializable_docs),
    }

    with open(INDEX_PKL_PATH, "wb") as f:
        pickle.dump(index_payload, f)

    with open(DATASET_PKL_PATH, "wb") as f:
        pickle.dump(dataset, f)

    print(f"[PICKLE BUILDER] Saved {INDEX_PKL_PATH} ({len(serializable_docs)} documents, {os.path.getsize(INDEX_PKL_PATH)} bytes)")
    print(f"[PICKLE BUILDER] Saved {DATASET_PKL_PATH} ({len(dataset)} claims, {os.path.getsize(DATASET_PKL_PATH)} bytes)")


if __name__ == "__main__":
    build_pickle_artifacts()
