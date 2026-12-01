import re
from src.search_tool import search_web
from src.rag_tool import retrieve_from_pickle_kb
from src.document_loader import convert_search_results_to_documents
from src.retriever import Retriever
from src.reranker import Reranker
from src.llm import fact_check_with_llm
from src.config import TOP_K_RETRIEVAL, TOP_K_RERANK


def parse_llm_response(text: str) -> dict:
    """Parse raw LLM response into structured fact-checking attributes."""
    if text.startswith("ERROR:"):
        return {
            "verdict": "ERROR",
            "confidence": 0,
            "explanation": text,
            "evidence_used": "",
            "citations": [],
        }

    verdict_match = re.search(r"VERDICT:\s*([A-Za-z]+)", text, re.IGNORECASE)
    confidence_match = re.search(r"CONFIDENCE:\s*(\d+)", text, re.IGNORECASE)
    explanation_match = re.search(
        r"EXPLANATION:\s*(.*?)(?=(?:EVIDENCE_USED:|CITATIONS:|$))",
        text,
        re.IGNORECASE | re.DOTALL,
    )
    evidence_used_match = re.search(
        r"EVIDENCE_USED:\s*(.*?)(?=(?:CITATIONS:|$))",
        text,
        re.IGNORECASE | re.DOTALL,
    )
    citations_match = re.search(r"CITATIONS:\s*(.*?)$", text, re.IGNORECASE | re.DOTALL)

    verdict = verdict_match.group(1).upper() if verdict_match else "UNCERTAIN"
    confidence = int(confidence_match.group(1)) if confidence_match else 0
    explanation = explanation_match.group(1).strip() if explanation_match else text.strip()
    evidence_used_raw = evidence_used_match.group(1).strip() if evidence_used_match else ""
    citations_raw = citations_match.group(1).strip() if citations_match else ""

    # Extract all HTTP/HTTPS links
    extracted_urls = re.findall(r"https?://[^\s)\]]+", citations_raw)
    if extracted_urls:
        citations = list(dict.fromkeys(extracted_urls))  # deduplicate preserving order
    elif citations_raw and citations_raw.lower() != "none":
        citations = [
            line.strip("- *").strip()
            for line in citations_raw.splitlines()
            if line.strip() and line.strip().lower() != "none"
        ]
    else:
        citations = []

    return {
        "verdict": verdict,
        "confidence": confidence,
        "explanation": explanation,
        "evidence_used": evidence_used_raw,
        "citations": citations,
    }


class FactCheckingAgent:
    """
    Multi-Stage Agentic Fact-Checking Pipeline:
      - Tool 1: Local CheckThat! RAG Knowledge Base (`vectorstore/index.pkl`)
      - Tool 2: Live Web Search (`DDGS` + Wikipedia API fallback)
      - Stage 3: Hybrid Retriever & Reranker
      - Stage 4: Google Gemini LLM Reasoning & Synthesis
    """

    def __init__(self):
        self.retriever = Retriever()
        self.reranker = Reranker()

    def run(self, claim: str, top_k_retrieval: int = None, top_k_rerank: int = None) -> dict:
        k_retrieve = top_k_retrieval or TOP_K_RETRIEVAL
        k_rerank = top_k_rerank or TOP_K_RERANK
        tools_used = []

        print("\n[AGENT] Analyzing claim...")

        # --------------------------------
        # TOOL 1: LOCAL PICKLE RAG KB (CheckThat!)
        # --------------------------------
        print("[AGENT] Tool 1 -> Querying CheckThat! Pickle RAG Knowledge Base...")
        kb_documents = retrieve_from_pickle_kb(claim, top_k=5, min_score=0.08)
        if kb_documents:
            tools_used.append("CheckThat! RAG (.pkl)")
            print(f"[AGENT] Found {len(kb_documents)} matching CheckThat! KB documents.")

        # --------------------------------
        # TOOL 2: LIVE WEB SEARCH (DDGS + Wikipedia)
        # --------------------------------
        print("[AGENT] Tool 2 -> Searching live web for evidence...")
        search_results = search_web(claim, max_results=k_retrieve)
        web_documents = convert_search_results_to_documents(search_results) if search_results else []
        if web_documents:
            tools_used.append("Web Search (DDGS/Wikipedia)")
            print(f"[AGENT] Found {len(web_documents)} live web search results.")

        # Combine & deduplicate candidate documents from both tools
        documents = []
        seen_keys = set()
        for doc in kb_documents + web_documents:
            dedup_key = (doc.metadata.get("title", "").lower(), doc.page_content[:100].lower())
            if dedup_key not in seen_keys:
                seen_keys.add(dedup_key)
                documents.append(doc)

        if not documents:
            fallback_text = """VERDICT:
UNCERTAIN

CONFIDENCE:
0

EXPLANATION:
No reliable evidence could be retrieved from the CheckThat! knowledge base or live web search for this claim.

EVIDENCE_USED:
None

CITATIONS:
None"""
            parsed = parse_llm_response(fallback_text)
            return {
                "claim": claim,
                "verdict": parsed["verdict"],
                "confidence": parsed["confidence"],
                "explanation": parsed["explanation"],
                "evidence_used": parsed["evidence_used"],
                "citations": parsed["citations"],
                "tools_used": tools_used,
                "result": fallback_text,
                "evidence": [],
                "structured_evidence": [],
            }

        # --------------------------------
        # STEP 3: RETRIEVAL
        # --------------------------------
        print("[AGENT] Retrieving & scoring combined evidence...")
        retrieved = self.retriever.retrieve(claim, documents, top_k=k_retrieve)

        # --------------------------------
        # STEP 4: RERANKING
        # --------------------------------
        print("[AGENT] Reranking evidence...")
        reranked = self.reranker.rerank(claim, retrieved, top_k=k_rerank)

        # --------------------------------
        # STEP 5: LLM FACT CHECK
        # --------------------------------
        print("[AGENT] Verifying claim with Gemini LLM...")
        tools_used.append("Gemini LLM")
        llm_response_text = fact_check_with_llm(claim, reranked)

        parsed = parse_llm_response(llm_response_text)

        structured_evidence = []
        for score, doc in reranked:
            structured_evidence.append({
                "title": doc.metadata.get("title", ""),
                "url": doc.metadata.get("url", ""),
                "source_type": doc.metadata.get("source_type", "Web Search"),
                "score": round(float(score), 4),
                "content": doc.page_content,
            })

        # --------------------------------
        # FINAL RESULT
        # --------------------------------
        return {
            "claim": claim,
            "verdict": parsed["verdict"],
            "confidence": parsed["confidence"],
            "explanation": parsed["explanation"],
            "evidence_used": parsed["evidence_used"],
            "citations": parsed["citations"],
            "tools_used": tools_used,
            "result": llm_response_text,
            "evidence": reranked,
            "structured_evidence": structured_evidence,
        }
