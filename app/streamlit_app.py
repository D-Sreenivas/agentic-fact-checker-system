import os
import sys
import time
import requests
import streamlit as st

# Ensure workspace root is in sys.path
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

st.set_page_config(
    page_title="Agentic Fact Checker | CheckThat! RAG + LLM",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0.25rem;
    }
    .sub-title {
        color: #8892b0;
        font-size: 1.05rem;
        margin-bottom: 1.5rem;
    }
    .status-badge {
        display: inline-block;
        padding: 0.35rem 0.75rem;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.85rem;
        margin-bottom: 0.5rem;
    }
    .status-online { background-color: rgba(16, 185, 129, 0.15); color: #10b981; border: 1px solid #10b981; }
    .status-offline { background-color: rgba(239, 68, 68, 0.15); color: #ef4444; border: 1px solid #ef4444; }
    .tool-pill {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        margin-right: 0.4rem;
        border-radius: 15px;
        font-size: 0.8rem;
        font-weight: 600;
        background-color: rgba(99, 102, 241, 0.15);
        color: #818cf8;
        border: 1px solid rgba(99, 102, 241, 0.4);
    }
</style>
""", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Backend API Configuration
# -----------------------------------------------------------------------------
DEFAULT_API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")


# -----------------------------------------------------------------------------
# GET Methods: Connect Frontend (Streamlit) to Backend (FastAPI)
# -----------------------------------------------------------------------------
def fetch_backend_health(base_url: str) -> dict:
    """GET /api/health: Queries FastAPI backend for operational status & pickle KB stats."""
    try:
        response = requests.get(f"{base_url.rstrip('/')}/api/health", timeout=5)
        if response.status_code == 200:
            return {"connected": True, "data": response.json()}
        return {"connected": False, "error": f"HTTP {response.status_code}"}
    except Exception as e:
        return {"connected": False, "error": str(e)}


def fetch_backend_examples(base_url: str) -> list:
    """GET /api/examples: Fetches curated CheckThat! sample claims from FastAPI backend."""
    try:
        response = requests.get(f"{base_url.rstrip('/')}/api/examples", timeout=5)
        if response.status_code == 200:
            return response.json()
    except Exception:
        pass
    try:
        from src.rag_tool import load_checkthat_dataset_pkl
        dataset = load_checkthat_dataset_pkl()
        if dataset:
            return [
                {"id": r.get("id"), "claim": r.get("claim"), "category": r.get("category")}
                for r in dataset[:5]
            ]
    except Exception:
        pass
    return [
        {"id": "ex_1", "claim": "Australia won the 2023 ICC Men's Cricket World Cup.", "category": "Sports"},
        {"id": "ex_2", "claim": "The Eiffel Tower is located in Paris, France.", "category": "Geography"},
        {"id": "ex_3", "claim": "India won the 2023 Men's Cricket World Cup final.", "category": "Sports"},
        {"id": "ex_4", "claim": "NASA has officially confirmed the discovery of extraterrestrial civilizations.", "category": "Speculation"},
    ]


def fetch_checkthat_dataset(base_url: str) -> list:
    """GET /api/dataset: Fetches full CheckThat! benchmark dataset (from .pkl)."""
    try:
        response = requests.get(f"{base_url.rstrip('/')}/api/dataset", timeout=5)
        if response.status_code == 200:
            return response.json().get("claims", [])
    except Exception:
        pass
    try:
        from src.rag_tool import load_checkthat_dataset_pkl
        return load_checkthat_dataset_pkl()
    except Exception:
        return []


def verify_claim_api(base_url: str, claim_text: str, top_k_retrieval: int = 10, top_k_rerank: int = 5) -> dict:
    """POST /api/verify: Sends the claim to the FastAPI backend verification pipeline."""
    payload = {
        "claim": claim_text,
        "top_k_retrieval": top_k_retrieval,
        "top_k_rerank": top_k_rerank,
    }
    response = requests.post(
        f"{base_url.rstrip('/')}/api/verify",
        json=payload,
        headers={"Content-Type": "application/json"},
        timeout=120,
    )
    if response.status_code == 200:
        return response.json()
    raise RuntimeError(f"Backend API Error {response.status_code}: {response.text}")


# -----------------------------------------------------------------------------
# Sidebar: Backend Connection, Pickle KB & Sample Claims
# -----------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Backend & RAG Connection")

    api_url = st.text_input(
        "FastAPI Backend URL:",
        value=DEFAULT_API_URL,
        help="URL of the FastAPI backend (e.g. http://127.0.0.1:8000 or your Render live URL).",
    )

    health_info = fetch_backend_health(api_url)

    if health_info["connected"]:
        st.markdown("<span class='status-badge status-online'>🟢 Backend Connected (GET /api/health)</span>", unsafe_allow_html=True)
        data = health_info["data"]
        st.caption(f"**LLM Model:** `{data.get('llm_model', 'N/A')}`")
        st.caption(f"**Retriever:** `{data.get('embedding_model', 'N/A')}`")
        st.caption(f"**Reranker:** `{data.get('reranker_model', 'N/A')}`")
        kb_status = "✅ Loaded" if data.get("pickle_kb_loaded") else "⚠️ Not Loaded"
        st.caption(f"**CheckThat! Pickle KB:** {kb_status} (`{data.get('kb_documents_count', 0)} docs`)")
    else:
        st.markdown("<span class='status-badge status-offline'>🔴 Backend Offline (Local Mode)</span>", unsafe_allow_html=True)
        st.caption(f"Could not reach `{api_url}`. Running in local fallback mode.")

    st.divider()

    st.subheader("💡 CheckThat! Sample Claims")
    examples = fetch_backend_examples(api_url)

    for ex in examples:
        claim_text = ex.get("claim", "")
        category = ex.get("category", "General")
        if st.button(f"📌 [{category}] {claim_text[:40]}...", key=f"ex_{ex.get('id', claim_text)}", use_container_width=True):
            st.session_state["claim_input"] = claim_text


# -----------------------------------------------------------------------------
# Main Application Interface
# -----------------------------------------------------------------------------
st.markdown("<div class='main-title'>🔎 Agentic Fact-Checking System</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='sub-title'>Retrieval-Augmented Generation (CheckThat! <code>.pkl</code> KB) + Live Web Tools + Google Gemini LLM</div>",
    unsafe_allow_html=True,
)

tab_verify, tab_dataset = st.tabs(["🔍 Verify a Claim", "📊 CheckThat! Benchmark Dataset (.pkl)"])

with tab_verify:
    default_claim = st.session_state.get("claim_input", "")
    claim = st.text_area(
        "Enter a statement or claim to verify:",
        value=default_claim,
        height=100,
        placeholder="Example: The Eiffel Tower is located in Paris, France.",
    )

    col1, col2, col3 = st.columns([1.5, 1, 4])
    with col1:
        verify_clicked = st.button("🔍 Verify Claim with AI", type="primary", use_container_width=True)
    with col2:
        if st.button("Clear", use_container_width=True):
            st.session_state["claim_input"] = ""
            st.rerun()

    if verify_clicked:
        claim_clean = claim.strip()
        if not claim_clean:
            st.warning("⚠️ Please enter a claim to verify.")
        else:
            try:
                start_time = time.time()
                with st.spinner("Agent is querying CheckThat! Pickle KB, Web Search, Reranker, and Gemini LLM..."):
                    if health_info["connected"]:
                        result = verify_claim_api(api_url, claim_clean)
                    else:
                        from src.agent import FactCheckingAgent
                        agent = FactCheckingAgent()
                        result = agent.run(claim_clean)

                elapsed = round(time.time() - start_time, 2)

                verdict = result.get("verdict", "UNCERTAIN").upper()
                confidence = result.get("confidence", 0)
                explanation = result.get("explanation", "")
                citations = result.get("citations", [])
                tools_used = result.get("tools_used", [])
                evidence_items = result.get("evidence", []) or result.get("structured_evidence", [])

                st.divider()
                st.subheader("📋 Verification Verdict")

                if verdict == "SUPPORTED":
                    st.success("### ✅ Verdict: SUPPORTED")
                elif verdict == "REFUTED":
                    st.error("### ❌ Verdict: REFUTED")
                elif verdict == "UNCERTAIN":
                    st.warning("### ⚠️ Verdict: UNCERTAIN")
                else:
                    st.info(f"### ℹ️ Verdict: {verdict}")

                if tools_used:
                    pills_html = "".join(f"<span class='tool-pill'>🛠️ {t}</span>" for t in tools_used)
                    st.markdown(f"**Agent Tools Used:** {pills_html}", unsafe_allow_html=True)

                m1, m2, m3 = st.columns(3)
                with m1:
                    st.metric("Confidence", f"{confidence}%")
                with m2:
                    st.metric("Processing Time", f"{elapsed}s")
                with m3:
                    st.metric("Evidence Sources", len(evidence_items))

                st.progress(min(max(confidence / 100.0, 0.0), 1.0))

                with st.container():
                    st.markdown("#### 📝 Detailed Synthesis & Explanation")
                    st.write(explanation)

                if citations:
                    with st.expander("🔗 Source Citations", expanded=True):
                        for cite in citations:
                            st.markdown(f"- [{cite}]({cite})")

                if evidence_items:
                    st.divider()
                    st.subheader(f"📚 Retrieved & Reranked Evidence ({len(evidence_items)} sources)")

                    for idx, item in enumerate(evidence_items, 1):
                        if isinstance(item, dict):
                            title = item.get("title", f"Evidence #{idx}")
                            url = item.get("url", "#")
                            source_type = item.get("source_type", "Web Search")
                            score = item.get("score", 0.0)
                            content = item.get("content", "")
                        elif isinstance(item, (list, tuple)) and len(item) == 2:
                            score, doc = item
                            title = getattr(doc, "metadata", {}).get("title", f"Evidence #{idx}")
                            url = getattr(doc, "metadata", {}).get("url", "#")
                            source_type = getattr(doc, "metadata", {}).get("source_type", "Web Search")
                            content = getattr(doc, "page_content", "")
                        else:
                            continue

                        with st.expander(f"#{idx} — [{source_type}] {title} (Score: {score:.4f})", expanded=(idx <= 2)):
                            st.markdown(f"**Source Type:** `{source_type}`")
                            st.markdown(f"**URL:** [{url}]({url})")
                            st.markdown(f"**Relevance Score:** `{score:.4f}`")
                            st.markdown("**Evidence Snippet:**")
                            st.info(content)

            except Exception as e:
                st.error(f"An error occurred while verifying the claim: {e}")

with tab_dataset:
    st.subheader("📊 CheckThat! Benchmark Dataset (`vectorstore/checkthat_dataset.pkl`)")
    st.caption("Curated multi-domain claims and ground-truth evidence indexed into `vectorstore/index.pkl` for RAG retrieval.")
    dataset_rows = fetch_checkthat_dataset(api_url)
    if dataset_rows:
        for row in dataset_rows:
            label = row.get("label", "UNCERTAIN")
            badge = "🟢" if label == "SUPPORTED" else ("🔴" if label == "REFUTED" else "🟡")
            with st.expander(f"{badge} [{row.get('category', 'General')}] {row.get('claim', '')}"):
                st.markdown(f"**Ground-Truth Label:** `{label}`")
                st.markdown(f"**Evidence Title:** {row.get('evidence_title', '')}")
                st.write(row.get("evidence_text", ""))
                st.markdown(f"**Source:** [{row.get('source_url', '')}]({row.get('source_url', '')})")
    else:
        st.info("No CheckThat! dataset entries found.")
