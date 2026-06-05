"""
app.py
======
SPML Task 1 — Applied ML Domain
Streamlit UI for the Research Paper RAG Pipeline

Run with:
    streamlit run app.py
"""

import os
import streamlit as st
from rag_pipeline import RAGPipeline, PAPERS

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title = "🕷️ SPML RAG — Research Paper QA",
    page_icon  = "🕷️",
    layout     = "wide",
)

# ─────────────────────────────────────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
    /* ── Global ── */
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Inter:wght@300;400;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    /* ── Header ── */
    .main-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 50%, #0f172a 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        border: 1px solid #1e40af33;
        box-shadow: 0 4px 30px rgba(0,0,0,0.3);
    }
    .main-header h1 { color: #e2e8f0; font-size: 2rem; margin: 0; font-weight: 700; }
    .main-header p  { color: #94a3b8; margin: 0.4rem 0 0 0; font-size: 0.95rem; }

    /* ── Answer box ── */
    .answer-box {
        background: #0f172a;
        border: 1px solid #1e40af55;
        border-left: 4px solid #3b82f6;
        padding: 1.4rem 1.6rem;
        border-radius: 12px;
        color: #e2e8f0;
        font-size: 0.95rem;
        line-height: 1.75;
        margin-top: 1rem;
    }

    /* ── Source badge ── */
    .source-badge {
        display: inline-block;
        background: #1e3a5f;
        color: #93c5fd;
        padding: 0.25rem 0.7rem;
        border-radius: 20px;
        font-size: 0.78rem;
        font-weight: 600;
        margin: 0.2rem 0.2rem;
        border: 1px solid #3b82f644;
        font-family: 'JetBrains Mono', monospace;
    }

    /* ── Paper cards ── */
    .paper-card {
        background: #0f172a;
        border: 1px solid #1e293b;
        border-radius: 10px;
        padding: 0.8rem 1rem;
        margin: 0.35rem 0;
        font-size: 0.85rem;
        color: #cbd5e1;
        transition: border-color 0.2s;
    }
    .paper-card:hover { border-color: #3b82f6; }
    .paper-tag {
        background: #1e3a5f;
        color: #60a5fa;
        padding: 0.1rem 0.5rem;
        border-radius: 4px;
        font-size: 0.72rem;
        font-weight: 700;
        margin-right: 0.4rem;
        font-family: 'JetBrains Mono', monospace;
    }

    /* ── Chunk expander ── */
    .chunk-text {
        background: #0d1b2a;
        border-left: 3px solid #334155;
        padding: 0.7rem 1rem;
        border-radius: 6px;
        font-size: 0.82rem;
        color: #94a3b8;
        font-family: 'JetBrains Mono', monospace;
        line-height: 1.6;
        white-space: pre-wrap;
    }
    .score-pill {
        background: #14532d;
        color: #86efac;
        padding: 0.1rem 0.5rem;
        border-radius: 10px;
        font-size: 0.75rem;
        font-weight: 600;
    }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] { background: #0b1120; }
    [data-testid="stSidebar"] * { color: #cbd5e1 !important; }

    /* ── Input field ── */
    .stTextArea textarea {
        background: #0f172a !important;
        color: #e2e8f0 !important;
        border: 1px solid #1e40af55 !important;
        font-family: 'Inter', sans-serif !important;
    }

    /* ── Button ── */
    .stButton > button {
        background: linear-gradient(135deg, #1d4ed8, #2563eb);
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        padding: 0.5rem 2rem;
        font-size: 0.95rem;
        transition: all 0.2s;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #2563eb, #3b82f6);
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(59,130,246,0.4);
    }

    /* ── Warning / info ── */
    .warn-box {
        background: #431407;
        border: 1px solid #9a3412;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        color: #fed7aa;
        font-size: 0.88rem;
    }
    .info-box {
        background: #0c1a2e;
        border: 1px solid #1e40af55;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        color: #93c5fd;
        font-size: 0.88rem;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# PIPELINE — cached singleton
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def get_pipeline(api_key: str) -> RAGPipeline:
    """Build / load the RAG pipeline once and cache it."""
    rag = RAGPipeline(api_key=api_key)
    rag.setup()
    return rag


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## ⚙️ Configuration")

    api_key = st.text_input(
        "Groq API Key",
        type     = "password",
        value    = os.environ.get("GROQ_API_KEY", ""),
        help     = "Your Groq API key. Get one free at console.groq.com",
        placeholder = "gsk_..."
    )

    top_k = st.slider(
        "Chunks to retrieve (top-k)",
        min_value = 3,
        max_value = 10,
        value     = 5,
        help      = "Number of text chunks retrieved from the papers per query",
    )

    show_chunks = st.toggle("Show retrieved chunks", value=False)
    show_prompt = st.toggle("Show full prompt",      value=False)

    st.markdown("---")
    st.markdown("### 📚 Indexed Papers")

    for p in PAPERS:
        st.markdown(
            f'<div class="paper-card">'
            f'<span class="paper-tag">{p["short"]}</span>'
            f'{p["title"]}'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown(
        '<div class="info-box">💡 Index is cached after first run. '
        'Subsequent queries are fast.</div>',
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# MAIN PANEL
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<div class="main-header">
    <h1>🕷️ SPML Research Paper QA</h1>
    <p>RAG pipeline over 7 foundational NLP / LLM papers — Transformers · BERT · GPT-3 · RAG · Sentence-BERT · LoRA · Llama 2</p>
</div>
""", unsafe_allow_html=True)

# ── Initialise pipeline ───────────────────────────────────────────────────────
if not api_key:
    st.markdown(
        '<div class="warn-box">⚠️  Enter your Groq API key in the sidebar to enable answer generation. '
        'Get a free key at <b>console.groq.com</b>. Retrieval still works without it.</div>',
        unsafe_allow_html=True,
    )

with st.spinner("🔧 Setting up pipeline (downloads papers + builds index on first run)…"):
    try:
        rag = get_pipeline(api_key)
        pipeline_ready = True
    except Exception as e:
        st.error(f"Pipeline setup failed: {e}")
        pipeline_ready = False

# ── Example queries ───────────────────────────────────────────────────────────
EXAMPLE_QUERIES = [
    "How does self-attention differ from recurrence?",
    "What problem does RAG solve?",
    "How does LoRA reduce training cost?",
    "Difference between BERT and GPT",
    "How does Llama 2 ensure safety?",
    "What is the role of the bottleneck in Sentence-BERT?",
    "Compare pre-training strategies across BERT, GPT-3, and Llama 2",
]

st.markdown("#### 💬 Ask a question about the papers")

col_q, col_ex = st.columns([3, 1])

with col_ex:
    selected_example = st.selectbox(
        "Or pick an example",
        ["— choose —"] + EXAMPLE_QUERIES,
        label_visibility="collapsed",
    )

with col_q:
    default_query = "" if selected_example == "— choose —" else selected_example
    query = st.text_area(
        "Question",
        value            = default_query,
        height           = 90,
        placeholder      = "e.g. How does self-attention work in Transformers?",
        label_visibility = "collapsed",
    )

ask_btn = st.button("🔍 Search & Answer", disabled=not pipeline_ready)


# ─────────────────────────────────────────────────────────────────────────────
# QUERY EXECUTION
# ─────────────────────────────────────────────────────────────────────────────

if ask_btn and query.strip():
    with st.spinner("🔎 Retrieving relevant chunks and generating answer…"):
        try:
            result = rag.query(query.strip(), top_k=top_k)
        except Exception as e:
            st.error(f"Query failed: {e}")
            result = None

    if result:
        # ── Answer ────────────────────────────────────────────────────────────
        st.markdown("### 🤖 Answer")
        st.markdown(
            f'<div class="answer-box">{result["answer"]}</div>',
            unsafe_allow_html=True,
        )

        # ── Sources ───────────────────────────────────────────────────────────
        st.markdown("#### 📌 Sources used")
        badges = "".join(
            f'<span class="source-badge">📄 {s["paper_short"]}'
            f' &nbsp; <span style="color:#64748b">score={s["score"]}</span></span>'
            for s in result["sources"]
        )
        st.markdown(badges, unsafe_allow_html=True)

        # ── Retrieved chunks (optional) ───────────────────────────────────────
        if show_chunks:
            st.markdown("#### 🗂️ Retrieved Chunks")
            for i, chunk in enumerate(result["chunks"], 1):
                with st.expander(
                    f"Chunk {i} — {chunk['paper_short']}  "
                    f"(score={chunk['score']:.4f})"
                ):
                    st.markdown(
                        f'<div class="chunk-text">{chunk["text"]}</div>',
                        unsafe_allow_html=True,
                    )

        # ── Full prompt (optional) ────────────────────────────────────────────
        if show_prompt:
            st.markdown("#### 🛠️ Full Prompt sent to Llama 3.3 (via Groq)")
            with st.expander("Show prompt"):
                st.code(result["prompt"], language="markdown")

elif ask_btn and not query.strip():
    st.warning("Please enter a question first.")


# ─────────────────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("---")
st.markdown(
    '<p style="text-align:center; color:#475569; font-size:0.8rem;">'
    'SPML Task 1 — Applied ML Domain &nbsp;·&nbsp; '
    'RAG Pipeline &nbsp;·&nbsp; '
    'Powered by Sentence-BERT + FAISS + Llama 3.3 (Groq)'
    '</p>',
    unsafe_allow_html=True,
)
