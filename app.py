import streamlit as st
from pathlib import Path
from dotenv import load_dotenv
import tempfile

load_dotenv()

from src.document_loader import load_pdf
from src.text_splitter import split_documents
from src.vector_store import add_documents, reset_collection
from src.rag_chain import answer
from src.config import CHUNK_SIZE, CHUNK_OVERLAP, TOP_K, SIMILARITY_THRESHOLD

UPLOAD_DIR = Path(tempfile.gettempdir()) / "rag_uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

st.set_page_config(page_title="AI Research Assistant", page_icon="📄", layout="wide")
st.title("📄 AI Research Assistant")

# Here's the sidebar code because it looks nicer with a sidebar and more professional
with st.sidebar:
    st.header("⚙️ Settings")

    uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

    chunk_size = st.slider("Chunk size (chars)", 500, 2000, CHUNK_SIZE, step=100)
    top_k = st.slider("Top-K results", 1, 10, TOP_K)
    sim_threshold = st.slider("Similarity threshold", 0.0, 1.0, SIMILARITY_THRESHOLD, step=0.05)

    if uploaded_file:
        if st.button("Process PDF", type="primary"):
            with st.spinner("Ingesting PDF…"):
                save_path = UPLOAD_DIR / uploaded_file.name
                save_path.write_bytes(uploaded_file.getvalue())

                docs = load_pdf(str(save_path))
                chunks = split_documents(docs, chunk_size=chunk_size, chunk_overlap=CHUNK_OVERLAP)

                reset_collection()
                add_documents(chunks)

                st.session_state["pdf_loaded"] = True
                st.session_state["pdf_name"] = uploaded_file.name
                st.session_state["history"] = []

            st.success(f"✅ {len(chunks)} chunks loaded from **{uploaded_file.name}**")

    st.divider()
    st.caption("Embeddings: all-MiniLM-L6-v2 (local)\nLLM: Gemini 1.5 Flash (set API key in .env)")

# ── Here are my session state defaults ──────────────
if "history" not in st.session_state:
    st.session_state["history"] = []
if "pdf_loaded" not in st.session_state:
    st.session_state["pdf_loaded"] = False

# ── Main chat area, this is the huge block on the screen it's blank before you start chat at first
if not st.session_state["pdf_loaded"]:
    st.info("👆 Upload and process a PDF using the sidebar to get started.")
    st.stop()

st.caption(f"Chatting with: **{st.session_state.get('pdf_name', 'document')}**")

# Replay conversation history
for exchange in st.session_state["history"]:
    with st.chat_message("user"):
        st.write(exchange["question"])
    with st.chat_message("assistant"):
        st.write(exchange["answer"])
        if exchange.get("sources"):
            with st.expander("📎 Sources"):
                for src in exchange["sources"]:
                    st.write(f"- **{src['source']}** · Page {src['page']} · score {src['score']:.3f}")

# New question
user_question = st.chat_input("Ask a question about your document…")
if user_question:
    with st.chat_message("user"):
        st.write(user_question)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving & generating…"):
            result = answer(
                question=user_question,
                history=st.session_state["history"],
                top_k=top_k,
                similarity_threshold=sim_threshold,
            )
        st.write(result["answer"])
        if result["sources"]:
            with st.expander("📎 Sources"):
                for src in result["sources"]:
                    st.write(f"- **{src['source']}** · Page {src['page']} · score {src['score']:.3f}")

    st.session_state["history"].append({
        "question": user_question,
        "answer": result["answer"],
        "sources": result["sources"],
    })
