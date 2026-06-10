#!/usr/bin/env python3
"""
End-to-end pipeline test.
Run from the project root: python test_pipeline.py
This is really just for me to test it as I go even if I don't have API keys yet
Tests Phases 1-3 sequentially. Just creates a temporary PDF with real content,
then cleans it up. Like  I said the LLM step is skipped if API_KEY_FOR_MODEL is unset 
that;s normal during early development.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from dotenv import load_dotenv
load_dotenv()

PASS = "  [PASS]"
FAIL = "  [FAIL]"
TEST_PDF = Path("_test_sample.pdf")


# ── PDF creation ──────────────────────────────────────────────────────────────

def create_test_pdf() -> None:
    from fpdf import FPDF

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)

    pdf.add_page()
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 10, "AI Research Assistant - Test Document", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=12)
    pdf.multi_cell(0, 8,
        "Machine learning is a subset of artificial intelligence. "
        "Neural networks are loosely inspired by biological neurons in the brain. "
        "Deep learning uses multiple stacked layers of neural networks to learn "
        "hierarchical representations of data. "
        "Supervised learning requires labeled training examples. "
        "Unsupervised learning discovers hidden structure in unlabeled data.",
    )

    pdf.add_page()
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 10, "Page 2 - Vector Databases and RAG", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=12)
    pdf.multi_cell(0, 8,
        "RAG stands for Retrieval-Augmented Generation. "
        "Vector databases store high-dimensional embeddings for fast similarity search. "
        "ChromaDB is an open-source vector database optimised for embeddings. "
        "Sentence transformers convert raw text into dense semantic vectors. "
        "The all-MiniLM-L6-v2 model produces 384-dimensional embeddings and is both "
        "fast and accurate for many retrieval tasks.",
    )

    pdf.output(str(TEST_PDF))
    print(f"  Created test PDF: {TEST_PDF}")


# ── phase tests ───────────────────────────────────────────────────────────────

def test_phase1() -> list:
    print("\n=== Phase 1: Document Loading & Chunking ===")
    from src.document_loader import load_pdf
    from src.text_splitter import split_documents

    docs = load_pdf(str(TEST_PDF))
    assert len(docs) >= 1, "Should load at least 1 page"
    print(f"{PASS} Loaded {len(docs)} page(s)")

    chunks = split_documents(docs)
    assert len(chunks) >= 1, "Should produce at least 1 chunk"
    print(f"{PASS} Split into {len(chunks)} chunk(s)")

    print("\n  First 3 chunks preview:")
    for i, chunk in enumerate(chunks[:3]):
        page = chunk.metadata.get("page", "?")
        preview = chunk.page_content[:90].replace("\n", " ")
        print(f"    [{i+1}] page={page} | {preview}…")

    return chunks


def test_phase2(chunks: list) -> None:
    print("\n=== Phase 2: Embeddings & Vector Storage ===")
    from src.embeddings import embed_text
    from src.vector_store import add_documents, query, reset_collection

    vec = embed_text("machine learning")
    assert len(vec) == 384, f"Expected 384 dims, got {len(vec)}"
    print(f"{PASS} Embedding dimension: {len(vec)}")

    reset_collection()
    add_documents(chunks)
    print(f"{PASS} Stored {len(chunks)} chunks in ChromaDB")

    question = "What is machine learning?"
    results = query(question, top_k=3)
    assert len(results) > 0, "Query returned no results"
    print(f"{PASS} Query returned {len(results)} chunk(s)")

    print(f"\n  Query: '{question}'")
    for r in results:
        score = r.metadata.get("score", 0)
        page = r.metadata.get("page", "?")
        preview = r.page_content[:80].replace("\n", " ")
        print(f"    score={score:.3f} page={page} | {preview}…")


def test_phase3() -> None:
    print("\n=== Phase 3: RAG Chain (generation) ===")
    from src.rag_chain import answer

    result = answer("What is RAG?", top_k=3)
    assert "answer" in result
    assert "sources" in result
    assert "chunks" in result
    print(f"{PASS} RAG chain returned a result")
    print(f"\n  Answer:\n    {result['answer'][:300]}")
    print(f"\n  Sources: {result['sources']}")


# ── main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 55)
    print("  RAG Pipeline End-to-End Test")
    print("=" * 55)

    try:
        print("\nCreating test PDF…")
        create_test_pdf()

        chunks = test_phase1()
        test_phase2(chunks)
        test_phase3()

        print("\n" + "=" * 55)
        print("  All phases passed.")
        print("  Next step: add your Gemini key to .env and run")
        print("  `streamlit run app.py` to launch the UI.")
        print("=" * 55)

    except Exception as exc:
        print(f"\n{FAIL} {exc}")
        raise

    finally:
        if TEST_PDF.exists():
            TEST_PDF.unlink()
            print("\n  Cleaned up test PDF.")
