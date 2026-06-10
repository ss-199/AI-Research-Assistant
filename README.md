---
title: AI Research Assistant
emoji: 📄
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# AI Research Assistant

A RAG (Retrieval-Augmented Generation) pipeline that lets you upload any PDF and have a conversation with it. Ask questions and get answers grounded in the document, with page-level citations showing exactly where each answer came from.

## What it does

Upload a PDF through the web interface, then ask questions in plain English. The app retrieves the most relevant passages from the document, passes them as context to an LLM, and returns an answer that cites the source pages. It maintains conversation memory so follow-up questions work naturally.

## Tech stack

- **Embeddings** — `all-MiniLM-L6-v2` via `sentence-transformers`. Runs fully locally, no API key required, no cost.
- **Vector database** — ChromaDB, persisted on disk. Stores and retrieves document chunks using cosine similarity.
- **LLM** — Google Gemini 2.5 Flash via the Gemini API (free tier, no credit card needed).
- **Orchestration** — LangChain for the RAG chain, prompt building, and conversation memory.
- **UI** — Streamlit.

## Project structure

Files are organised by responsibility:

```
ai-research-assistant/
├── app.py                  ← Streamlit web UI (entry point)
├── requirements.txt        ← All dependencies
├── .env.example            ← Template showing which environment variables are needed
└── src/
    ├── config.py           ← Central settings (chunk size, model names, paths)
    ├── document_loader.py  ← PDF ingestion — reads pages into Document objects
    ├── text_splitter.py    ← Splits pages into overlapping chunks
    ├── embeddings.py       ← Converts text to 384-dimensional vectors (local model)
    ├── vector_store.py     ← ChromaDB operations (store, query, reset)
    ├── llm.py              ← Gemini API wrapper
    └── rag_chain.py        ← Full RAG pipeline — retrieval, prompt assembly, generation
```

## Setup

**Requirements:** Python 3.10+

**1. Clone the repo and install dependencies**

```bash
git clone https://github.com/your-username/ai-research-assistant.git
cd ai-research-assistant
pip install -r requirements.txt
```

**2. Get a free Gemini API key**

Go to [aistudio.google.com](https://aistudio.google.com), sign in with a Google account, and click **Get API key → Create API key in new project**. No credit card required.

**3. Add your API key**

Copy `.env.example` to `.env` and paste your key:

```bash
cp .env.example .env
```

Open `.env` and set:

```
API_KEY_FOR_MODEL=your_key_here
```

**4. Run the app**

```bash
python -m streamlit run app.py
```

Opens at `http://localhost:8501`.

## Usage

1. Upload a PDF using the sidebar
2. Click **Process PDF** — the document is chunked, embedded, and stored
3. Type a question in the chat input
4. Answers appear with a **Sources** section showing the page numbers used

Use the sidebar sliders to tune retrieval:
- **Chunk size** — how many characters per chunk (smaller = more precise retrieval)
- **Top-K** — how many chunks to retrieve per question
- **Similarity threshold** — minimum relevance score for a chunk to be included

## Running the tests

```bash
python test_pipeline.py
```

Creates a temporary two-page PDF, runs all three pipeline phases (loading, embedding, generation), prints PASS/FAIL for each, and cleans up.
