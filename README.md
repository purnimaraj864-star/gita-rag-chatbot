# Bhagavad Gita RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot grounded in the Tirumala Tirupati Devasthanams (TTD) **The Bhagavad Gita** PDF (`The_Bhagavad_Gita.pdf`), designed to help users share real-life problems and receive the exact **guiding Gita verse phrase**, **chapter & verse reference**, **PDF page citation**, and **grounded resolution**.

## Features

- **Verse-Aware PDF Ingestion (`gita_rag/pdf_ingest.py`)**: Extracts clean text from all 447 pages of the TTD Bhagavad Gita PDF, filters out legacy KrutiDev glyph noise, and segments 664 verse chunks + 37 chapter/intro summaries across all 18 chapters with exact PDF page citations.
- **Hybrid RAG Retriever (`gita_rag/retriever.py`)**: Combines BM25, TF-IDF cosine similarity (`numpy`), phrase-level boosting, and life-problem concept expansion (mapping anxiety, failure, betrayal, anger, grief, procrastination, distraction, and moral dilemmas to Gita teachings).
- **Grounded Counselor (`gita_rag/chatbot.py`)**:
  - Works **out-of-the-box without an API key** (`local-rag` mode) using deterministic grounded synthesis from retrieved verse phrases & TTD commentaries.
  - Automatically upgrades to **Gemini (`gemini-2.5-flash`)** when `GEMINI_API_KEY` is configured in `.env`, environment variables, or the Web UI settings drawer.
- **Web Chat UI & CLI**: Clean, responsive web interface (`gita_rag/server.py` + `static/index.html`) and interactive CLI (`cli.py`).

## Quick Start

```bash
cd gita-rag-chatbot

# Run the web chatbot UI (http://127.0.0.1:8080)
python3 cli.py --serve --port 8080

# Or ask via CLI
python3 cli.py --query "I am anxious about my exam results and afraid of failing"

# Or start interactive CLI chat
python3 cli.py
```

### Optional: Enable Gemini Synthesis

Set `GEMINI_API_KEY` in `.env` or your shell environment (or enter it in the Web UI Settings panel):

```bash
export GEMINI_API_KEY="your-key-here"
python3 cli.py --serve --port 8080
```

## Running Tests

```bash
cd gita-rag-chatbot
pytest
```
