#!/usr/bin/env python3
"""Interactive and one-shot CLI for the Bhagavad Gita RAG Chatbot."""

from __future__ import annotations

import argparse
import sys

from gita_rag.chatbot import GitaChatbot
from gita_rag.config import Config
from gita_rag.pdf_ingest import build_and_save_corpus, load_or_build_corpus
from gita_rag.retriever import GitaRetriever


def print_response(res: dict) -> None:
    print("\n" + "=" * 72)
    print(f"REFERENCE : {res['reference']}")
    print(f"MODE      : {res['mode']}")
    print("-" * 72)
    print(f"GITA PHRASE:\n  \"{res['resolving_phrase']}\"")
    print("-" * 72)
    print(f"HOW IT RESOLVES YOUR ISSUE:\n{res['guidance']}")
    if res.get("actionable_step"):
        print("-" * 72)
        print(f"TODAY'S STEP:\n  {res['actionable_step']}")
    print("-" * 72)
    print("RETRIEVED SUPPORTING VERSES:")
    for item in res.get("supporting_verses", []):
        print(f"  * [{item['verse_ref']}] (p.{item['page_start']}, score={item['score']}): {item['phrase']}")
    print("=" * 72 + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Bhagavad Gita RAG Chatbot — seek guiding Gita phrases for life problems."
    )
    parser.add_argument("--query", "-q", type=str, help="Ask a single life problem and exit.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of verses to retrieve (default: 5).")
    parser.add_argument("--reindex", action="store_true", help="Rebuild corpus index from PDF before running.")
    parser.add_argument("--serve", action="store_true", help="Launch the web chatbot UI server instead of CLI.")
    parser.add_argument("--port", type=int, default=8080, help="Web server port when using --serve.")
    args = parser.parse_args()

    cfg = Config()
    if args.reindex:
        print(f"Re-ingesting {cfg.pdf_path}...")
        chunks = build_and_save_corpus(cfg.pdf_path, cfg.corpus_path)
    else:
        chunks = load_or_build_corpus(cfg.pdf_path, cfg.corpus_path)

    if args.serve:
        from gita_rag.server import run_server

        run_server(port=args.port, config=cfg)
        return 0

    retriever = GitaRetriever(chunks)
    bot = GitaChatbot(retriever, cfg)

    if args.query:
        res = bot.ask(args.query, top_k=args.top_k)
        print_response(res)
        return 0

    print("\nBhagavad Gita RAG Counselor (grounded in Tirumala Bhagavad Gita PDF)")
    print(f"Indexed {sum(1 for c in chunks if c.chunk_type == 'verse')} verses across 18 chapters.")
    print(f"Synthesis mode: {'Gemini RAG (' + cfg.model_name + ')' if cfg.has_api_key else 'Local Grounded RAG'}")
    print("Share any life problem or dilemma below. Type 'exit' or 'quit' to stop.\n")

    history = []
    while True:
        try:
            user_input = input("Your life problem > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nPeace be with you.")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit", "q"}:
            print("Peace be with you.")
            break

        res = bot.ask(user_input, history=history, top_k=args.top_k)
        print_response(res)
        history.append({"role": "user", "content": user_input})
        history.append({"role": "assistant", "content": res["resolving_phrase"] + "\n" + res["guidance"]})

    return 0


if __name__ == "__main__":
    sys.exit(main())
