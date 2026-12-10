"""Lightweight HTTP server and REST API for the Bhagavad Gita RAG Chatbot."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
from typing import Any, Dict, Optional
from urllib.parse import urlparse

from .chatbot import GitaChatbot
from .config import Config
from .pdf_ingest import load_or_build_corpus
from .retriever import GitaRetriever


class GitaServerState:
    """Shared corpus, retriever, and chatbot state for HTTP handlers."""

    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self.chunks = load_or_build_corpus(self.config.pdf_path, self.config.corpus_path)
        self.retriever = GitaRetriever(self.chunks)
        self.chatbot = GitaChatbot(self.retriever, self.config)
        self.verse_count = sum(1 for c in self.chunks if c.chunk_type == "verse")
        self.summary_count = sum(1 for c in self.chunks if c.chunk_type == "summary")
        self.chapters = sorted({c.chapter for c in self.chunks if c.chunk_type == "verse"})


def make_handler(state: GitaServerState):
    """Create an HTTP request handler bound to the shared server state."""

    index_html_path = state.config.static_dir / "index.html"

    class GitaRequestHandler(BaseHTTPRequestHandler):
        server_version = "GitaRAGServer/1.0"

        def log_message(self, fmt: str, *args: Any) -> None:
            # Keep console logs concise
            print(f"[GitaRAG] {self.address_string()} - {fmt % args}")

        def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, path: Path, content_type: str) -> None:
            if not path.exists():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "UI asset not found"})
                return
            data = path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path in ("/", "/index.html"):
                self._send_file(index_html_path, "text/html; charset=utf-8")
                return

            if path == "/api/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "pdf_source": state.config.pdf_path.name,
                        "total_chunks": len(state.chunks),
                        "verse_count": state.verse_count,
                        "summary_count": state.summary_count,
                        "chapters": state.chapters,
                        "gemini_configured": state.config.has_api_key,
                        "model": state.config.model_name if state.config.has_api_key else "local-rag",
                    },
                )
                return

            verse_match = re.match(r"^/api/verse/(\d{1,2})/(\d{1,2}(?:-\d{1,2})?)$", path)
            if verse_match:
                ref = f"{verse_match.group(1)}.{verse_match.group(2)}"
                chunk = state.retriever.get_verse(ref)
                if not chunk:
                    self._send_json(
                        HTTPStatus.NOT_FOUND,
                        {"error": f"Verse {ref} was not found in the indexed PDF."},
                    )
                    return
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "verse_ref": chunk.verse_ref,
                        "chapter": chunk.chapter,
                        "chapter_title": chunk.chapter_title,
                        "topic": chunk.topic,
                        "phrase": chunk.phrase,
                        "commentary": chunk.commentary,
                        "page_start": chunk.page_start,
                        "page_end": chunk.page_end,
                    },
                )
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path != "/api/chat":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return

            try:
                content_len = int(self.headers.get("Content-Length", "0"))
                if content_len <= 0 or content_len > 200_000:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid request body size."})
                    return
                raw = self.rfile.read(content_len)
                data = json.loads(raw.decode("utf-8"))
            except Exception:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Malformed JSON payload."})
                return

            message = str(data.get("message", "")).strip()
            if not message:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Please describe your life problem."})
                return

            history = data.get("history") or []
            top_k = data.get("top_k")
            api_key = data.get("api_key")

            try:
                response = state.chatbot.ask(
                    problem=message,
                    history=history if isinstance(history, list) else [],
                    top_k=int(top_k) if top_k else None,
                    api_key_override=str(api_key) if api_key else None,
                )
                self._send_json(HTTPStatus.OK, response)
            except ValueError as err:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(err)})
            except Exception as err:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(err)})

    return GitaRequestHandler


def run_server(host: str = "127.0.0.1", port: int = 8080, config: Optional[Config] = None) -> None:
    """Start the Gita RAG Chatbot HTTP server."""
    state = GitaServerState(config=config)
    httpd = ThreadingHTTPServer((host, port), make_handler(state))
    print(
        f"Bhagavad Gita RAG Chatbot running at http://{host}:{port} "
        f"({state.verse_count} verses indexed across {len(state.chapters)} chapters)"
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
        httpd.server_close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run the Bhagavad Gita RAG Chatbot web server.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")
    args = parser.parse_args()
    run_server(host=args.host, port=args.port)
