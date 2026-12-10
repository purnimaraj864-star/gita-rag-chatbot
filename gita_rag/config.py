"""Configuration management for the Bhagavad Gita RAG Chatbot."""

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Optional


PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PACKAGE_DIR.parent
WORKSPACE_DIR = PROJECT_DIR.parent


def load_env_file(env_path: Optional[Path] = None) -> None:
    """Lightweight .env loader without external dependencies."""
    candidates = (
        [env_path]
        if env_path is not None
        else [
            Path.cwd() / ".env",
            PROJECT_DIR / ".env",
            WORKSPACE_DIR / ".env",
        ]
    )

    for candidate in candidates:
        if candidate and candidate.exists() and candidate.is_file():
            try:
                for raw_line in candidate.read_text(encoding="utf-8").splitlines():
                    line = raw_line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    key, val = line.split("=", 1)
                    key = key.strip()
                    val = val.strip().strip("\"'")
                    if key and key not in os.environ:
                        os.environ[key] = val
            except OSError:
                pass
            break


@dataclass
class Config:
    """Runtime configuration for ingestion, retrieval, and generation."""

    pdf_path: Path = PROJECT_DIR / "data" / "The_Bhagavad_Gita.pdf"
    corpus_path: Path = PROJECT_DIR / "data" / "gita_corpus.json"
    static_dir: Path = PROJECT_DIR / "static"
    api_key: Optional[str] = None
    model_name: str = "gemini-2.5-flash"
    embedding_model: str = "gemini-embedding-001"
    api_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    temperature: float = 0.2
    max_output_tokens: int = 1200
    request_timeout: float = 30.0
    top_k: int = 5

    def __post_init__(self) -> None:
        load_env_file()
        if not self.api_key:
            self.api_key = (
                os.getenv("GEMINI_API_KEY")
                or os.getenv("GOOGLE_API_KEY")
                or os.getenv("GOOGLE_GENAI_API_KEY")
            )
        env_model = os.getenv("GEMINI_MODEL")
        if env_model:
            self.model_name = env_model.strip()

    @property
    def has_api_key(self) -> bool:
        return bool(
            self.api_key
            and len(self.api_key.strip()) > 10
            and self.api_key.strip() != "your_gemini_api_key_here"
        )
