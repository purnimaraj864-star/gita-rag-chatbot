"""Tests for the Bhagavad Gita RAG Chatbot pipeline, retrieval, and HTTP API."""

import io
import json
import unittest

from gita_rag.chatbot import GitaChatbot
from gita_rag.config import Config
from gita_rag.pdf_ingest import is_legacy_sanskrit_line, load_or_build_corpus
from gita_rag.retriever import GitaRetriever
from gita_rag.server import GitaServerState, make_handler


class TestGitaRAGChatbot(unittest.TestCase):
    """End-to-end tests for PDF ingestion, hybrid retrieval, chatbot, and HTTP API."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = Config(api_key=None)
        cls.corpus = load_or_build_corpus(cls.cfg.pdf_path, cls.cfg.corpus_path)
        cls.retriever = GitaRetriever(cls.corpus)
        cls.chatbot = GitaChatbot(cls.retriever, cls.cfg)

    def test_legacy_sanskrit_filter(self) -> None:
        self.assertTrue(is_legacy_sanskrit_line("H$_©Ê`odm{YH$mañVo _m \\$bofw H$XmMZ Ÿ&"))
        self.assertTrue(is_legacy_sanskrit_line("_m H$_©\\$bhoVw^y©_m© Vo g“moo@ñËdH$_©{U Ÿ&& 47 &&"))
        self.assertFalse(
            is_legacy_sanskrit_line(
                "You only have the right to do your duty, and never to its fruits. (2.47)"
            )
        )
        self.assertFalse(
            is_legacy_sanskrit_line(
                "Sri Rayaru in GV states that ‘śāśvatam’ (eternal) refers to Vaikunta."
            )
        )

    def test_corpus_covers_all_18_chapters(self) -> None:
        verses = [c for c in self.corpus if c.chunk_type == "verse"]
        chapters = sorted({c.chapter for c in verses})
        self.assertEqual(chapters, list(range(1, 19)))
        self.assertGreaterEqual(len(verses), 600)

    def test_key_verses_cleanly_extracted(self) -> None:
        v247 = self.retriever.get_verse("2.47")
        self.assertIsNotNone(v247)
        self.assertIn("duty", v247.phrase.lower())
        self.assertIn("fruits", v247.phrase.lower())
        self.assertEqual(v247.page_start, 78)
        self.assertNotIn("&&", v247.phrase)

        v65 = self.retriever.get_verse("6.5")
        self.assertIsNotNone(v65)
        self.assertIn("mind", v65.phrase.lower())
        self.assertIn("friend", v65.phrase.lower())

        v1866 = self.retriever.get_verse("18.66")
        self.assertIsNotNone(v1866)
        self.assertIn("surrender", v1866.phrase.lower())

    def test_life_problem_retrieval_relevance(self) -> None:
        cases = [
            (
                "I am anxious about my exam results and afraid I might fail.",
                {"duty", "outcome", "outcomes", "fruits", "expectation", "expectations"},
            ),
            (
                "I feel lazy, unmotivated, and have a weak mind.",
                {"mind", "elevate", "friend", "enemy", "weak"},
            ),
            (
                "My mind is restless and distracted by desires, I cannot focus.",
                {"mind", "control", "meditation", "practice", "focus", "steady"},
            ),
            (
                "I lost someone I love and cannot stop grieving.",
                {"grief", "grieving", "soul", "eternal", "lament", "body"},
            ),
        ]
        for problem, expected_keywords in cases:
            with self.subTest(problem=problem):
                results = self.retriever.retrieve(problem, top_k=5)
                self.assertEqual(len(results), 5)
                combined_top_text = " ".join(r.chunk.phrase.lower() for r in results[:3])
                self.assertTrue(
                    any(kw in combined_top_text for kw in expected_keywords),
                    f"Expected one of {expected_keywords} in: {combined_top_text}",
                )

    def test_direct_verse_reference_retrieval(self) -> None:
        results = self.retriever.retrieve("What does verse 2.47 say about duty?", top_k=3)
        self.assertEqual(results[0].chunk.verse_ref, "2.47")

    def test_chatbot_response_structure_and_grounding(self) -> None:
        res = self.chatbot.ask("I am stressed about work outcomes and expectations.", top_k=4)
        self.assertEqual(res["mode"], "local-rag")
        self.assertTrue(res["resolving_phrase"])
        self.assertIn("Bhagavad Gita", res["reference"])
        self.assertIn("PDF Page", res["reference"])
        self.assertTrue(res["guidance"])
        self.assertTrue(res["actionable_step"])
        self.assertEqual(len(res["supporting_verses"]), 4)

        followup = self.chatbot.ask(
            "How can I stay steady?",
            history=[
                {"role": "user", "content": "I am stressed about work outcomes."},
                {"role": "assistant", "content": res["resolving_phrase"]},
            ],
        )
        self.assertTrue(followup["resolving_phrase"])

        with self.assertRaises(ValueError):
            self.chatbot.ask("   ")

    def test_http_handler_endpoints(self) -> None:
        state = GitaServerState(config=self.cfg)
        handler_cls = make_handler(state)

        def invoke(method: str, path: str, body_bytes: bytes = b"") -> tuple[int, bytes]:
            handler = handler_cls.__new__(handler_cls)
            handler.path = path
            handler.headers = {"Content-Length": str(len(body_bytes))}
            handler.rfile = io.BytesIO(body_bytes)
            handler.wfile = io.BytesIO()
            status_holder = {"code": 0}

            def send_response(code, message=None):
                status_holder["code"] = code

            handler.send_response = send_response
            handler.send_header = lambda k, v: None
            handler.end_headers = lambda: None
            handler.address_string = lambda: "127.0.0.1"

            if method == "GET":
                handler.do_GET()
            else:
                handler.do_POST()
            return status_holder["code"], handler.wfile.getvalue()

        status, body = invoke("GET", "/api/health")
        self.assertEqual(status, 200)
        health_data = json.loads(body.decode("utf-8"))
        self.assertEqual(health_data["status"], "ok")
        self.assertGreaterEqual(health_data["verse_count"], 600)

        status, body = invoke("GET", "/api/verse/2/47")
        self.assertEqual(status, 200)
        verse_data = json.loads(body.decode("utf-8"))
        self.assertEqual(verse_data["verse_ref"], "2.47")

        payload = json.dumps({"message": "I am angry because someone betrayed me."}).encode("utf-8")
        status, body = invoke("POST", "/api/chat", payload)
        self.assertEqual(status, 200)
        chat_data = json.loads(body.decode("utf-8"))
        self.assertTrue(chat_data["resolving_phrase"])
        self.assertGreaterEqual(len(chat_data["supporting_verses"]), 1)

        status, body = invoke("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("Bhagavad Gita Wisdom RAG", body.decode("utf-8"))


if __name__ == "__main__":
    unittest.main()
