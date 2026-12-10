"""Grounded Bhagavad Gita RAG Chatbot engine."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional
import urllib.error
import urllib.request

from .config import Config
from .retriever import GitaRetriever, RetrievalResult


SYSTEM_PROMPT = """You are a compassionate, wise Bhagavad Gita counselor grounded strictly in the provided Tirumala Tirupati Devasthanams Bhagavad Gita PDF passages.

When the user shares a life problem, dilemma, or emotional struggle:
1. Identify the SINGLE most relevant retrieved verse that directly resolves their issue.
2. Quote the exact guiding verse phrase verbatim from the retrieved PDF context (preserving its exact meaning and verse reference).
3. Explain clearly, warmly, and practically how this Gita teaching applies to and resolves their specific situation, using ONLY the retrieved verse phrases and commentaries (do NOT invent verses or cite chapters/verses outside the retrieved context).
4. Mention 1-2 supporting retrieved verses if helpful.

Respond in valid JSON with this exact schema:
{
  "primary_verse_ref": "e.g. 2.47",
  "resolving_phrase": "Exact verbatim English verse phrase from the retrieved PDF passage",
  "guidance": "Warm, practical 2-4 paragraph explanation directly addressing the user's life problem using the verse and its commentary",
  "actionable_step": "One concrete, practical mindset or action step inspired by the verse to apply today",
  "supporting_refs": ["e.g. 2.48", "6.5"]
}"""


def _extract_json_object(raw_text: str) -> Dict[str, Any]:
    """Parse JSON from Gemini output, stripping markdown code fences if present."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return json.loads(cleaned)


class GitaChatbot:
    """RAG Chatbot that resolves life problems using references from the Bhagavad Gita PDF."""

    def __init__(self, retriever: GitaRetriever, config: Optional[Config] = None):
        self.retriever = retriever
        self.config = config or Config()

    def ask(
        self,
        problem: str,
        history: Optional[List[Dict[str, str]]] = None,
        top_k: Optional[int] = None,
        api_key_override: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Retrieve relevant Gita verses for the life problem and return grounded resolution."""
        cleaned_problem = problem.strip()
        if not cleaned_problem:
            raise ValueError("Please describe your life problem or question.")

        k = top_k or self.config.top_k

        # Build retrieval query incorporating recent user context for multi-turn follow-ups
        retrieval_query = cleaned_problem
        if history:
            recent_user_msgs = [
                m.get("content", "").strip()
                for m in history[-4:]
                if m.get("role") == "user" and m.get("content", "").strip()
            ]
            if recent_user_msgs and len(cleaned_problem.split()) < 10:
                retrieval_query = f"{recent_user_msgs[-1]} {cleaned_problem}"

        results = self.retriever.retrieve(retrieval_query, top_k=k, verses_only=True)
        if not results:
            raise RuntimeError("No passages could be retrieved from the Gita corpus.")

        effective_key = (api_key_override or "").strip() or (
            self.config.api_key if self.config.has_api_key else None
        )

        mode = "local-rag"
        llm_error: Optional[str] = None
        parsed_llm: Optional[Dict[str, Any]] = None

        if effective_key and len(effective_key) > 10:
            try:
                parsed_llm = self._call_gemini(
                    problem=cleaned_problem,
                    results=results,
                    history=history or [],
                    api_key=effective_key,
                )
                mode = "gemini-rag"
            except Exception as exc:
                llm_error = str(exc)

        if parsed_llm:
            primary_ref = str(parsed_llm.get("primary_verse_ref") or results[0].chunk.verse_ref).strip()
            primary_result = next(
                (r for r in results if r.chunk.verse_ref == primary_ref),
                results[0],
            )
            primary_chunk = primary_result.chunk
            resolving_phrase = str(parsed_llm.get("resolving_phrase") or primary_chunk.phrase).strip()
            guidance = str(parsed_llm.get("guidance") or "").strip()
            actionable_step = str(parsed_llm.get("actionable_step") or "").strip()
        else:
            primary_result = results[0]
            primary_chunk = primary_result.chunk
            resolving_phrase = primary_chunk.phrase
            guidance, actionable_step = self._local_grounded_synthesis(
                problem=cleaned_problem,
                primary=primary_result,
                supporting=results[1:3],
            )

        reference_label = (
            f"Bhagavad Gita {primary_chunk.verse_ref} — "
            f"Chapter {primary_chunk.chapter}: {primary_chunk.chapter_title} "
            f"(PDF Page {primary_chunk.page_start})"
        )

        supporting_payload = []
        for r in results:
            c = r.chunk
            excerpt = c.commentary[:420].strip()
            if len(c.commentary) > 420:
                excerpt += "..."
            supporting_payload.append(
                {
                    "verse_ref": c.verse_ref,
                    "chapter": c.chapter,
                    "chapter_title": c.chapter_title,
                    "topic": c.topic,
                    "phrase": c.phrase,
                    "commentary_excerpt": excerpt,
                    "commentary": c.commentary,
                    "page_start": c.page_start,
                    "page_end": c.page_end,
                    "score": round(r.score, 4),
                    "matched_terms": r.matched_terms,
                }
            )

        return {
            "mode": mode,
            "llm_fallback_reason": llm_error,
            "resolving_phrase": resolving_phrase,
            "reference": reference_label,
            "actionable_step": actionable_step,
            "guidance": guidance,
            "primary_verse": supporting_payload[0] if primary_chunk == results[0].chunk else next(
                (s for s in supporting_payload if s["verse_ref"] == primary_chunk.verse_ref),
                supporting_payload[0],
            ),
            "supporting_verses": supporting_payload,
        }

    def _local_grounded_synthesis(
        self,
        problem: str,
        primary: RetrievalResult,
        supporting: List[RetrievalResult],
    ) -> tuple[str, str]:
        """Construct a clear, grounded resolution directly from the retrieved PDF verse & commentary."""
        c = primary.chunk
        commentary_sents = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+", c.commentary.replace("\n", " "))
            if s.strip()
        ]
        summary_commentary = " ".join(commentary_sents[:4]) if commentary_sents else c.phrase

        topic_intro = f" under the theme \"{c.topic}\"" if c.topic else ""
        para1 = (
            f"In Bhagavad Gita {c.verse_ref} (Chapter {c.chapter}: {c.chapter_title}{topic_intro}, "
            f"PDF p. {c.page_start}), Krishna directly addresses what you are facing: "
            f"\"{c.phrase}\""
        )
        para2 = (
            f"From the Tirumala Gita commentary on this verse: {summary_commentary}"
            if commentary_sents
            else "Reflect deeply on this teaching and separate what is within your sincere effort from outcomes outside your control."
        )

        supp_notes = []
        for s in supporting:
            sc = s.chunk
            supp_notes.append(f"Gita {sc.verse_ref} (p. {sc.page_start}): \"{sc.phrase}\"")
        para3 = (
            "Supporting verses from the text: " + " | ".join(supp_notes)
            if supp_notes
            else ""
        )

        guidance = "\n\n".join(p for p in (para1, para2, para3) if p)

        # Derive a crisp actionable takeaway directly from the primary verse phrase
        clean_phrase = re.sub(r"\s*\(\d{1,2}\.\d{1,2}(?:-\d{1,2})?\)\s*$", "", c.phrase).strip()
        actionable_step = (
            f"Apply Gita {c.verse_ref} today: Hold this phrase in mind — \"{clean_phrase}\" — "
            f"and act with calm sincerity without letting anxiety over outcomes disturb your peace."
        )
        return guidance, actionable_step

    def _call_gemini(
        self,
        problem: str,
        results: List[RetrievalResult],
        history: List[Dict[str, str]],
        api_key: str,
    ) -> Dict[str, Any]:
        """Send retrieved PDF passages and conversation context to Gemini API."""
        context_blocks = []
        for idx, r in enumerate(results, 1):
            c = r.chunk
            block = (
                f"[{idx}] Bhagavad Gita {c.verse_ref} | Chapter {c.chapter}: {c.chapter_title} "
                f"| PDF Page {c.page_start}\n"
                + (f"Topic: {c.topic}\n" if c.topic else "")
                + f"Exact Verse Phrase: {c.phrase}\n"
                + (f"PDF Commentary: {c.commentary[:1400]}\n" if c.commentary else "")
            )
            context_blocks.append(block)

        history_text = ""
        if history:
            turns = []
            for m in history[-6:]:
                role = "Seeker" if m.get("role") == "user" else "Gita Counselor"
                turns.append(f"{role}: {m.get('content', '')[:500]}")
            history_text = "RECENT CONVERSATION:\n" + "\n".join(turns) + "\n\n"

        user_prompt = (
            f"RETRIEVED BHAGAVAD GITA PDF PASSAGES:\n"
            + "\n---\n".join(context_blocks)
            + "\n\n"
            + history_text
            + f"SEEKER'S CURRENT LIFE PROBLEM:\n{problem}\n\n"
            + "Select the most resolving verse from the retrieved passages above, quote its exact phrase verbatim, and explain how it resolves their issue."
        )

        model = self.config.model_name
        if model.startswith("models/"):
            model = model[7:]

        url = f"{self.config.api_base_url}/models/{model}:generateContent?key={api_key}"
        payload = {
            "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": self.config.temperature,
                "maxOutputTokens": self.config.max_output_tokens,
                "responseMimeType": "application/json",
            },
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.config.request_timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            detail = err.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Gemini API HTTP {err.code}: {detail[:300]}") from err

        candidates = body.get("candidates") or []
        if not candidates:
            raise RuntimeError("Gemini API returned no candidates.")
        parts = candidates[0].get("content", {}).get("parts", [])
        raw_text = "".join(p.get("text", "") for p in parts)
        return _extract_json_object(raw_text)
