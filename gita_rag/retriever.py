"""Hybrid RAG retriever for the Bhagavad Gita PDF corpus."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import re
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from .pdf_ingest import GitaChunk


STOPWORDS: Set[str] = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "as", "at", "be", "because", "been", "before", "being", "below",
    "between", "both", "but", "by", "can", "could", "did", "do", "does", "doing",
    "down", "during", "each", "few", "for", "from", "further", "had", "has",
    "have", "having", "he", "her", "here", "hers", "herself", "him", "himself",
    "his", "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just",
    "me", "more", "most", "my", "myself", "no", "nor", "not", "now", "of", "off",
    "on", "once", "only", "or", "other", "our", "ours", "ourselves", "out",
    "over", "own", "same", "she", "should", "so", "some", "such", "than", "that",
    "the", "their", "theirs", "them", "themselves", "then", "there", "these",
    "they", "this", "those", "through", "to", "too", "under", "until", "up",
    "very", "was", "we", "were", "what", "when", "where", "which", "while",
    "who", "whom", "why", "will", "with", "would", "you", "your", "yours",
    "yourself", "yourselves", "im", "ive", "dont", "cant", "wont", "feel", "feeling",
    "life", "problem", "issue", "help", "please", "really", "very", "much", "lot",
}

# Maps everyday life-problem words to core philosophical concepts in the Gita PDF
LIFE_PROBLEM_EXPANSIONS: Dict[str, List[str]] = {
    "anxious": ["fear", "worry", "mind", "steady", "equanimity", "peace", "expectation", "fruit"],
    "anxiety": ["fear", "worry", "mind", "steady", "equanimity", "peace", "expectation", "fruit"],
    "worry": ["fear", "grief", "expectation", "duty", "fruit", "surrender", "peace"],
    "worried": ["fear", "grief", "expectation", "duty", "fruit", "surrender", "peace"],
    "stress": ["equanimity", "mind", "calm", "duty", "expectation", "peace", "steady"],
    "stressed": ["equanimity", "mind", "calm", "duty", "expectation", "peace", "steady"],
    "panic": ["fear", "mind", "steady", "calm", "surrender", "control"],
    "overwhelm": ["duty", "calm", "steady", "mind", "surrender", "equanimity"],
    "overwhelmed": ["duty", "calm", "steady", "mind", "surrender", "equanimity"],
    "afraid": ["fear", "courage", "soul", "eternal", "surrender", "protect"],
    "fear": ["fearless", "courage", "soul", "eternal", "surrender", "steady"],
    "fail": ["duty", "fruit", "outcome", "result", "expectation", "equanimity", "effort"],
    "failure": ["duty", "fruit", "outcome", "result", "expectation", "equanimity", "success"],
    "exam": ["duty", "fruit", "outcome", "expectation", "effort", "focus", "mind"],
    "career": ["duty", "action", "karma", "prescribed", "expectation", "effort", "work"],
    "job": ["duty", "action", "work", "prescribed", "expectation", "fruit", "effort"],
    "work": ["duty", "action", "karma", "offering", "expectation", "fruit"],
    "promotion": ["fruit", "expectation", "reward", "duty", "equanimity", "success"],
    "money": ["wealth", "greed", "material", "transient", "content", "desire"],
    "rich": ["wealth", "greed", "material", "charity", "attachment"],
    "poor": ["wealth", "content", "material", "transient", "endure"],
    "angry": ["anger", "wrath", "lust", "greed", "delusion", "enemy", "calm", "restraint"],
    "anger": ["wrath", "lust", "greed", "delusion", "enemy", "calm", "forgive", "restraint"],
    "hate": ["hatred", "envy", "enemy", "equal", "compassion", "friend"],
    "betray": ["enemy", "friend", "equal", "compassion", "forgive", "detachment", "calm"],
    "betrayed": ["enemy", "friend", "equal", "compassion", "forgive", "detachment", "calm"],
    "revenge": ["anger", "hatred", "forgive", "equal", "enemy", "peace"],
    "sad": ["grief", "sorrow", "lament", "mind", "elevate", "peace", "soul"],
    "depressed": ["grief", "misery", "weak", "mind", "elevate", "friend", "enemy", "lament"],
    "depression": ["grief", "misery", "weak", "mind", "elevate", "friend", "enemy", "lament"],
    "hopeless": ["elevate", "mind", "weak", "surrender", "lament", "courage", "duty"],
    "grief": ["lament", "sorrow", "soul", "eternal", "body", "impermanent", "death"],
    "loss": ["grief", "impermanent", "transient", "endure", "pleasure", "pain", "soul"],
    "death": ["soul", "eternal", "body", "clothes", "indestructible", "lament", "grief"],
    "died": ["soul", "eternal", "body", "indestructible", "lament", "grief"],
    "breakup": ["attachment", "desire", "grief", "pleasure", "pain", "equanimity", "endure"],
    "heartbreak": ["attachment", "desire", "grief", "pleasure", "pain", "equanimity", "endure"],
    "lonely": ["friend", "heart", "resides", "devotion", "equal", "companion"],
    "lazy": ["inaction", "tamas", "duty", "action", "elevate", "discipline", "effort"],
    "procrastinate": ["inaction", "tamas", "duty", "action", "elevate", "discipline", "effort"],
    "unmotivated": ["duty", "elevate", "mind", "action", "inaction", "purpose", "effort"],
    "tired": ["tamas", "moderation", "sleep", "food", "discipline", "mind"],
    "confused": ["delusion", "duty", "dharma", "intellect", "wisdom", "discriminate", "doubt"],
    "confusion": ["delusion", "duty", "dharma", "intellect", "wisdom", "discriminate", "doubt"],
    "decision": ["duty", "dharma", "intellect", "wisdom", "doubt", "discriminate"],
    "dilemma": ["duty", "dharma", "delusion", "doubt", "discriminate", "right"],
    "doubt": ["faith", "knowledge", "wisdom", "intellect", "discriminate", "peace"],
    "guilt": ["sin", "liberate", "surrender", "offering", "pure", "knowledge"],
    "regret": ["lament", "past", "surrender", "duty", "action", "liberate"],
    "ego": ["doer", "pride", "arrogant", "humility", "surrender", "gunas", "attributes"],
    "proud": ["pride", "ego", "humility", "doer", "demonic", "divine"],
    "jealous": ["envy", "hatred", "equal", "content", "compare", "friend"],
    "jealousy": ["envy", "hatred", "equal", "content", "compare", "friend"],
    "envy": ["hatred", "equal", "content", "friend", "enemy"],
    "distracted": ["mind", "restless", "practice", "detachment", "meditation", "senses", "control"],
    "focus": ["mind", "restless", "practice", "meditation", "steady", "one-pointed"],
    "addiction": ["senses", "desire", "lust", "restraint", "control", "taste", "steady"],
    "temptation": ["senses", "desire", "lust", "restraint", "control", "mind"],
    "desire": ["lust", "craving", "senses", "anger", "peace", "ocean", "satisfaction"],
    "comparison": ["equal", "duty", "own", "swadharma", "superior"],
    "purpose": ["duty", "dharma", "action", "karma", "offering", "service"],
    "peace": ["tranquil", "calm", "equanimity", "desire", "mind", "surrender"],
    "relationship": ["friend", "enemy", "equal", "compassion", "love", "hatred", "harmony"],
    "family": ["attachment", "duty", "compassion", "equal", "relationship"],
    "burnout": ["moderation", "balance", "yoga", "equanimity", "expectation", "rest"],
}


def _light_stem(token: str) -> str:
    """Simple, deterministic English suffix stemmer for retrieval normalization."""
    if len(token) <= 4:
        return token
    for suffix in ("ation", "ment", "ness", "ings", "ing", "ies", "ied", "ful", "less", "ous", "ed", "ly", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            if suffix == "ies" or suffix == "ied":
                return token[: -len(suffix)] + "y"
            return token[: -len(suffix)]
    return token


def tokenize(text: str) -> List[str]:
    """Tokenize text into stemmed content terms."""
    raw = re.findall(r"[a-z0-9]+", text.lower())
    return [_light_stem(t) for t in raw if t not in STOPWORDS and len(t) > 1]


def expand_query_tokens(query: str) -> Tuple[List[str], List[str]]:
    """Return (primary_tokens, expanded_concept_tokens) for a user life problem."""
    raw_words = re.findall(r"[a-z0-9]+", query.lower())
    primary = [_light_stem(w) for w in raw_words if w not in STOPWORDS and len(w) > 1]

    expanded: List[str] = []
    for w in raw_words:
        if w in LIFE_PROBLEM_EXPANSIONS:
            for concept in LIFE_PROBLEM_EXPANSIONS[w]:
                expanded.append(_light_stem(concept))
    return primary, expanded


@dataclass
class RetrievalResult:
    """A single retrieved chunk with its combined relevance score."""

    chunk: GitaChunk
    score: float
    bm25_score: float
    cosine_score: float
    matched_terms: List[str]


class GitaRetriever:
    """Hybrid BM25 + TF-IDF Cosine + Life-Problem Concept Retriever over Gita chunks."""

    def __init__(self, chunks: List[GitaChunk]):
        if not chunks:
            raise ValueError("Cannot initialize GitaRetriever with empty chunks.")
        self.chunks: List[GitaChunk] = chunks
        self.n_docs = len(chunks)

        # Tokenize phrase+topic (high signal) and full text separately
        self._phrase_tokens: List[List[str]] = []
        self._doc_tokens: List[List[str]] = []
        self._doc_tf: List[Counter] = []
        self._df: Counter = Counter()

        for chunk in chunks:
            p_toks = tokenize(f"{chunk.topic} {chunk.phrase}")
            c_toks = tokenize(chunk.commentary)
            # Boost phrase+topic terms by weighting them twice in document representation
            combined = p_toks + p_toks + c_toks
            if not combined:
                combined = tokenize(chunk.text)
            self._phrase_tokens.append(p_toks)
            self._doc_tokens.append(combined)
            tf = Counter(combined)
            self._doc_tf.append(tf)
            for term in tf.keys():
                self._df[term] += 1

        self._avgdl = sum(len(toks) for toks in self._doc_tokens) / max(1, self.n_docs)

        # Build IDF lookup and L2-normalized TF-IDF matrix for fast cosine similarity
        self._vocab: Dict[str, int] = {term: idx for idx, term in enumerate(self._df.keys())}
        self._idf: Dict[str, float] = {
            term: math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1.0)
            for term, df in self._df.items()
        }
        self._tfidf_idf: Dict[str, float] = {
            term: math.log((self.n_docs + 1.0) / (df + 1.0)) + 1.0
            for term, df in self._df.items()
        }

        vocab_size = len(self._vocab)
        matrix = np.zeros((self.n_docs, vocab_size), dtype=np.float32)
        for doc_idx, tf in enumerate(self._doc_tf):
            for term, count in tf.items():
                col = self._vocab[term]
                matrix[doc_idx, col] = (1.0 + math.log(count)) * self._tfidf_idf[term]
            norm = float(np.linalg.norm(matrix[doc_idx]))
            if norm > 0:
                matrix[doc_idx] /= norm
        self._doc_matrix = matrix

    def _bm25_scores(self, query_weights: Dict[str, float], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
        scores = np.zeros(self.n_docs, dtype=np.float64)
        for doc_idx, tf in enumerate(self._doc_tf):
            dl = len(self._doc_tokens[doc_idx])
            if dl == 0:
                continue
            denom_norm = k1 * (1.0 - b + b * (dl / self._avgdl))
            s = 0.0
            for term, q_w in query_weights.items():
                f = tf.get(term, 0)
                if f == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                s += q_w * idf * (f * (k1 + 1.0)) / (f + denom_norm)
            scores[doc_idx] = s
        return scores

    def _cosine_scores(self, query_weights: Dict[str, float]) -> np.ndarray:
        q_vec = np.zeros(len(self._vocab), dtype=np.float32)
        for term, w in query_weights.items():
            col = self._vocab.get(term)
            if col is not None:
                q_vec[col] = w * self._tfidf_idf[term]
        norm = float(np.linalg.norm(q_vec))
        if norm == 0.0:
            return np.zeros(self.n_docs, dtype=np.float64)
        q_vec /= norm
        return (self._doc_matrix @ q_vec).astype(np.float64)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        verses_only: bool = True,
    ) -> List[RetrievalResult]:
        """Retrieve the most relevant Bhagavad Gita chunks for a user's life problem."""
        # Check for explicit verse citation like "2.47" or "18.66"
        direct_ref_match = re.search(r"\b(\d{1,2}\.\d{1,2})\b", query)
        primary_toks, expanded_toks = expand_query_tokens(query)

        query_weights: Dict[str, float] = {}
        for t in primary_toks:
            query_weights[t] = query_weights.get(t, 0.0) + 1.0
        for t in expanded_toks:
            # Concept expansions reinforce without overpowering exact query terms
            query_weights[t] = max(query_weights.get(t, 0.0), 0.55)

        if not query_weights and not direct_ref_match:
            # Fallback to raw words if all words were stopwords
            for w in re.findall(r"[a-z0-9]+", query.lower()):
                query_weights[w] = 1.0

        bm25 = self._bm25_scores(query_weights)
        cos = self._cosine_scores(query_weights)

        max_bm25 = float(np.max(bm25)) if np.max(bm25) > 0 else 1.0
        max_cos = float(np.max(cos)) if np.max(cos) > 0 else 1.0

        bm25_norm = bm25 / max_bm25
        cos_norm = cos / max_cos

        combined = 0.62 * bm25_norm + 0.38 * cos_norm

        results: List[RetrievalResult] = []
        query_term_set = set(query_weights.keys())

        for idx, chunk in enumerate(self.chunks):
            if verses_only and chunk.chunk_type != "verse":
                continue
            score = float(combined[idx])

            # Direct verse reference boost (e.g. user asks about 2.47)
            if direct_ref_match and direct_ref_match.group(1) == chunk.verse_ref:
                score += 2.0

            # Small boost if chunk has both a clear verse phrase and explanatory commentary
            if chunk.chunk_type == "verse" and chunk.phrase and chunk.commentary:
                score += 0.04

            # Small boost when query terms match directly inside the verse phrase itself
            phrase_hits = set(self._phrase_tokens[idx]) & query_term_set
            if phrase_hits:
                score += min(0.20, 0.05 * len(phrase_hits))

            matched = sorted((set(self._doc_tokens[idx]) & query_term_set))
            results.append(
                RetrievalResult(
                    chunk=chunk,
                    score=score,
                    bm25_score=float(bm25[idx]),
                    cosine_score=float(cos[idx]),
                    matched_terms=matched[:12],
                )
            )

        results.sort(key=lambda r: r.score, reverse=True)
        return results[:top_k]

    def get_verse(self, verse_ref: str) -> Optional[GitaChunk]:
        """Look up an exact verse reference like '2.47'."""
        ref = verse_ref.strip()
        for chunk in self.chunks:
            if chunk.chunk_type == "verse" and chunk.verse_ref == ref:
                return chunk
        return None
