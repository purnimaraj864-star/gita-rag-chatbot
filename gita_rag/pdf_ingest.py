"""PDF ingestion and verse-aware chunking for the Tirumala Bhagavad Gita PDF."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import sys
from typing import Dict, List, Optional, Tuple

# Ensure bundled workspace dependencies (e.g., pypdf) are importable
_DEPS_DIR = Path(__file__).resolve().parent.parent / ".deps"
if _DEPS_DIR.exists() and str(_DEPS_DIR) not in sys.path:
    sys.path.insert(0, str(_DEPS_DIR))

from pypdf import PdfReader  # noqa: E402


CHAPTER_TITLES: Dict[int, str] = {
    1: "Arjuna's Distress (Vishada Yoga)",
    2: "The Path of Doctrines (Sankhya Yoga)",
    3: "The Path of Action (Karma Yoga)",
    4: "Wisdom in Action (Jnana Karma Sanyasa Yoga)",
    5: "The Path of Renunciation (Karma Sanyasa Yoga)",
    6: "The Path of Self Restraint (Dhyana Yoga)",
    7: "The Path of Knowledge and Wisdom (Jnana Vijnana Yoga)",
    8: "The Imperishable Lord (Aksara Brahma Yoga)",
    9: "Path of Supreme Knowledge and Secrets (Raja Vidya Yoga)",
    10: "Divine Manifestations (Vibhuti Yoga)",
    11: "The Lord's Universal Form (Vishwarupa Darshana Yoga)",
    12: "The Path of Devotion (Bhakti Yoga)",
    13: "The Field and The Knower of the Field (Kshetra Kshetrajna Yoga)",
    14: "Division of Qualities (Gunatraya Vibhaga Yoga)",
    15: "Theology of The Supreme Being (Purushottama Yoga)",
    16: "The Divine and the Demoniac (Daivasura Sampad Vibhaga Yoga)",
    17: "The Threefold Faith (Shraddhatraya Vibhaga Yoga)",
    18: "Liberation and Renunciation (Moksha Sanyasa Yoga)",
}

_KRUTIDEV_MARKERS_RE = re.compile(
    r"(&&\s*\d+|Ÿ|H\$|\^m|[@{}~²§©ª¶¥¦¨«¬®¯°±³´µ·¸¹º»¼½¾¿]|àW_|_mo@|\[|\b[A-Za-z]*[²§©Ÿ`^][A-Za-z]*)"
)
_PAGE_HEADER_RE = re.compile(
    r"^(?:\d+\s+The\s+Bhagavad\s+Gita|Chapter\s+\d+\s+\d+|Introduction\s+\d+|[ivxlcdm]+(?:jkhh)?|\d+)$",
    re.IGNORECASE,
)
_CHAPTER_HEADER_RE = re.compile(
    r"^Chapter\s+(\d{1,2})\s*[–—-]\s*(.+)$", re.IGNORECASE
)
_VERSE_REF_RE = re.compile(r"\((\d{1,2}\.\d{1,2}(?:-\d{1,2})?)\)\s*\.?\s*$")
_SANSKRIT_END_RE = re.compile(r"&&\s*\d+(?:-\d+)?\s*[Ÿ&]*\s*$")


@dataclass
class GitaChunk:
    """A structured verse or summary chunk extracted from the Bhagavad Gita PDF."""

    id: str
    chunk_type: str  # "verse" | "summary"
    chapter: int
    chapter_title: str
    verse_ref: str
    topic: str
    phrase: str
    commentary: str
    page_start: int
    page_end: int
    text: str


def is_legacy_sanskrit_line(line: str) -> bool:
    """Detect legacy non-Unicode Devanagari glyph noise (KrutiDev / Shree-Lipi)."""
    s = line.strip()
    if not s:
        return False
    if _SANSKRIT_END_RE.search(s):
        return True
    # Any Devanagari Unicode character mixed with KrutiDev ASCII artifacts
    if re.search(r"[\u0900-\u097F]", s):
        return True
    if _KRUTIDEV_MARKERS_RE.search(s):
        # Verify it's not a normal English line with brackets like [GV] or [1]
        cleaned = re.sub(r"\[(?:GV|GTN|GPM|BGS|SGG|BG|Ed\.|[A-Z]{2,5}|\d+)\]", "", s)
        if _KRUTIDEV_MARKERS_RE.search(cleaned):
            return True
    # High ratio of Latin-1 diacritics/symbols used by KrutiDev encoding
    weird_chars = sum(1 for ch in s if 0x00C0 <= ord(ch) <= 0x00FF or ch in "`~^{}|\\")
    if weird_chars >= 2:
        return True
    return False


def _clean_whitespace(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _is_topic_heading(line: str) -> bool:
    """Heuristic for short section/verse topic headings like 'Duty is Worship'."""
    s = line.strip()
    if not s or len(s) > 75 or len(s) < 4:
        return False
    if s.startswith("Comments:") or s.startswith("Chapter ") or s.startswith("Summary of"):
        return False
    if s.endswith((".", "!", "?", ":", ";", ")")):
        return False
    words = s.split()
    if not (1 <= len(words) <= 10):
        return False
    # Typically Title Case or starts with uppercase
    return s[0].isupper()


def extract_clean_lines(pdf_path: Path) -> List[Tuple[int, str]]:
    """Read all pages from the PDF and return (page_num_1based, clean_line) tuples."""
    reader = PdfReader(str(pdf_path))
    lines: List[Tuple[int, str]] = []

    for page_idx, page in enumerate(reader.pages):
        page_num = page_idx + 1
        # Skip front-matter cover/TOC before page 17
        if page_num < 17:
            continue
        raw_text = page.extract_text() or ""
        page_lines: List[str] = []
        in_sanskrit = False
        for raw_line in raw_text.splitlines():
            s = raw_line.strip()
            if not s:
                page_lines.append("")
                in_sanskrit = False
                continue
            if _PAGE_HEADER_RE.match(s):
                continue
            if is_legacy_sanskrit_line(s):
                # Emit a paragraph break at the start of a Sanskrit verse block so
                # the preceding topic heading or commentary stays cleanly separated
                # from the upcoming English translation.
                if not in_sanskrit:
                    page_lines.append("")
                    in_sanskrit = True
                continue
            in_sanskrit = False
            page_lines.append(s)

        # Preserve paragraph breaks across page boundaries unless the previous page
        # ended mid-sentence and the next page continues that sentence.
        while page_lines and not page_lines[0]:
            page_lines.pop(0)
        while page_lines and not page_lines[-1]:
            page_lines.pop()

        if lines and lines[-1][1] and page_lines and page_lines[0]:
            prev_line = lines[-1][1]
            next_line = page_lines[0]
            mid_sentence = (
                not prev_line.endswith((".", "!", "?", ":", ";", ")", "”", "’"))
                and not _is_topic_heading(next_line)
                and not next_line.startswith(("Comments:", "Chapter ", "Summary "))
                and not _CHAPTER_HEADER_RE.match(next_line)
            )
            if not mid_sentence:
                lines.append((page_num, ""))

        for s in page_lines:
            lines.append((page_num, s))

    return lines


def parse_gita_pdf(pdf_path: Path) -> List[GitaChunk]:
    """Parse the Tirumala Bhagavad Gita PDF into verse and summary chunks."""
    clean_lines = extract_clean_lines(pdf_path)

    chunks: List[GitaChunk] = []
    seen_verse_ids: Dict[str, int] = {}

    current_chapter = 0
    current_chapter_title = "Introduction"

    # Group lines into paragraphs separated by blank lines, tracking page spans
    paragraphs: List[Tuple[int, int, str]] = []
    buf: List[str] = []
    p_start = 17
    p_end = 17

    def flush_para() -> None:
        nonlocal buf
        if buf:
            text = _clean_whitespace(" ".join(buf))
            if text:
                paragraphs.append((p_start, p_end, text))
            buf = []

    for page_num, line in clean_lines:
        if not line:
            flush_para()
            continue
        chap_match = _CHAPTER_HEADER_RE.match(line)
        if chap_match:
            flush_para()
            paragraphs.append((page_num, page_num, line))
            continue
        if line.startswith("Comments:") or line.startswith("Summary of Chapter") or line.startswith("Chapter Introduction:"):
            flush_para()
        if not buf:
            p_start = page_num
        p_end = page_num
        buf.append(line)
    flush_para()

    # Walk paragraphs and build structured verse & summary chunks
    i = 0
    pending_topic = ""
    while i < len(paragraphs):
        pg_start, pg_end, para = paragraphs[i]

        # Detect Chapter Header
        chap_match = _CHAPTER_HEADER_RE.match(para)
        if chap_match:
            current_chapter = int(chap_match.group(1))
            raw_title = chap_match.group(2).strip()
            current_chapter_title = CHAPTER_TITLES.get(current_chapter, raw_title)
            pending_topic = ""
            i += 1
            continue

        # Detect Verse Translation paragraph ending in (C.V) or (C.V1-V2)
        verse_match = _VERSE_REF_RE.search(para)
        if verse_match and current_chapter >= 1 and not para.startswith("Comments:"):
            verse_ref = verse_match.group(1)
            v_chap = int(verse_ref.split(".")[0])
            # Guard against stray cross-references inside long commentary paragraphs
            if v_chap == current_chapter and len(para) <= 1200:
                phrase = para
                commentary_parts: List[str] = []
                end_page = pg_end
                j = i + 1
                while j < len(paragraphs):
                    n_start, n_end, n_para = paragraphs[j]
                    if _CHAPTER_HEADER_RE.match(n_para):
                        break
                    if _VERSE_REF_RE.search(n_para) and len(n_para) <= 1200 and not n_para.startswith("Comments:"):
                        n_ref = _VERSE_REF_RE.search(n_para).group(1)
                        if int(n_ref.split(".")[0]) == current_chapter:
                            break
                    if _is_topic_heading(n_para):
                        break
                    if n_para.startswith("Summary of Chapter") or n_para.startswith("Chapter Introduction:"):
                        break
                    # Collect commentary paragraphs belonging to this verse
                    cleaned_c = re.sub(r"^Comments:\s*", "", n_para).strip()
                    commentary_parts.append(cleaned_c)
                    end_page = n_end
                    j += 1

                # Join commentary paragraphs cleanly (stitch mid-sentence page breaks with space)
                joined_parts: List[str] = []
                for part in commentary_parts:
                    if (
                        joined_parts
                        and not joined_parts[-1].endswith((".", "!", "?", ":", ";", ")", "”", "’"))
                    ):
                        joined_parts[-1] = f"{joined_parts[-1]} {part}"
                    else:
                        joined_parts.append(part)
                commentary = "\n\n".join(joined_parts).strip()
                topic = pending_topic
                pending_topic = ""

                # If multiple consecutive verse refs appear in one combined translation, format as range
                all_refs = re.findall(r"\((\d{1,2}\.\d{1,2}(?:-\d{1,2})?)\)", phrase)
                same_chap_refs = [r for r in all_refs if int(r.split(".")[0]) == current_chapter]
                if len(same_chap_refs) > 1:
                    first_v = same_chap_refs[0].split(".")[1].split("-")[0]
                    last_v = same_chap_refs[-1].split(".")[1].split("-")[-1]
                    verse_ref = f"{current_chapter}.{first_v}-{last_v}"

                # Deduplicate ID if a combined range or repeated ref occurs
                base_id = f"verse-{verse_ref}"
                count = seen_verse_ids.get(base_id, 0) + 1
                seen_verse_ids[base_id] = count
                chunk_id = base_id if count == 1 else f"{base_id}-{count}"

                searchable = (
                    f"Bhagavad Gita Chapter {current_chapter} ({current_chapter_title}) | "
                    f"Verse {verse_ref}"
                    + (f" | Topic: {topic}" if topic else "")
                    + f"\nGuiding Verse Phrase: {phrase}"
                    + (f"\nExplanation & Commentary: {commentary}" if commentary else "")
                )

                chunks.append(
                    GitaChunk(
                        id=chunk_id,
                        chunk_type="verse",
                        chapter=current_chapter,
                        chapter_title=current_chapter_title,
                        verse_ref=verse_ref,
                        topic=topic,
                        phrase=phrase,
                        commentary=commentary,
                        page_start=pg_start,
                        page_end=end_page,
                        text=searchable,
                    )
                )
                i = j
                continue

        # Check if this short paragraph is a topic heading for the upcoming verse
        if _is_topic_heading(para):
            pending_topic = para
            i += 1
            continue

        # Otherwise store substantial introduction / chapter summary paragraphs as summary chunks
        if len(para) >= 120 and (
            current_chapter == 0
            or para.startswith("Chapter Introduction:")
            or para.startswith("Summary of Chapter")
            or "Summary" in para[:40]
        ):
            summary_parts = [para]
            end_page = pg_end
            j = i + 1
            while j < len(paragraphs) and len(" ".join(summary_parts)) < 1100:
                n_start, n_end, n_para = paragraphs[j]
                if _CHAPTER_HEADER_RE.match(n_para) or _VERSE_REF_RE.search(n_para) or _is_topic_heading(n_para):
                    break
                summary_parts.append(n_para)
                end_page = n_end
                j += 1

            summary_text = "\n\n".join(summary_parts)
            chunk_id = f"summary-ch{current_chapter}-p{pg_start}-{len(chunks)}"
            chunks.append(
                GitaChunk(
                    id=chunk_id,
                    chunk_type="summary",
                    chapter=current_chapter,
                    chapter_title=current_chapter_title,
                    verse_ref=f"Ch.{current_chapter} Overview" if current_chapter else "Introduction",
                    topic=f"Chapter {current_chapter} Overview" if current_chapter else "Gita Introduction",
                    phrase="",
                    commentary=summary_text,
                    page_start=pg_start,
                    page_end=end_page,
                    text=f"{current_chapter_title} | {summary_text}",
                )
            )
            pending_topic = ""
            i = j
            continue

        pending_topic = ""
        i += 1

    return chunks


def build_and_save_corpus(pdf_path: Path, corpus_path: Path) -> List[GitaChunk]:
    """Ingest PDF and persist structured corpus JSON to disk."""
    chunks = parse_gita_pdf(pdf_path)
    corpus_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source_pdf": pdf_path.name,
        "total_chunks": len(chunks),
        "verse_chunks": sum(1 for c in chunks if c.chunk_type == "verse"),
        "summary_chunks": sum(1 for c in chunks if c.chunk_type == "summary"),
        "chunks": [asdict(c) for c in chunks],
    }
    corpus_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return chunks


def load_or_build_corpus(pdf_path: Path, corpus_path: Path, force_rebuild: bool = False) -> List[GitaChunk]:
    """Load cached corpus JSON if available and fresh, otherwise ingest PDF."""
    if not force_rebuild and corpus_path.exists():
        data = json.loads(corpus_path.read_text(encoding="utf-8"))
        return [GitaChunk(**item) for item in data["chunks"]]
    return build_and_save_corpus(pdf_path, corpus_path)


if __name__ == "__main__":
    from .config import Config

    cfg = Config()
    extracted = build_and_save_corpus(cfg.pdf_path, cfg.corpus_path)
    verses = [c for c in extracted if c.chunk_type == "verse"]
    summaries = [c for c in extracted if c.chunk_type == "summary"]
    chapters = sorted({c.chapter for c in verses})
    print(f"Extracted {len(extracted)} chunks ({len(verses)} verses, {len(summaries)} summaries) across chapters {chapters}")
    for sample_ref in ("2.47", "6.5", "18.66"):
        match = next((c for c in verses if c.verse_ref == sample_ref), None)
        if match:
            print(f"\n[{match.verse_ref}] (p.{match.page_start}) Topic={match.topic!r}")
            print("  Phrase:", match.phrase)
            print("  Commentary:", match.commentary[:200], "...")
