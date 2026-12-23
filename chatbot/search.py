"""ค้นเอกสารใน context/ ด้วย BM25

ขั้นตอน
1. แบ่งเอกสารเป็นชิ้น (chunk) ตามหัวข้อ ชิ้นละไม่เกิน MAX_CHARS ตัวอักษร
   แต่ละชิ้นจำชื่อเรื่องและหัวข้อของตัวเองไว้ เพื่อให้ค้นเจอง่ายขึ้นและบอกแหล่งที่มาได้
2. ตัดคำภาษาไทยด้วย pythainlp (ภาษาไทยไม่มีช่องว่างระหว่างคำ จะใช้ .split() แบบภาษาอังกฤษไม่ได้)
3. ให้คะแนนแต่ละชิ้นด้วย BM25: คำในคำถามที่พบในชิ้นนั้นบ่อย และพบน้อยในชิ้นอื่น ทำให้คะแนนสูง

semantic.py ใช้ไฟล์นี้เป็นส่วน BM25 ของการค้นแบบ hybrid
"""

from __future__ import annotations

import re
import string
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from pythainlp import word_tokenize
from rank_bm25 import BM25Okapi

CONTEXT_DIR = Path(__file__).resolve().parent.parent / "context"
MAX_CHARS = 700  # ประมาณ 400 token ต่อชิ้น (ภาษาไทยเฉลี่ย 1.8 ตัวอักษรต่อ token)

# หัวข้อในเอกสารขึ้นต้นบรรทัดด้วยเลขข้อ เช่น "6.\tภาษีของตราสารหนี้" หรือ "6.1\tอัตราภาษี..."
# (ถ้ามี tab นำหน้า เช่น "\t1.\tดอกเบี้ยรับ" เป็นรายการในเนื้อหา ไม่ใช่หัวข้อ)
_HEADING = re.compile(r"^\d+(\.\d+)*\.?\s+\S")
_PUNCT = set(string.punctuation) | set("“”‘’…•–—·●○■□►▪")

# คำที่ตัดทิ้งก่อนค้น (stopword): ใช้เฉพาะคำถามและคำเชื่อม
# ไม่ใช้รายการ thai_stopwords() ของ pythainlp เพราะรายการนั้นตัดคำที่มีความหมายด้วย เช่น "เปิด" "เริ่ม"
# ทำให้ค้นคำถามอย่าง "ตลาดเริ่มเปิดกี่โมง" ไม่เจอ (ดูผลเทียบใน 04_search.py)
QUESTION_WORDS = frozenset(
    "คือ อะไร อย่างไร ยังไง ไง ไหม มั้ย บ้าง กี่ ของ มี ได้ เป็น ที่ และ หรือ ใน จะ ถ้า ต้อง "
    "เท่าไร เท่าไหร่ หมายถึง แบบไหน ไหน ครับ ค่ะ คะ นะ".split()
)


@dataclass
class Chunk:
    id: int
    file: str  # ชื่อไฟล์ใน context/
    title: str  # ชื่อเรื่อง (บรรทัดแรกของไฟล์)
    section: str  # หัวข้อล่าสุดที่อยู่เหนือเนื้อหาชิ้นนี้
    text: str

    @property
    def header(self) -> str:
        return f"{self.title} > {self.section}" if self.section else self.title


def _short(text: str, width: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 3] + "..."


def _split_long(text: str, max_chars: int) -> list[str]:
    """แบ่งบรรทัดที่ยาวเกิน max_chars ตรงช่องว่าง (ภาษาไทยใช้ช่องว่างคั่นประโยค)"""
    pieces, current = [], ""
    for part in text.split(" "):
        if current and len(current) + 1 + len(part) > max_chars:
            pieces.append(current)
            current = part
        else:
            current = f"{current} {part}" if current else part
    if current:
        pieces.append(current)
    # กรณีไม่มีช่องว่างเลย ตัดตามความยาวตรงๆ
    return [p[i : i + max_chars] for p in pieces for i in range(0, len(p), max_chars)]


def chunk_file(path: Path, start_id: int = 0, max_chars: int = MAX_CHARS) -> list[Chunk]:
    lines = path.read_text(encoding="utf-8").splitlines()
    title = lines[0].strip() if lines else path.stem
    chunks: list[Chunk] = []
    section = ""
    buffer: list[str] = []
    has_content = False

    def flush() -> None:
        nonlocal buffer, has_content
        if has_content:
            chunks.append(Chunk(start_id + len(chunks), path.name, title, section, "\n".join(buffer)))
        buffer, has_content = [], False

    for raw in lines[1:]:
        line = raw.strip()
        if not line:
            continue
        if _HEADING.match(raw) and len(line) <= 120:
            flush()  # เนื้อหาของหัวข้อก่อนหน้าจบแล้ว
            section = _short(line, 80)
            buffer.append(line)
            continue
        for piece in _split_long(line, max_chars):
            if has_content and sum(len(b) + 1 for b in buffer) + len(piece) > max_chars:
                flush()
            buffer.append(piece)
            has_content = True
    flush()
    return chunks


def load_chunks(context_dir: Path = CONTEXT_DIR, max_chars: int = MAX_CHARS) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(context_dir.glob("*.txt")):
        chunks.extend(chunk_file(path, start_id=len(chunks), max_chars=max_chars))
    return chunks


def tokenize(text: str, stopwords: frozenset[str] = QUESTION_WORDS) -> list[str]:
    """ตัดคำสำหรับค้นหา: ตัดคำไทย, ตัวพิมพ์เล็ก, ทิ้งช่องว่างและเครื่องหมาย, ทิ้ง stopword"""
    words = word_tokenize(text.lower(), engine="newmm", keep_whitespace=False)
    return [w for w in words if w.strip() and not all(ch in _PUNCT for ch in w) and w not in stopwords]


class SearchIndex:
    def __init__(self, chunks: list[Chunk], stopwords: frozenset[str] = QUESTION_WORDS):
        self.chunks = chunks
        self.stopwords = stopwords
        # ใส่ชื่อเรื่องและหัวข้อเข้าไปในข้อความที่ใช้ค้นด้วย ชิ้นกลางหัวข้อจะได้ค้นเจอจากชื่อหัวข้อ
        corpus = [tokenize(f"{c.header}\n{c.text}", stopwords) for c in chunks]
        self.bm25 = BM25Okapi(corpus)

    def query_tokens(self, query: str) -> list[str]:
        return tokenize(query, self.stopwords)

    def search(self, query: str, k: int = 3) -> list[tuple[Chunk, float]]:
        tokens = self.query_tokens(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        best = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [(self.chunks[i], float(scores[i])) for i in best if scores[i] > 0]


@lru_cache(maxsize=1)
def get_index() -> SearchIndex:
    return SearchIndex(load_chunks())


def format_results(results: list[tuple[Chunk, float]]) -> str:
    """จัดผลค้นให้อยู่ในรูปที่ส่งให้ LLM อ่านได้ พร้อมแหล่งที่มา"""
    if not results:
        return "ไม่พบเอกสารที่เกี่ยวข้อง"
    blocks = [f"[{n}] ที่มา: {c.file} | {c.header}\n{c.text}" for n, (c, _) in enumerate(results, 1)]
    return "\n\n".join(blocks)


def search_docs(query: str, k: int = 3) -> str:
    """ค้นด้วย BM25 อย่างเดียวแล้วคืนข้อความพร้อมแหล่งที่มา (agent ใช้ semantic.search_docs ที่ค้นแบบ hybrid)"""
    return format_results(get_index().search(query, k))
