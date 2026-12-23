"""ค้นตามความหมาย (embedding), รวมกับ BM25 (hybrid) และจัดอันดับใหม่ (rerank)

search_docs() ในไฟล์นี้ทำ 4 ขั้น
1. BM25 (search.py) หาชิ้นที่ใช้คำตรงกับคำถาม CANDIDATES อันดับแรก
2. embedding หาชิ้นที่ความหมายใกล้คำถาม CANDIDATES อันดับแรก
3. รวมสองรายการด้วย Reciprocal Rank Fusion (RRF)
4. reranker อ่านคำถามคู่กับแต่ละชิ้นแล้วให้คะแนนใหม่ เลือก k ชิ้นที่ดีที่สุด

agent.py ใช้ search_docs() เป็น tool ค้นเอกสาร
เปลี่ยนโมเดล embedding ได้ด้วยตัวแปรแวดล้อม CHATBOT_EMBED (ชื่อใน EMBED_MODELS)
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

import search
from search import Chunk

CACHE_DIR = Path(__file__).resolve().parent / "cache"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CANDIDATES = 20  # จำนวนผลจากแต่ละวิธีที่นำมารวมกันก่อนจัดอันดับใหม่
RRF_K = 60  # ค่าคงที่ของ RRF ที่ใช้กันทั่วไป ยิ่งมาก อันดับต้นๆ ยิ่งได้เปรียบน้อยลง

Results = list[tuple[Chunk, float]]


@dataclass(frozen=True)
class EmbedSpec:
    model_id: str
    pooling: str  # "cls" ใช้เวกเตอร์ของ token แรก | "last" ใช้เวกเตอร์ของ token สุดท้าย
    dtype: torch.dtype
    # บางโมเดลต้องเติมคำสั่งไว้หน้าคำถาม (เติมเฉพาะคำถาม ไม่เติมหน้าเอกสาร)
    query_prefix: str = ""


EMBED_MODELS = {
    "bge-m3": EmbedSpec("BAAI/bge-m3", pooling="cls", dtype=torch.float16),
    "qwen3-0.6b": EmbedSpec(
        "Qwen/Qwen3-Embedding-0.6B",
        pooling="last",
        dtype=torch.bfloat16,
        query_prefix="Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:",
    ),
}
DEFAULT_EMBED = os.getenv("CHATBOT_EMBED", "bge-m3")
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"


def chunk_text(chunk: Chunk) -> str:
    """ข้อความของชิ้นที่ใช้ค้น: ใส่ชื่อเรื่องและหัวข้อไว้ด้วย เหมือนที่ BM25 ใช้"""
    return f"{chunk.header}\n{chunk.text}"


def _device(dtype: torch.dtype) -> tuple[str, torch.dtype]:
    # บน CPU ใช้ float32 เพราะ float16 บน CPU ช้าและบางคำสั่งไม่รองรับ
    return (DEVICE, dtype) if DEVICE == "cuda" else ("cpu", torch.float32)


class Embedder:
    """แปลงข้อความเป็นเวกเตอร์ (embedding) ความยาว 1 หน่วย ข้อความที่ความหมายใกล้กันจะได้เวกเตอร์ที่ชี้ไปทางเดียวกัน"""

    def __init__(self, name: str = DEFAULT_EMBED):
        self.name = name
        self.spec = EMBED_MODELS[name]
        self.tokenizer = AutoTokenizer.from_pretrained(self.spec.model_id)
        if self.spec.pooling == "last":
            # เติม padding ด้านซ้าย token สุดท้ายของทุกแถวจึงเป็นข้อความจริง
            self.tokenizer.padding_side = "left"
        device, dtype = _device(self.spec.dtype)
        print(f"[กำลังโหลด embedding {self.spec.model_id} ไปที่ {device} ...]", flush=True)
        self.model = AutoModel.from_pretrained(
            self.spec.model_id, dtype=dtype, device_map=device, use_kernels=False
        ).eval()

    @property
    def dim(self) -> int:
        return self.model.config.hidden_size

    @torch.no_grad()
    def encode(self, texts: list[str], is_query: bool = False, batch_size: int = 16) -> np.ndarray:
        if is_query and self.spec.query_prefix:
            texts = [self.spec.query_prefix + t for t in texts]
        vectors = []
        for i in range(0, len(texts), batch_size):
            batch = self.tokenizer(
                texts[i : i + batch_size], padding=True, truncation=True, max_length=1024, return_tensors="pt"
            ).to(self.model.device)
            hidden = self.model(**batch).last_hidden_state
            vec = hidden[:, 0] if self.spec.pooling == "cls" else hidden[:, -1]
            # ทำให้ยาว 1 หน่วย ผลคูณ (dot product) ของสองเวกเตอร์จึงเท่ากับ cosine similarity
            vectors.append(torch.nn.functional.normalize(vec.float(), dim=-1).cpu().numpy())
        return np.concatenate(vectors)


class DenseIndex:
    """เก็บเวกเตอร์ของทุกชิ้นไว้ใน numpy แล้วค้นด้วย cosine similarity

    เอกสารมีไม่กี่ร้อยชิ้น จึงไม่ต้องใช้ vector database
    เวกเตอร์ของเอกสารคำนวณครั้งเดียวแล้วเก็บไว้ใน chatbot/cache/ ถ้าเอกสารเปลี่ยนจะคำนวณใหม่เอง
    """

    def __init__(self, chunks: list[Chunk], embedder: Embedder):
        self.chunks = chunks
        self.embedder = embedder
        self.vectors = self._load_or_encode()

    def _load_or_encode(self) -> np.ndarray:
        texts = [chunk_text(c) for c in self.chunks]
        key = hashlib.sha1("\n\0".join(texts).encode("utf-8")).hexdigest()[:12]
        path = CACHE_DIR / f"{self.embedder.name}-{key}.npy"
        if path.exists():
            return np.load(path)
        vectors = self.embedder.encode(texts)
        CACHE_DIR.mkdir(exist_ok=True)
        np.save(path, vectors)
        return vectors

    def search(self, query: str, k: int = 3) -> Results:
        q = self.embedder.encode([query], is_query=True)[0]
        scores = self.vectors @ q
        best = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in best]


def rrf(*rankings: Results, k: int = RRF_K) -> Results:
    """Reciprocal Rank Fusion: รวมหลายรายการโดยดูแค่อันดับ ไม่ดูคะแนน

    คะแนนของชิ้นหนึ่ง = ผลรวมของ 1 / (k + อันดับ) จากทุกรายการที่มีชิ้นนั้น
    ใช้อันดับแทนคะแนน เพราะคะแนน BM25 (0 ถึงสิบกว่า) กับ cosine (-1 ถึง 1) อยู่คนละสเกล เอามาบวกกันตรงๆ ไม่ได้
    """
    scores: dict[int, float] = {}
    by_id: dict[int, Chunk] = {}
    for ranking in rankings:
        for rank, (chunk, _) in enumerate(ranking, 1):
            scores[chunk.id] = scores.get(chunk.id, 0.0) + 1 / (k + rank)
            by_id[chunk.id] = chunk
    order = sorted(scores, key=scores.get, reverse=True)
    return [(by_id[i], scores[i]) for i in order]


class Reranker:
    """cross-encoder: อ่านคำถามกับเอกสารพร้อมกันแล้วให้คะแนนว่าเอกสารตอบคำถามได้แค่ไหน

    แม่นกว่า embedding (ซึ่งแปลงคำถามและเอกสารเป็นเวกเตอร์แยกกัน) แต่ช้ากว่ามาก
    จึงใช้จัดอันดับใหม่เฉพาะผู้เข้ารอบไม่กี่สิบชิ้น ไม่ได้ใช้ค้นทั้งคลัง
    """

    def __init__(self, model_id: str = RERANK_MODEL):
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        device, dtype = _device(torch.float16)
        print(f"[กำลังโหลด reranker {model_id} ไปที่ {device} ...]", flush=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_id, dtype=dtype, device_map=device, use_kernels=False
        ).eval()

    @torch.no_grad()
    def scores(self, query: str, chunks: list[Chunk], batch_size: int = 16) -> list[float]:
        pairs = [[query, chunk_text(c)] for c in chunks]
        out: list[float] = []
        for i in range(0, len(pairs), batch_size):
            batch = self.tokenizer(
                pairs[i : i + batch_size], padding=True, truncation=True, max_length=1024, return_tensors="pt"
            ).to(self.model.device)
            logits = self.model(**batch).logits.view(-1).float()
            out.extend(torch.sigmoid(logits).tolist())  # แปลงเป็น 0-1
        return out

    def rerank(self, query: str, results: Results, k: int = 3) -> Results:
        chunks = [c for c, _ in results]
        ranked = sorted(zip(chunks, self.scores(query, chunks)), key=lambda x: x[1], reverse=True)
        return ranked[:k]


class HybridSearch:
    def __init__(self, bm25: search.SearchIndex, dense: DenseIndex, reranker: Reranker | None = None):
        self.bm25 = bm25
        self.dense = dense
        self.reranker = reranker

    def search(self, query: str, k: int = 3) -> Results:
        fused = rrf(self.bm25.search(query, CANDIDATES), self.dense.search(query, CANDIDATES))
        if self.reranker is None:
            return fused[:k]
        return self.reranker.rerank(query, fused[:CANDIDATES], k)


@lru_cache(maxsize=None)
def get_embedder(name: str = DEFAULT_EMBED) -> Embedder:
    return Embedder(name)


@lru_cache(maxsize=None)
def get_dense_index(name: str = DEFAULT_EMBED) -> DenseIndex:
    return DenseIndex(search.get_index().chunks, get_embedder(name))


@lru_cache(maxsize=1)
def get_reranker() -> Reranker:
    return Reranker()


@lru_cache(maxsize=1)
def get_hybrid() -> HybridSearch:
    return HybridSearch(search.get_index(), get_dense_index(), get_reranker())


def search_docs(query: str, k: int = 3) -> str:
    """ค้นเอกสารแบบ hybrid + rerank แล้วคืนข้อความพร้อมแหล่งที่มา"""
    return search.format_results(get_hybrid().search(query, k))
