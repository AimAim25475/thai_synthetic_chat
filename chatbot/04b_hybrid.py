"""บทที่ 4b: ค้นตามความหมาย (embedding) + hybrid + reranker

รัน (จากโฟลเดอร์ thai_synthetic_data_generator):
    .venv\\Scripts\\python chatbot\\04b_hybrid.py            ทั้งบท (ครั้งแรกจะดาวน์โหลดโมเดลประมาณ 5.7 GB)
    .venv\\Scripts\\python chatbot\\04b_hybrid.py --part 5   เฉพาะตารางวัดผล
    .venv\\Scripts\\python chatbot\\04b_hybrid.py --search   พิมพ์คำค้นเอง เทียบ BM25 กับ hybrid

โค้ดที่ใช้จริงอยู่ใน chatbot/semantic.py (ส่วน BM25 อยู่ใน chatbot/search.py เหมือนเดิม)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

for _stream in (sys.stdout, sys.stderr, sys.stdin):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")

import numpy as np
import torch

import search
import semantic

EVAL_FILE = Path(__file__).resolve().parent / "eval" / "retrieval_questions.json"


def line(title: str) -> None:
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def show_results(results, width: int = 100, score_fmt: str = "5.2f") -> None:
    if not results:
        print("  (ไม่พบ)")
    for rank, (chunk, score) in enumerate(results, 1):
        print(f"  {rank}. คะแนน {score:{score_fmt}} | {chunk.file} | {search._short(chunk.header, 60)}")
        print(f"     {search._short(chunk.text, width)}")


def load_questions() -> list[dict]:
    return json.loads(EVAL_FILE.read_text(encoding="utf-8"))


def rank_of(results, expected: list[str]) -> int | None:
    files = [c.file.removesuffix(".txt") for c, _ in results]
    return next((i + 1 for i, f in enumerate(files) if f in expected), None)


def evaluate(search_fn, questions: list[dict], k: int = 3) -> tuple[list[dict], float]:
    """คืนผลรายข้อ และเวลาเฉลี่ยต่อคำถาม (มิลลิวินาที)"""
    search_fn(questions[0]["question"])  # อุ่นเครื่องก่อนจับเวลา (ครั้งแรกช้ากว่าปกติ)
    rows = []
    start = time.perf_counter()
    for q in questions:
        results = search_fn(q["question"])[:k]
        rows.append({**q, "rank": rank_of(results, q["expected"]), "files": [c.file.removesuffix(".txt") for c, _ in results]})
    ms = (time.perf_counter() - start) * 1000 / len(questions)
    return rows, ms


def embedding_demo() -> None:
    line("ส่วนที่ 1: embedding = แปลงความหมายของข้อความเป็นตัวเลข")
    embedder = semantic.get_embedder()
    query = "ถ้าหุ้นหนึ่งตัวถูกแบ่งเป็นหลายตัว ราคาจะเปลี่ยนไหม"
    texts = [
        "การแตกหุ้น (Stock Split) คือการลดมูลค่าที่ตราไว้ต่อหุ้น ทำให้จำนวนหุ้นเพิ่มขึ้นและราคาต่อหุ้นลดลง",
        "ดอกเบี้ยจากตราสารหนี้ต้องถูกหักภาษี ณ ที่จ่าย 15%",
        "ตลาดหลักทรัพย์เปิดซื้อขายช่วงเช้าและช่วงบ่าย",
    ]
    q_vec = embedder.encode([query], is_query=True)[0]
    t_vecs = embedder.encode(texts)
    print(f"โมเดล: {embedder.spec.model_id}")
    numbers = ", ".join(f"{x:.3f}" for x in q_vec[:5])
    print(f"ข้อความหนึ่งข้อความ -> เวกเตอร์ {embedder.dim} ตัวเลข เช่น [{numbers}, ...]")
    print("เวกเตอร์ถูกปรับให้ยาว 1 หน่วย ผลคูณของสองเวกเตอร์จึงเป็น cosine similarity: 1 = ทิศเดียวกัน, 0 = ไม่เกี่ยวกัน\n")
    print(f"คำถาม: {query}")
    q_words = set(search.tokenize(query))
    sims = t_vecs @ q_vec
    for text, sim in zip(texts, sims):
        shared = sorted(q_words & set(search.tokenize(text)))
        print(f"  ความคล้าย {float(sim):.3f} | คำที่ตรงกัน {shared or '-'}")
        print(f"      {text}")
    best = int(np.argmax(sims))
    print(f"\nสังเกต: ประโยคที่ความคล้ายสูงสุดคือประโยคที่ {best + 1} ({'เรื่องแตกหุ้น ตรงกับคำถาม' if best == 0 else 'ไม่ใช่ประโยคที่ตอบคำถาม'})")
    print(
        "        ประโยคเรื่องแตกหุ้นมีคำที่ตรงกับคำถามแค่ 'ราคา' กับ 'หุ้น' ซึ่งพบในเอกสารเกือบทุกชิ้น BM25 จึงแยกไม่ค่อยออก"
        "\n        embedding เรียนรู้จากคู่คำถาม-คำตอบจำนวนมาก จึงรู้ว่า 'แบ่งเป็นหลายตัว' ใกล้กับ 'แตกหุ้น'"
        "\n        ค่าความคล้ายของเรื่องที่ไม่เกี่ยวไม่ได้เป็น 0 เพราะทุกประโยคเป็นภาษาไทยเรื่องการเงินเหมือนกัน"
        "\n        จึงต้องดูที่อันดับ ไม่ใช่ตัวเลขลอยๆ"
    )


def dense_demo() -> None:
    line("ส่วนที่ 2: ค้นด้วย embedding (dense search) เทียบกับ BM25")
    bm25 = search.get_index()
    dense = semantic.get_dense_index()
    print(f"แปลงเอกสารทั้ง {len(dense.chunks)} ชิ้นเป็นเวกเตอร์ไว้ล่วงหน้า (เก็บไว้ใน chatbot/cache/ ไม่ต้องคำนวณใหม่ทุกครั้ง)")
    print(f"ตอนค้นแปลงแค่คำถาม แล้วคูณกับเวกเตอร์ของทุกชิ้น ({dense.vectors.shape[0]} x {dense.vectors.shape[1]}) เลือกชิ้นที่คะแนนสูงสุด\n")

    questions = load_questions()
    bm25_rows, _ = evaluate(lambda q: bm25.search(q, 3), questions)
    dense_rows, _ = evaluate(lambda q: dense.search(q, 3), questions)
    # หาตัวอย่างจากผลจริง: ข้อที่ embedding ชนะ (เลือกข้อถามอ้อมก่อน) และข้อที่ BM25 ชนะ
    better = lambda a, b: a["rank"] is not None and (b["rank"] is None or a["rank"] < b["rank"])
    dense_wins = [d for b, d in zip(bm25_rows, dense_rows) if better(d, b) and b["rank"] is None]
    dense_wins.sort(key=lambda r: r["kind"] != "ถามอ้อม")
    examples = [
        ("embedding ชนะ", dense_wins[0] if dense_wins else None),
        ("BM25 ชนะ", next((b for b, d in zip(bm25_rows, dense_rows) if better(b, d)), None)),
    ]
    for label, row in examples:
        if row is None:
            print(f"[{label}] ไม่มีข้อแบบนี้ในชุดทดสอบ\n")
            continue
        print(f"[{label}] คำถาม: {row['question']}  (ไฟล์ที่ถูก: {row['expected']})")
        print("  BM25:")
        show_results(bm25.search(row["question"], 3), width=80)
        print("  embedding:")
        show_results(dense.search(row["question"], 3), width=80, score_fmt="5.3f")
        print()
    print(
        "สรุป: embedding เก่งเรื่องความหมาย แต่บางครั้งไปเจอเรื่องที่ใกล้เคียงแต่ไม่ใช่ (ดูข้อที่ BM25 ชนะด้านบน)"
        "\n      BM25 จับคำที่ตรงตัว จึงเหมาะกับชื่อเฉพาะ คำย่อ รหัสหุ้น เลขมาตรา ซึ่ง embedding อาจไม่รู้จัก"
        "\n      สองวิธีพลาดคนละแบบ จึงนิยมใช้คู่กัน (ส่วนที่ 3)"
    )


def rrf_demo() -> None:
    line("ส่วนที่ 3: hybrid = รวมผล BM25 กับ embedding ด้วย Reciprocal Rank Fusion (RRF)")
    query = "ซื้อหุ้นขั้นต่ำได้ทีละกี่หุ้น"
    bm25_res = search.get_index().search(query, semantic.CANDIDATES)
    dense_res = semantic.get_dense_index().search(query, semantic.CANDIDATES)
    fused = semantic.rrf(bm25_res, dense_res)
    bm25_rank = {c.id: r for r, (c, _) in enumerate(bm25_res, 1)}
    dense_rank = {c.id: r for r, (c, _) in enumerate(dense_res, 1)}

    print(f"คำถาม: {query}")
    print(f"คะแนน BM25 อยู่ช่วง 0 ถึงสิบกว่า ส่วน cosine อยู่ช่วง -1 ถึง 1 เอามาบวกกันตรงๆ ไม่ได้")
    print(f"RRF จึงใช้แค่อันดับ: คะแนน = 1/({semantic.RRF_K} + อันดับใน BM25) + 1/({semantic.RRF_K} + อันดับใน embedding)")
    print("ชิ้นที่ติดอันดับดีในทั้งสองวิธีจะได้คะแนนรวมสูงสุด ชิ้นที่ไม่ติด 20 อันดับแรกของวิธีไหนได้ 0 จากวิธีนั้น\n")
    print(f"  {'อันดับ':<6} {'BM25':>5} {'emb':>5}  {'คะแนน RRF':>10}  ไฟล์ | หัวข้อ")
    for rank, (chunk, score) in enumerate(fused[:6], 1):
        b = bm25_rank.get(chunk.id, "-")
        d = dense_rank.get(chunk.id, "-")
        print(f"  {rank:<6} {b!s:>5} {d!s:>5}  {score:>10.4f}  {chunk.file} | {search._short(chunk.header, 50)}")
    print("\n(ไฟล์ที่ถูกของข้อนี้คือ 1345184 หัวข้อ Board lot)")
    print(
        "สังเกต: คะแนน RRF ของอันดับต้นๆ ห่างกันน้อยมาก เพราะ RRF ไม่รู้ว่าแต่ละวิธีมั่นใจแค่ไหน"
        "\n        ชิ้นที่ได้อันดับกลางๆ จากทั้งสองวิธีจึงแซงชิ้นที่ได้อันดับ 1 จากวิธีเดียวได้"
        "\n        ถ้าวิธีหนึ่งพลาดบ่อย ก็จะดึงผลรวมให้แย่ลงด้วย (ดูตารางในส่วนที่ 5)"
    )


def rerank_demo() -> None:
    line("ส่วนที่ 4: reranker จัดอันดับผู้เข้ารอบใหม่")
    print("embedding แปลงคำถามกับเอกสารเป็นเวกเตอร์แยกกัน (bi-encoder) เร็ว เพราะคำนวณเวกเตอร์เอกสารไว้ก่อนได้")
    print("reranker อ่านคำถามคู่กับเอกสารพร้อมกัน (cross-encoder) จึงเห็นว่าเอกสารตอบคำถามตรงจุดไหม แม่นกว่าแต่ช้ากว่ามาก")
    print(f"วิธีใช้: ให้ hybrid คัดผู้เข้ารอบ {semantic.CANDIDATES} ชิ้นก่อน แล้วให้ reranker ให้คะแนนเฉพาะผู้เข้ารอบ\n")

    query = "ความเสี่ยงของกองทุนรวมมีอะไรบ้าง"
    hybrid = semantic.HybridSearch(search.get_index(), semantic.get_dense_index())
    fused = hybrid.search(query, k=semantic.CANDIDATES)
    reranker = semantic.get_reranker()
    reranker.rerank(query, fused[:2], k=1)  # อุ่นเครื่อง
    start = time.perf_counter()
    reranked = reranker.rerank(query, fused, k=3)
    ms = (time.perf_counter() - start) * 1000
    expected = "1345201.txt"
    print(f"คำถาม: {query}  (ไฟล์ที่ถูก: {expected} หัวข้อประเภทของความเสี่ยงของกองทุนรวม)")
    print("\nก่อน rerank (hybrid 3 อันดับแรก):")
    show_results(fused[:3], width=80, score_fmt="6.4f")
    print(f"\nหลัง rerank (ให้คะแนน {len(fused)} ชิ้นใช้เวลา {ms:.0f} ms, คะแนน 0-1):")
    show_results(reranked, width=80, score_fmt="6.3f")
    before = sum(c.file == expected for c, _ in fused[:3])
    after = sum(c.file == expected for c, _ in reranked)
    print(f"\nชิ้นจากไฟล์ที่ถูกใน 3 อันดับแรก: ก่อน rerank {before} ชิ้น -> หลัง rerank {after} ชิ้น")
    print("ยิ่งส่งชิ้นที่ตรงคำถามให้ LLM มากเท่าไร คำตอบก็ยิ่งครบ และ prompt ไม่เปลืองไปกับชิ้นที่ไม่เกี่ยว")


def eval_demo() -> None:
    line("ส่วนที่ 5: วัดผลทุกวิธีด้วยชุดทดสอบเดียวกัน")
    questions = load_questions()
    kinds = sorted({q["kind"] for q in questions}, reverse=True)
    bm25 = search.get_index()
    reranker = semantic.get_reranker()

    methods = {"BM25 (บทที่ 4)": lambda q: bm25.search(q, 3)}
    for name in semantic.EMBED_MODELS:
        dense = semantic.get_dense_index(name)
        methods[f"embedding {name}"] = lambda q, d=dense: d.search(q, 3)
    for name in semantic.EMBED_MODELS:
        hybrid = semantic.HybridSearch(bm25, semantic.get_dense_index(name))
        methods[f"hybrid BM25+{name}"] = lambda q, h=hybrid: h.search(q, 3)
    for name in semantic.EMBED_MODELS:
        dense = semantic.get_dense_index(name)
        methods[f"embedding+rerank {name}"] = lambda q, d=dense: reranker.rerank(q, d.search(q, semantic.CANDIDATES), 3)
    for name in semantic.EMBED_MODELS:
        hybrid = semantic.HybridSearch(bm25, semantic.get_dense_index(name), reranker)
        methods[f"hybrid+rerank {name}"] = lambda q, h=hybrid: h.search(q, 3)

    print(f"ชุดทดสอบ {len(questions)} ข้อ: " + ", ".join(f"{k} {sum(q['kind'] == k for q in questions)} ข้อ" for k in kinds))
    print("hit@1 = อันดับ 1 ถูก | hit@3 = มีไฟล์ที่ถูกใน 3 อันดับแรก | ms = เวลาค้นเฉลี่ยต่อคำถาม\n")
    header = f"{'วิธี':<28}" + "".join(f"{kind + ' hit@1/@3':>20}" for kind in kinds) + f"{'รวม hit@3':>12}{'ms':>7}"
    print(header)
    print("-" * len(header))
    all_rows = {}
    for name, fn in methods.items():
        rows, ms = evaluate(fn, questions)
        all_rows[name] = rows
        cells = ""
        for kind in kinds:
            subset = [r for r in rows if r["kind"] == kind]
            h1 = sum(r["rank"] == 1 for r in subset)
            h3 = sum(r["rank"] is not None for r in subset)
            cells += f"{h1:>2}/{len(subset)} / {h3:>2}/{len(subset)}".rjust(20)
        total = sum(r["rank"] is not None for r in rows)
        print(f"{name:<28}{cells}{f'{total}/{len(rows)}':>12}{ms:>7.0f}")

    chosen = f"hybrid+rerank {semantic.DEFAULT_EMBED}"
    print(f"\nข้อที่ยังพลาดของ {chosen} (วิธีที่ search_docs() ใช้):")
    misses = [r for r in all_rows[chosen] if r["rank"] is None]
    for r in misses:
        print(f"  [{r['kind']}] {r['question']}")
        print(f"      ควรได้ {r['expected']} แต่ได้ {r['files']}")
    if not misses:
        print("  (ไม่มี)")
    if torch.cuda.is_available():
        print(f"\nหน่วยความจำ GPU ที่ใช้สูงสุดในบทนี้: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    print(
        "\nวิธีอ่านตาราง:"
        "\n  - embedding เทียบ BM25: ข้อถามอ้อมดีขึ้นแค่ไหน และเสียข้อศัพท์ตรงไปไหม"
        "\n  - hybrid เทียบ embedding อย่างเดียว: RRF ให้น้ำหนักสองวิธีเท่ากัน ถ้าวิธีหนึ่งอ่อนกว่ามาก hybrid อาจแย่ลง"
        "\n  - แถว +rerank: reranker ดูคำถามคู่กับเอกสาร จึงแก้อันดับที่ RRF เรียงผิดได้ แลกกับเวลาที่เพิ่มขึ้น"
        "\n  - embedding+rerank เทียบ hybrid+rerank: บอกว่า BM25 ยังช่วยอะไรอยู่ไหม"
        "\n    ถ้าเท่ากัน ก็ยังควรเก็บ BM25 ไว้ เพราะแทบไม่เสียเวลา และช่วยคำถามที่มีชื่อเฉพาะหรือรหัสหุ้น ซึ่งชุดทดสอบนี้ยังไม่มี"
        "\n  - ชุดทดสอบเล็ก ต่างกัน 1-2 ข้อยังสรุปไม่ได้ว่าวิธีไหนดีกว่า ควรเพิ่มคำถามจากผู้ใช้จริงเรื่อยๆ"
        "\n  - เวลาค้นหลักสิบถึงร้อย ms ยังน้อยมากเมื่อเทียบกับเวลาที่ LLM ใช้สร้างคำตอบ (หลายวินาที)"
        "\n  - เปลี่ยนโมเดล embedding ที่ search_docs() ใช้ได้ด้วยตัวแปรแวดล้อม CHATBOT_EMBED"
    )


def search_loop() -> None:
    print("พิมพ์คำค้น จะแสดงผล BM25 เทียบกับ hybrid + rerank (พิมพ์ \"ออก\" เพื่อจบ)")
    bm25 = search.get_index()
    hybrid = semantic.get_hybrid()
    while True:
        try:
            query = input("\nค้นหา: ").strip()
        except EOFError:
            break
        if query.lower() in {"ออก", "exit", "quit"}:
            break
        if not query:
            continue
        print("BM25:")
        show_results(bm25.search(query, 3), width=80)
        print("hybrid + rerank:")
        show_results(hybrid.search(query, 3), width=80, score_fmt="6.3f")


def main() -> None:
    ap = argparse.ArgumentParser(description="บทที่ 4b: embedding + hybrid + reranker")
    ap.add_argument("--part", type=int, choices=[1, 2, 3, 4, 5], help="ทำเฉพาะส่วนนี้")
    ap.add_argument("--search", action="store_true", help="พิมพ์คำค้นเอง")
    args = ap.parse_args()

    if args.search:
        search_loop()
        return
    parts = {1: embedding_demo, 2: dense_demo, 3: rrf_demo, 4: rerank_demo, 5: eval_demo}
    for number, fn in parts.items():
        if args.part in (None, number):
            fn()


if __name__ == "__main__":
    main()
