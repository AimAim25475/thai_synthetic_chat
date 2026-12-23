"""บทที่ 4: ค้นเอกสารด้วย BM25 และ RAG แบบง่าย

รัน (จากโฟลเดอร์ thai_synthetic_data_generator):
    .venv\\Scripts\\python chatbot\\04_search.py             ทั้งบท
    .venv\\Scripts\\python chatbot\\04_search.py --no-llm    ข้ามส่วนที่ 5 (ไม่โหลดโมเดล)
    .venv\\Scripts\\python chatbot\\04_search.py --search    พิมพ์คำค้นเอง ดูผลค้น
    .venv\\Scripts\\python chatbot\\04_search.py --ask       ถามคำถาม บอทตอบจากเอกสาร (RAG)

โค้ดค้นหาที่ใช้จริงอยู่ใน chatbot/search.py
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

from pythainlp.corpus import thai_stopwords

import search

# ตั้ง UTF-8 เอง เพราะ llm (ซึ่งตั้งให้) ถูก import เฉพาะตอนใช้โมเดล จะได้ไม่ต้องโหลด torch
for _stream in (sys.stdout, sys.stderr, sys.stdin):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")

EVAL_FILE = Path(__file__).resolve().parent / "eval" / "retrieval_questions.json"


def line(title: str) -> None:
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def show_results(results, width: int = 110) -> None:
    if not results:
        print("  (ไม่พบ)")
    for rank, (chunk, score) in enumerate(results, 1):
        print(f"  {rank}. คะแนน {score:5.2f} | {chunk.file} | {search._short(chunk.header, 70)}")
        print(f"     {search._short(chunk.text, width)}")


def chunk_demo() -> None:
    line("ส่วนที่ 1: แบ่งเอกสารเป็นชิ้น (chunking)")
    chunks = search.load_chunks()
    lengths = [len(c.text) for c in chunks]
    files = len({c.file for c in chunks})
    print(f"เอกสาร {files} ไฟล์ -> {len(chunks)} ชิ้น (ตั้งไว้ไม่เกิน {search.MAX_CHARS} ตัวอักษรต่อชิ้น)")
    print(f"ความยาวต่อชิ้น: ต่ำสุด {min(lengths)} | กลาง {statistics.median(lengths):.0f} | สูงสุด {max(lengths)} ตัวอักษร")
    print("\nทำไมต้องแบ่ง: ไฟล์ใหญ่สุดยาว 14,748 token (บทที่ 1) ถ้าส่งทั้งไฟล์ทุกครั้งจะช้าและเปลือง")
    print("ส่งแค่ 3 ชิ้นที่เกี่ยวข้อง ใช้ประมาณ 1,000 token (ดูตัวเลขจริงในส่วนที่ 5)")
    print("\nวิธีแบ่ง: ตัดตามหัวข้อในเอกสารก่อน ถ้าหัวข้อยาวเกินค่อยตัดตามย่อหน้า")
    print("แต่ละชิ้นจำชื่อเรื่องและหัวข้อของตัวเองไว้ (header) ช่วยให้ค้นเจอและบอกแหล่งที่มาได้")

    example = next(c for c in chunks if c.file == "1345141.txt")
    print(f"\nตัวอย่างชิ้นที่ {example.id}:")
    print(f"  ไฟล์   : {example.file}")
    print(f"  header : {example.header}")
    print("  เนื้อหา: " + example.text.replace("\n", "\n           ")[:600])


STOPWORD_CHOICES = {
    "ไม่ตัดเลย": frozenset(),
    "รายการของ pythainlp": frozenset(thai_stopwords()),
    "เฉพาะคำถาม/คำเชื่อม": search.QUESTION_WORDS,
}


def tokenize_demo() -> None:
    line("ส่วนที่ 2: ตัดคำก่อนค้น")
    text = "ภาษีดอกเบี้ยจากตราสารหนี้ต้องหักเท่าไร"
    print(f"ข้อความ: {text}")
    print(f"  .split() แบบภาษาอังกฤษ: {text.split()}")
    print("  -> ได้ก้อนเดียวทั้งประโยค เพราะภาษาไทยไม่เว้นวรรคระหว่างคำ ค้นคำว่า 'ภาษี' ไม่เจอ")
    print(f"  ตัดคำด้วย pythainlp    : {search.tokenize(text, frozenset())}")

    text = "ตลาดหลักทรัพย์เริ่มเปิดซื้อขายกี่โมง"
    print(f"\nstopword คือคำที่ตัดทิ้งก่อนค้นเพราะไม่ช่วยแยกเอกสาร เช่น คือ อะไร ไหม")
    print(f"ข้อความ: {text}")
    for name, stop in STOPWORD_CHOICES.items():
        print(f"  {name:<22}: {search.tokenize(text, stop)}")
    print("  -> รายการของ pythainlp ตัด 'เริ่ม' และ 'เปิด' ทิ้งไปด้วย ทั้งที่เป็นคำสำคัญของคำถามนี้")


def bm25_demo() -> None:
    line("ส่วนที่ 3: BM25 ให้คะแนนอย่างไร")
    index = search.get_index()
    query = "ภาษีดอกเบี้ยจากตราสารหนี้ต้องหักเท่าไร"
    tokens = index.query_tokens(query)
    print(f"คำถาม: {query}")
    print(f"คำที่ใช้ค้น: {tokens}")
    print("\nIDF (ยิ่งคำหายากในเอกสารทั้งหมด ยิ่งมีน้ำหนักมาก):")
    for token in tokens:
        df = sum(1 for doc in index.bm25.doc_freqs if token in doc)
        print(f"  {token:<12} พบใน {df:>3} จาก {len(index.chunks)} ชิ้น -> IDF {index.bm25.idf.get(token, 0):.2f}")
    print("\nคะแนนของแต่ละชิ้น = ผลรวมของ (IDF ของคำ x จำนวนครั้งที่คำนั้นโผล่ในชิ้น)")
    print("โดยคำที่โผล่ซ้ำได้คะแนนเพิ่มน้อยลงเรื่อยๆ และชิ้นที่ยาวมากถูกหักคะแนนลงบ้าง\n")
    print("ผลค้น 3 อันดับแรก:")
    show_results(index.search(query, k=3))


def evaluate(index: search.SearchIndex, questions: list[dict], k: int = 3) -> list[dict]:
    rows = []
    for q in questions:
        results = index.search(q["question"], k=k)
        files = [c.file.removesuffix(".txt") for c, _ in results]
        rank = next((i + 1 for i, f in enumerate(files) if f in q["expected"]), None)
        rows.append({**q, "rank": rank, "files": files})
    return rows


def eval_demo() -> None:
    line("ส่วนที่ 4: วัดผลการค้น")
    questions = json.loads(EVAL_FILE.read_text(encoding="utf-8"))
    kinds = sorted({q["kind"] for q in questions}, reverse=True)
    print(f"ชุดทดสอบ {len(questions)} ข้อ ใน {EVAL_FILE.relative_to(EVAL_FILE.parents[2])}")
    print("แต่ละข้อมีไฟล์ที่มีคำตอบจริง (ตรวจจากเนื้อหาเอกสาร) แล้ววัดว่าค้นเจอไฟล์นั้นในอันดับเท่าไร")
    print("  hit@1 = อันดับ 1 ถูก | hit@3 = มีไฟล์ที่ถูกอยู่ใน 3 อันดับแรก\n")

    chunks = search.load_chunks()
    header = f"{'stopword':<22}" + "".join(f"{kind + ' (hit@1 / hit@3)':>28}" for kind in kinds)
    print(header)
    print("-" * len(header))
    chosen_rows = []
    for name, stop in STOPWORD_CHOICES.items():
        rows = evaluate(search.SearchIndex(chunks, stop), questions)
        cells = []
        for kind in kinds:
            subset = [r for r in rows if r["kind"] == kind]
            h1 = sum(r["rank"] == 1 for r in subset)
            h3 = sum(r["rank"] is not None for r in subset)
            cells.append(f"{h1:>2}/{len(subset)}  /  {h3:>2}/{len(subset)}".rjust(28))
        print(f"{name:<22}" + "".join(cells))
        if stop is search.QUESTION_WORDS:
            chosen_rows = rows

    print("\nข้อที่ค้นไม่เจอ (ใช้ stopword เฉพาะคำถาม/คำเชื่อม ซึ่งเป็นค่าที่ search.py ใช้):")
    for r in chosen_rows:
        if r["rank"] is None:
            print(f"  [{r['kind']}] {r['question']}")
            print(f"      ควรได้ {r['expected']} แต่ได้ {r['files']}")
    print(
        "\nสรุป:"
        "\n  - BM25 เก่งเมื่อคำถามใช้ศัพท์เดียวกับเอกสาร เช่น DW, NVDR, Yield Curve"
        "\n  - ถามอ้อมด้วยคำอื่น เช่น 'หุ้นถูกแบ่งเป็นหลายตัว' แทน 'การแตกหุ้น' BM25 ค้นไม่เจอ"
        "\n    วิธีแก้คือค้นตามความหมาย (embedding) หรือให้ LLM เขียนคำค้นใหม่ด้วยศัพท์ที่เอกสารใช้ (บทที่ 5)"
        "\n  - คำถามกว้างอย่าง 'ความเสี่ยงของกองทุนรวม' มีหลายชิ้นใช้คำเดียวกัน คะแนนจึงใกล้กันจนชิ้นที่ถูกหลุดจาก 3 อันดับแรก"
        f"\n  - ชุดทดสอบมีแค่ {len(questions)} ข้อ ใช้ดูแนวโน้มได้ แต่ยังสรุปตัวเลขละเอียดไม่ได้"
        "\n  - บท 4b จะลองค้นตามความหมาย (embedding) แล้วเทียบกับ BM25 ด้วยชุดทดสอบเดียวกัน"
    )


RAG_SYSTEM = (
    "คุณคือผู้ช่วยด้านการลงทุน ตอบเป็นภาษาไทย สั้นและชัดเจน "
    "ตอบโดยใช้ข้อมูลจากเอกสารที่ได้รับเท่านั้น และบอกเลขเอกสารที่ใช้ เช่น [1] "
    "ถ้าเอกสารไม่มีคำตอบ ให้ตอบว่า \"ไม่พบข้อมูลนี้ในเอกสาร\""
)


def rag_messages(question: str, k: int = 3) -> list[dict]:
    """RAG: ค้นเอกสารก่อน แล้วใส่ผลค้นลงใน prompt พร้อมคำถาม"""
    documents = search.search_docs(question, k=k)
    return [
        {"role": "system", "content": RAG_SYSTEM},
        {"role": "user", "content": f"เอกสาร:\n{documents}\n\nคำถาม: {question}"},
    ]


def rag_demo() -> None:
    import llm

    line("ส่วนที่ 5: RAG = ค้นเอกสาร + ให้ LLM ตอบจากเอกสาร")
    question = "ตลาดหลักทรัพย์ไทยจะหยุดการซื้อขายชั่วคราว (Circuit breaker) เมื่อ SET Index ลดลงกี่เปอร์เซ็นต์ และหยุดนานเท่าไร"
    print(f"คำถาม: {question}  (ใช้ temperature 0)\n")

    plain = llm.generate([{"role": "user", "content": question}], temperature=0, max_new_tokens=200)
    print(f"--- ไม่มีเอกสาร (ตอบจากความจำของโมเดล) ---\n{plain}\n")

    messages = rag_messages(question)
    answer = llm.generate(messages, temperature=0, max_new_tokens=200)
    prompt_tokens = llm.count_tokens(llm.build_prompt(messages))
    print(f"--- มีเอกสาร 3 ชิ้น (prompt ยาว {prompt_tokens:,} token) ---\n{answer}\n")
    print("เอกสารที่ส่งไป:")
    show_results(search.get_index().search(question, k=3), width=90)
    print(
        "\nสังเกต: ถ้าไม่มีเอกสาร โมเดลมักตอบอย่างมั่นใจแม้ตัวเลขผิด (hallucination) เทียบกับเอกสารด้านล่างได้"
        "\n        คำตอบแบบ RAG ทำตามตัวเลขในเอกสาร และอ้างอิงได้ว่ามาจากเอกสารไหน"
        "\n        แต่ถ้าเอกสารเก่า คำตอบก็เก่าตาม จึงต้องดูแลให้เอกสารเป็นปัจจุบัน"
        "\n        (ควรตรวจกับเว็บไซต์ตลาดหลักทรัพย์ฯ ว่าเกณฑ์ในเอกสารยังใช้อยู่ไหม)"
    )

    question = "Bitcoin ETF คืออะไร"
    answer = llm.generate(rag_messages(question), temperature=0, max_new_tokens=120)
    print(f"\n--- คำถามที่เอกสารไม่มีคำตอบ: {question} ---\n{answer}")
    print("สังเกต: system prompt สั่งให้ตอบว่าไม่พบเมื่อเอกสารไม่มีคำตอบ เพื่อลดการแต่งคำตอบขึ้นเอง")


def search_loop() -> None:
    print("พิมพ์คำค้น (พิมพ์ \"ออก\" เพื่อจบ)")
    index = search.get_index()
    while True:
        try:
            query = input("\nค้นหา: ").strip()
        except EOFError:
            break
        if query.lower() in {"ออก", "exit", "quit"}:
            break
        if not query:
            continue
        tokens = index.query_tokens(query)
        print(f"คำที่ใช้ค้น: {tokens}")
        if not tokens:
            print("  ไม่เหลือคำให้ค้น เพราะทุกคำเป็น stopword ลองใส่คำที่เจาะจงกว่านี้")
            continue
        show_results(index.search(query, k=3))


def ask_loop() -> None:
    import llm

    print("ถามคำถาม บอทจะค้นเอกสารแล้วตอบ (พิมพ์ \"ออก\" เพื่อจบ)")
    llm.get_model()
    while True:
        try:
            question = input("\nคำถาม: ").strip()
        except EOFError:
            break
        if question.lower() in {"ออก", "exit", "quit"}:
            break
        if not question:
            continue
        print("บอท: ", end="", flush=True)
        llm.generate(rag_messages(question), temperature=0.3, max_new_tokens=500, stream=True)
        print("\nที่มา:")
        for rank, (chunk, score) in enumerate(search.get_index().search(question, k=3), 1):
            print(f"  [{rank}] {chunk.file} | {search._short(chunk.header, 70)} (คะแนน {score:.2f})")


def main() -> None:
    ap = argparse.ArgumentParser(description="บทที่ 4: ค้นเอกสารด้วย BM25 และ RAG แบบง่าย")
    ap.add_argument("--part", type=int, choices=[1, 2, 3, 4, 5], help="ทำเฉพาะส่วนนี้")
    ap.add_argument("--no-llm", action="store_true", help="ข้ามส่วนที่ 5 ซึ่งต้องโหลดโมเดล")
    ap.add_argument("--search", action="store_true", help="พิมพ์คำค้นเอง")
    ap.add_argument("--ask", action="store_true", help="ถามคำถาม ให้บอทตอบจากเอกสาร")
    args = ap.parse_args()

    if args.search:
        search_loop()
        return
    if args.ask:
        ask_loop()
        return

    parts = {1: chunk_demo, 2: tokenize_demo, 3: bm25_demo, 4: eval_demo, 5: rag_demo}
    for number, fn in parts.items():
        if args.part not in (None, number):
            continue
        if number == 5 and args.no_llm:
            continue
        fn()


if __name__ == "__main__":
    main()
