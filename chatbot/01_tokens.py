"""บทที่ 1: token และ temperature

รัน (จากโฟลเดอร์ thai_synthetic_data_generator):
    .venv\\Scripts\\python chatbot\\01_tokens.py                ทั้งบท
    .venv\\Scripts\\python chatbot\\01_tokens.py --tokens-only  เฉพาะส่วน token (ไม่โหลดโมเดล เร็วกว่า)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from pythainlp import word_tokenize

import llm

CONTEXT_DIR = Path(__file__).resolve().parent.parent / "context"


def show_tokens(text: str) -> None:
    tokenizer = llm.get_tokenizer()
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    # � คือ token ที่เป็นเศษ byte ของอักษรไทย ต้องต่อกับ token ข้างๆ จึงจะเป็นตัวอักษรเต็ม
    pieces = [tokenizer.decode([i]).replace(" ", "␣") for i in ids]
    words = [w for w in word_tokenize(text) if w.strip()]

    print(f"\nข้อความ: {text}")
    print(f"  ตัวอักษร {len(text)} | คำ (pythainlp) {len(words)} | token (LLM) {len(ids)}")
    print(f"  คำ    : {' | '.join(words)}")
    print(f"  token : {' | '.join(pieces)}")
    print(f"  id    : {ids}")


def token_demo() -> None:
    print("=" * 70)
    print("ส่วนที่ 1: ข้อความถูกแบ่งเป็น token อย่างไร")
    print("=" * 70)
    print(f"tokenizer ของ {llm.MODEL_ID} มีคำศัพท์ {len(llm.get_tokenizer()):,} token")

    for text in [
        "หุ้นกู้คืออะไร",
        "ราคาต้นงวดคืออะไร",
        "What is a corporate bond?",
        "กองทุนรวม SSF กับ RMF ต่างกันยังไง",
    ]:
        show_tokens(text)

    print(
        "\nสังเกต: คำที่พบบ่อย (อะไร, ราคา) เป็น token เดียว ส่วนคำที่พบน้อยถูกแบ่งย่อยจนถึงระดับตัวอักษร"
        "\n        ภาษาไทยจึงมักใช้ token มากกว่าภาษาอังกฤษเมื่อสื่อความหมายเท่ากัน"
    )

    files = sorted(CONTEXT_DIR.glob("*.txt"))
    total_chars = total_tokens = 0
    biggest_name, biggest_tokens = "", 0
    for f in files:
        text = f.read_text(encoding="utf-8")
        n = llm.count_tokens(text)
        total_chars += len(text)
        total_tokens += n
        if n > biggest_tokens:
            biggest_name, biggest_tokens = f.name, n

    print(f"\nเอกสารใน context/ ทั้ง {len(files)} ไฟล์")
    print(f"  {total_chars:,} ตัวอักษร = {total_tokens:,} token (เฉลี่ย {total_chars / total_tokens:.1f} ตัวอักษรต่อ token)")
    print(f"  ไฟล์ใหญ่สุด {biggest_name} = {biggest_tokens:,} token")
    print(f"  context window ของโมเดลนี้ = {llm.context_window():,} token")
    print("  ใส่ได้ไม่ได้แปลว่าควรใส่: ยิ่ง prompt ยาวยิ่งช้าและกินหน่วยความจำ จึงค้นเฉพาะส่วนที่เกี่ยวข้องมาใส่ (บทที่ 4-5)")


def next_token_table(messages: list[dict], temperatures=(0.2, 0.6, 1.2), k: int = 8) -> None:
    """ความน่าจะเป็นของ token ถัดไปที่ temperature ต่างกัน: softmax(logits / temperature)"""
    tokenizer, model = llm.get_tokenizer(), llm.get_model()
    prompt = llm.build_prompt(messages)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)

    with torch.no_grad():
        logits = model(**inputs).logits[0, -1].float()

    top_ids = torch.topk(logits, k).indices
    header = "token ถัดไป".ljust(16) + "".join(f"T={t}".rjust(10) for t in temperatures)
    print(header)
    print("-" * len(header))
    probs = {t: torch.softmax(logits / t, dim=-1) for t in temperatures}
    for i in top_ids:
        piece = repr(tokenizer.decode([int(i)]))
        print(piece.ljust(16) + "".join(f"{probs[t][i].item():10.1%}" for t in temperatures))


def temperature_demo() -> None:
    print("\n" + "=" * 70)
    print("ส่วนที่ 2: temperature")
    print("=" * 70)

    messages = [{"role": "user", "content": "ตั้งชื่อร้านกาแฟเปิดใหม่ให้หน่อย ตอบแค่ชื่อเดียว"}]
    print(f"\nprompt: {messages[0]['content']}")
    print("\nความน่าจะเป็นของ token แรกในคำตอบ (8 อันดับแรก):\n")
    next_token_table(messages)

    print("\nลองให้ตอบจริงค่าละ 3 ครั้ง (ตั้ง top_p=1.0 เพื่อให้เห็นผลของ temperature อย่างเดียว)")
    for temperature in (0, 0.6, 1.2):
        print(f"\n  temperature = {temperature}")
        for run in range(1, 4):
            reply = llm.generate(messages, temperature=temperature, top_p=1.0, max_new_tokens=40)
            print(f"    ครั้งที่ {run}: {reply.splitlines()[0] if reply else ''}")

    print(
        "\nสรุป: temperature 0 ได้คำตอบเดิมทุกครั้ง เหมาะกับงานที่ต้องการความแม่นยำหรือรูปแบบตายตัว (เช่น JSON ในบทที่ 5)"
        "\n      temperature สูงขึ้นได้คำตอบหลากหลายขึ้น เหมาะกับงานสร้างสรรค์ เช่น ตั้งชื่อหรือสร้างข้อมูลสังเคราะห์"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="บทที่ 1: token และ temperature")
    ap.add_argument("--tokens-only", action="store_true", help="ทำเฉพาะส่วน token ไม่โหลดโมเดล")
    args = ap.parse_args()

    token_demo()
    if not args.tokens_only:
        temperature_demo()


if __name__ == "__main__":
    main()
