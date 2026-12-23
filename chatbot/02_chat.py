"""บทที่ 2: system prompt, role และ chat template

รัน (จากโฟลเดอร์ thai_synthetic_data_generator):
    .venv\\Scripts\\python chatbot\\02_chat.py         ดูตัวอย่าง
    .venv\\Scripts\\python chatbot\\02_chat.py --chat  คุยกับบอทต่อเนื่อง (พิมพ์ "ออก" เพื่อจบ)
"""

from __future__ import annotations

import argparse

import llm

SYSTEM_PROMPT = (
    "คุณคือผู้ช่วยด้านการลงทุนสำหรับมือใหม่ ตอบเป็นภาษาไทย สั้น ชัดเจน และสุภาพ "
    "ถ้าไม่แน่ใจให้บอกตรงๆ ว่าไม่แน่ใจ"
)


def template_demo() -> None:
    print("=" * 70)
    print("ส่วนที่ 1: messages -> prompt ที่โมเดลเห็นจริง")
    print("=" * 70)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "หุ้นกู้คืออะไร"},
        {"role": "assistant", "content": "หุ้นกู้คือตราสารหนี้ที่บริษัทออกเพื่อกู้เงินจากนักลงทุน"},
        {"role": "user", "content": "แล้วเสี่ยงไหม"},
    ]
    print("\nmessages ที่เราส่ง:")
    for m in messages:
        print(f"  {m['role']:>9}: {m['content']}")

    prompt = llm.build_prompt(messages)
    print("\nข้อความที่โมเดลได้รับจริง (หลังผ่าน chat template):\n")
    print(prompt)
    print(f"[ยาว {llm.count_tokens(prompt)} token | system prompt อย่างเดียวใช้ {llm.count_tokens(SYSTEM_PROMPT)} token ซึ่งถูกส่งซ้ำทุกครั้งที่ถาม]")
    print("\nสังเกต: <|im_start|> และ <|im_end|> คือ token พิเศษที่บอกโมเดลว่าข้อความไหนเป็นของใคร")
    print("        บรรทัดสุดท้าย <|im_start|>assistant คือจุดที่โมเดลจะเริ่มเขียนต่อ")


def system_prompt_demo() -> None:
    print("\n" + "=" * 70)
    print("ส่วนที่ 2: system prompt เปลี่ยนคำตอบอย่างไร")
    print("=" * 70)
    print("(ใช้ temperature 0 ทุกข้อ ความต่างจึงมาจาก system prompt อย่างเดียว)")

    cases = [
        ("ไม่มี system prompt", None, "หุ้นกู้คืออะไร"),
        ("กำหนดความยาว", "ตอบไม่เกิน 2 ประโยค ใช้ภาษาทางการ", "หุ้นกู้คืออะไร"),
        (
            "กำหนดบทบาทและผู้ฟัง",
            "คุณเป็นครูที่อธิบายให้นักเรียน ป.6 เข้าใจ ใช้การเปรียบเทียบกับชีวิตประจำวัน ตอบไม่เกิน 3 ประโยค",
            "หุ้นกู้คืออะไร",
        ),
        (
            "กำหนดกฎ (ถามนอกเรื่อง)",
            "คุณตอบได้เฉพาะเรื่องการเงินและการลงทุน ถ้าถูกถามเรื่องอื่นให้ปฏิเสธอย่างสุภาพใน 1 ประโยค",
            "สอนทำต้มยำกุ้งหน่อย",
        ),
    ]

    max_new_tokens = 200
    for title, system, question in cases:
        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": question})
        reply = llm.generate(messages, temperature=0, max_new_tokens=max_new_tokens)
        print(f"\n--- {title} ---")
        if system:
            print(f"system: {system}")
        print(f"user  : {question}")
        print(f"บอท   : {reply}")
        if llm.count_tokens(reply) >= max_new_tokens - 5:
            print(f"[คำตอบถูกตัดกลางทาง เพราะยาวครบ max_new_tokens={max_new_tokens} token ก่อนโมเดลจะจบเอง]")


def chat_loop() -> None:
    print("=" * 70)
    print("คุยกับบอท (พิมพ์ \"ออก\" เพื่อจบ)")
    print(f"system prompt: {SYSTEM_PROMPT}")
    print("=" * 70)

    llm.get_model()  # โหลดโมเดลก่อนเริ่มคุย
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    window = llm.context_window()

    while True:
        try:
            user = input("\nคุณ: ").strip()
        except EOFError:
            break
        if not user:
            continue
        if user.lower() in {"ออก", "exit", "quit"}:
            break

        messages.append({"role": "user", "content": user})
        print("บอท: ", end="", flush=True)
        reply = llm.generate(messages, stream=True)
        messages.append({"role": "assistant", "content": reply})

        used = llm.count_tokens(llm.build_prompt(messages))
        print(f"\n[ประวัติ {len(messages)} ข้อความ = {used:,} token จาก context window {window:,} token]")

    print("\nจบการสนทนา: ประวัติทั้งหมดอยู่ในตัวแปร messages เท่านั้น ปิดโปรแกรมแล้วบอทจะจำอะไรไม่ได้")
    print("บทที่ 3 จะจัดการให้ประวัติไม่ยาวเกิน context window และแยกตามผู้ใช้")


def main() -> None:
    ap = argparse.ArgumentParser(description="บทที่ 2: system prompt และ chat template")
    ap.add_argument("--chat", action="store_true", help="คุยกับบอทต่อเนื่อง")
    args = ap.parse_args()

    if args.chat:
        chat_loop()
    else:
        template_demo()
        system_prompt_demo()


if __name__ == "__main__":
    main()
