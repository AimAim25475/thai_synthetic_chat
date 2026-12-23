"""บทที่ 5: tool calling (function calling) และ agent loop

รัน (จากโฟลเดอร์ thai_synthetic_data_generator):
    .venv\\Scripts\\python chatbot\\05_agent.py            ทั้งบท
    .venv\\Scripts\\python chatbot\\05_agent.py --part 4   เฉพาะวัดผลการเลือก tool
    .venv\\Scripts\\python chatbot\\05_agent.py --chat     คุยกับ agent เอง (มีความจำ + เรียก tool ได้)

โค้ด agent ที่ใช้จริงอยู่ใน chatbot/agent.py
"""

from __future__ import annotations

import argparse
import inspect
import json
import time
from pathlib import Path

import llm  # import ก่อน เพื่อตั้ง stdout เป็น UTF-8
import agent
import search
import semantic
from memory import ChatMemory

ROUTING_FILE = Path(__file__).resolve().parent / "eval" / "tool_routing.json"
CALC_QUESTION = "ลงทุนเดือนละ 3,000 บาท 25 ปี ผลตอบแทนเฉลี่ย 7% ต่อปี จะมีเงินเท่าไร"


def line(title: str) -> None:
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def agent_messages(text: str) -> list[dict]:
    return [{"role": "system", "content": agent.AGENT_SYSTEM}, {"role": "user", "content": text}]


def show_step(step: agent.Step) -> None:
    args = json.dumps(step.arguments, ensure_ascii=False)
    print(f"  [เรียก {step.name}] {args}")
    print(f"      ผล: {search._short(step.result, 150)}")


def tool_demo() -> None:
    line("ส่วนที่ 1: tool = ฟังก์ชัน Python + คำอธิบายให้โมเดลอ่าน")
    fn = agent.calculate_investment
    print(f"ฟังก์ชัน: {inspect.getsource(fn).splitlines()[0].rstrip(':')}")
    print("type hint และ docstring ของฟังก์ชันถูกแปลงเป็น JSON schema แบบนี้ (agent.tool_schema):")
    print(json.dumps(agent.tool_schema(fn), ensure_ascii=False, indent=2))

    messages = agent_messages("สวัสดีครับ")
    with_tools = llm.build_prompt(messages, tools=agent.SCHEMAS)
    without = llm.build_prompt(messages)
    start = with_tools.index("# Tools")
    end = with_tools.index("<|im_end|>", start)
    print("\nchat template เอา schema ของทุก tool ไปต่อท้าย system prompt พร้อมวิธีเรียก:")
    print("-" * 70)
    print(with_tools[start:end])
    print("-" * 70)
    extra = llm.count_tokens(with_tools) - llm.count_tokens(without)
    print(f"prompt ยาว {llm.count_tokens(without)} token ถ้าไม่มี tool และ {llm.count_tokens(with_tools)} token ถ้ามี tool")
    print(f"-> tool {len(agent.SCHEMAS)} ตัวใช้ {extra} token ทุกครั้งที่ส่ง ยิ่งมี tool มาก prompt ยิ่งยาว และโมเดลเล็กยิ่งเลือกผิดง่าย")
    print("\nคำอธิบาย tool สำคัญมาก: โมเดลเห็นแค่ชื่อ คำอธิบาย และ parameter ไม่เห็นโค้ดข้างใน")
    print("จึงต้องเขียนให้ชัดว่า tool ทำอะไร ใช้เมื่อไร และแต่ละ parameter ใส่ค่าแบบไหน (เช่น 7 หมายถึง 7%)")


def one_call_demo() -> None:
    line("ส่วนที่ 2: โมเดลเขียนข้อความขอเรียก tool โค้ดของเราเป็นคนรัน")
    print(f"คำถาม: {CALC_QUESTION}  (temperature 0)\n")
    raw = llm.generate(agent_messages(CALC_QUESTION), tools=agent.SCHEMAS, temperature=0, max_new_tokens=200)
    print(f"ข้อความดิบที่โมเดลสร้าง:\n{raw}\n")
    content, calls, errors = agent.parse_tool_calls(raw)
    if not calls:
        print(f"รอบนี้โมเดลไม่ได้เรียก tool (ข้อผิดพลาด: {errors or '-'})")
        return
    call = calls[0]
    print(f"โค้ดของเราแยก JSON ออกมาได้: name = {call['name']}, arguments = {call['arguments']}")
    result = agent.run_tool(call["name"], call["arguments"])
    print(f"แล้วเรียกฟังก์ชัน Python จริง: {call['name']}(**arguments)")
    print(f"ผล: {result}")
    print("\nผลนี้จะถูกส่งกลับให้โมเดลเป็นข้อความ role \"tool\" แล้วโมเดลค่อยเขียนคำตอบให้ผู้ใช้ (ส่วนที่ 3)")

    print("\n--- เทียบกับให้โมเดลคิดเลขเอง (ไม่มี tool) ---")
    plain = llm.generate(
        [{"role": "system", "content": "คุณคือผู้ช่วยด้านการลงทุน ตอบเป็นภาษาไทย"}, {"role": "user", "content": CALC_QUESTION}],
        temperature=0,
        max_new_tokens=400,
    )
    print(plain)
    if llm.count_tokens(plain) >= 395:
        print("(คำตอบถูกตัดที่ 400 token)")
    invested, future = agent.future_value(3000, 25, 7)
    digits = f"{future:.0f}"[:4]
    found = digits in plain.replace(",", "") or f"{future / 1e6:.2f} ล้าน" in plain
    print(f"\nคำตอบที่ถูก (คำนวณด้วย Python): {future:,.0f} บาท")
    print(f"คำตอบของโมเดลมีตัวเลขนี้ไหม: {'มี' if found else 'ไม่มี'}")
    print("LLM คิดเลขด้วยการเดา token ทีละตัว เลขยาวๆ หรือสูตรทบต้นจึงผิดง่าย งานที่ต้องแม่นยำจึงควรส่งให้โค้ดทำ")


def loop_demo() -> None:
    line("ส่วนที่ 3: agent loop = ให้โมเดลเรียก tool วนไปจนได้คำตอบ")
    print("1) ส่งคำถาม + tool  2) ถ้าโมเดลขอเรียก tool ให้รันแล้วส่งผลกลับ  3) วนจนโมเดลตอบเป็นข้อความธรรมดา")
    print("ส่วนนี้ปิด retrieve_first เพื่อดูว่าโมเดลเลือกเองทั้งหมด (ตอนใช้งานจริงระบบค้นเอกสารให้ก่อนเสมอ ดู CHANGELOG.md)\n")
    questions = [
        CALC_QUESTION,
        "ถ้าหุ้นทั้งตลาดร่วงหนักๆ เขาจะหยุดให้ซื้อขายไหม",
        "สวัสดีครับ วันนี้ว่างเลยแวะมาทัก",
    ]
    results = []
    for question in questions:
        print(f"คำถาม: {question}")
        start = time.perf_counter()
        result = agent.run(agent_messages(question), on_step=show_step, retrieve_first=False)
        seconds = time.perf_counter() - start
        for text in result.discarded:
            print(f"  [ทิ้งข้อความที่โมเดลเขียนก่อนเรียก tool] {search._short(text, 110)}")
        print(f"คำตอบ ({len(result.steps)} tool, {seconds:.1f} วินาที):\n{result.answer}\n")
        results.append(result)

    search_steps = [s for s in results[1].steps if s.name == "search_docs"]
    if search_steps:
        print(f"สังเกต: ผู้ใช้ถามว่า \"{questions[1]}\"")
        print(f"        แต่โมเดลค้นด้วยคำว่า \"{search_steps[0].arguments.get('query')}\" คือเขียนคำค้นใหม่เอง (query rewriting)")
    print("        คำทักทายไม่ต้องค้นเอกสาร โมเดลตัดสินเองจากคำอธิบายใน system prompt (โปรเจกต์เดิมใช้ตัวแยกประเภทข้อความแยกต่างหาก)")
    if any(r.discarded for r in results):
        print(
            "        บางครั้งโมเดลเขียนคำตอบเดาไว้ก่อนเรียก tool (บรรทัด [ทิ้งข้อความ...]) ข้อความนั้นเขียนก่อนเห็นเอกสาร"
            "\n        ถ้าเก็บไว้ในประวัติ รอบถัดไปโมเดลมักลอกคำตอบเดาเดิมแทนที่จะอ่านผลค้น agent.py จึงทิ้งไป"
        )
    print(
        "        ผลของ search_docs มีคำสั่งวิธีตอบต่อท้ายด้วย (agent.ANSWER_RULES) ตามแนวคิดว่าโมเดลเล็กทำตามคำสั่ง"
        "\n        ที่อยู่ใกล้จุดเริ่มเขียนคำตอบได้ดีกว่า แต่บทที่ 7 วัดแล้วว่าผลไม่ต่างจากไม่มีคำสั่งนี้"
        "\n        (คำตอบข้อหยุดซื้อขายข้างบนยังขึ้นต้นว่า \"ไม่ใช่\" ทั้งที่เอกสารบอกว่าหยุดชั่วคราว)"
    )

    print("\nข้อความทั้งหมดของคำถามแรก ที่ส่งให้โมเดลในรอบสุดท้าย:")
    for i, m in enumerate(results[0].messages, 1):
        if m.get("tool_calls"):
            calls = ", ".join(f"{c['function']['name']}({json.dumps(c['function']['arguments'], ensure_ascii=False)})" for c in m["tool_calls"])
            text = f"ขอเรียก tool: {calls}"
        else:
            text = m["content"]
        print(f"  {i}. {m['role']:<10} {search._short(text, 100)}")
    prompt = llm.build_prompt(results[0].messages[:-1], tools=agent.SCHEMAS)
    start = prompt.rindex("<|im_start|>assistant\n<tool_call>")
    print("\nใน prompt จริง ผลของ tool ถูกห่อด้วย <tool_response> แล้วส่งในฐานะ user:")
    print("-" * 70)
    print(prompt[start:].rstrip())
    print("-" * 70)


def routing_eval() -> None:
    line("ส่วนที่ 4: วัดผลว่าโมเดลเลือก tool ถูกไหม")
    cases = json.loads(ROUTING_FILE.read_text(encoding="utf-8"))
    print(f"ชุดทดสอบ {len(cases)} ข้อ ใน {ROUTING_FILE.relative_to(ROUTING_FILE.parents[2])}")
    print("ดูแค่รอบแรกว่าโมเดลเรียก tool อะไร (none = ตอบเลย) ข้อคำนวณตรวจค่า arguments ด้วย\n")
    rows = []
    start = time.perf_counter()
    for case in cases:
        name, args, _ = agent.first_choice(agent_messages(case["message"]))
        ok = name == case["expected"]
        args_ok = None
        if ok and "arguments" in case:
            args_ok = all(float(args.get(k, -1)) == float(v) for k, v in case["arguments"].items())
        rows.append({**case, "got": name, "args": args, "ok": ok, "args_ok": args_ok})
        mark = "ถูก" if ok and args_ok is not False else "ผิด"
        detail = json.dumps(args, ensure_ascii=False) if args else ""
        print(f"  {mark:<3} {case['expected']:<21} -> {name:<21} {search._short(case['message'], 45):<47} {search._short(detail, 60)}")
    seconds = time.perf_counter() - start

    print("\nสรุปตามประเภท:")
    for expected in dict.fromkeys(c["expected"] for c in cases):
        subset = [r for r in rows if r["expected"] == expected]
        correct = sum(r["ok"] for r in subset)
        line_text = f"  {expected:<21} เลือกถูก {correct}/{len(subset)}"
        with_args = [r for r in subset if r["args_ok"] is not None]
        if with_args:
            line_text += f" | ค่า arguments ถูก {sum(r['args_ok'] for r in with_args)}/{len(with_args)}"
        print(line_text)
    print(f"ใช้เวลา {seconds:.0f} วินาที ({seconds / len(cases):.1f} วินาทีต่อข้อ)")
    print(
        "\nเทียบกับโปรเจกต์เดิม: ใช้ตัวแยกประเภทข้อความ (classifier) แยกว่าเป็นคำถามหรือคุยเล่น แต่ไฟล์โมเดลหายไป ทุกข้อความจึงไปทางคุยเล่นหมด"
        "\nตอนนี้ให้ LLM ตัดสินจากคำอธิบาย tool แทน ไม่ต้องเทรนโมเดลแยก และเพิ่ม tool ใหม่ได้โดยไม่ต้องเทรนใหม่"
        "\nแต่ต้องวัดผลแบบนี้ทุกครั้งที่แก้ system prompt หรือคำอธิบาย tool เพราะคำไม่กี่คำก็เปลี่ยนการเลือกของโมเดลได้"
    )


def memory_demo() -> None:
    line("ส่วนที่ 5: agent + ความจำ (ChatMemory จากบทที่ 3)")
    memory = ChatMemory(agent.AGENT_SYSTEM, max_prompt_tokens=2000)
    turns = [
        "DW คืออะไร",
        "แล้วมันต่างจากวอแรนต์ยังไง",
        "ถ้าผมลงทุนเดือนละ 2,000 บาท 20 ปี ได้ 5% ต่อปี จะมีเงินเท่าไร",
    ]
    all_steps: list[list[agent.Step]] = []
    for text in turns:
        steps: list[agent.Step] = []
        print(f"\nผู้ใช้: {text}")

        def respond(messages: list[dict]) -> str:
            result = agent.run(messages, on_step=show_step, retrieve_first=False)
            steps.extend(result.steps)
            return result.answer

        reply, _ = memory.chat("demo", text, respond=respond)
        all_steps.append(steps)
        print(f"บอท: {reply}")
        print(f"  (ประวัติ + system prompt ที่ส่งให้โมเดล {memory.last_prompt_tokens} token ไม่รวม tool)")

    follow_up = [s for s in all_steps[1] if s.name == "search_docs"]
    if follow_up:
        query = str(follow_up[0].arguments.get("query", ""))
        resolved = "DW" in query.upper() or "อนุพันธ์" in query
        print(f"\nสังเกต: คำถามที่ 2 ใช้คำว่า \"มัน\" โมเดลค้นด้วยคำว่า \"{query}\"")
        print("        " + ("แทน \"มัน\" ด้วย DW จากประวัติแชตได้ถูกต้อง" if resolved else "ไม่ได้ใส่ DW ลงไปในคำค้น ผลค้นจึงอาจไม่ตรง ลองแก้คำอธิบาย parameter query ใน agent.py"))
    else:
        print(
            "\nสังเกต: คำถามที่ 2 โมเดลไม่ได้ค้นเอกสาร แต่ตอบจากประวัติแชตหรือความรู้ของตัวเอง ทั้งที่ system prompt สั่งให้ค้นก่อนตอบ"
            "\n        คำตอบจึงไม่ได้อิงเอกสาร (agent.check_citations ลบเลขอ้างอิงที่โมเดลใส่มาเองออกแล้ว เพราะรอบนี้ไม่มีเอกสารให้อ้าง)"
            "\n        นี่คือข้อจำกัดของโมเดล 4B: ทำตามคำสั่งยาวๆ ได้ไม่ครบ โดยเฉพาะเมื่อมีประวัติแชตยาวขึ้น"
            "\n        ทางแก้ที่ใช้จริงคือให้โค้ดค้นให้ก่อนทุกข้อความ (retrieve_first ของ agent.run ซึ่งส่วนนี้ปิดไว้) ดู CHANGELOG.md"
        )

    stored = memory.session("demo").messages
    print(f"\nสิ่งที่เก็บในความจำ: {len(stored)} ข้อความ ({', '.join(m['role'] for m in stored)})")
    print("เก็บแค่คำถามกับคำตอบสุดท้าย ไม่เก็บ tool call และผลค้น (ผลค้นแต่ละครั้งยาวประมาณ 1,000 token)")
    print("ข้อดี: ประวัติสั้น และคำถามใหม่จะได้ผลค้นที่ตรงกับคำถามนั้น")
    print("ข้อเสีย: ถ้าโมเดลไม่ค้นใหม่ในคำถามต่อเนื่อง มันจะเห็นแค่คำตอบเก่า ไม่เห็นเนื้อหาเอกสาร")


def chat_loop() -> None:
    print("คุยกับ agent ได้เลย ระบบค้นเอกสารให้ก่อนทุกข้อความ และโมเดลเรียกเครื่องคิดเลขเองเมื่อจำเป็น")
    print("คำสั่ง: /reset ล้างความจำ | ออก จบการคุย")
    llm.get_model()
    semantic.get_hybrid()
    memory = ChatMemory(agent.AGENT_SYSTEM, max_prompt_tokens=2000)
    respond = lambda messages: agent.run(messages, on_step=show_step).answer  # temperature 0 เหมือนตอนวัดผลใน routing_eval()
    while True:
        try:
            text = input("\nคุณ: ").strip()
        except EOFError:
            break
        if text.lower() in {"ออก", "exit", "quit"}:
            break
        if not text:
            continue
        if text == "/reset":
            memory.reset("me")
            print("ล้างความจำแล้ว")
            continue
        start = time.perf_counter()
        reply, dropped = memory.chat("me", text, respond=respond)
        print(f"บอท: {reply}")
        note = f", ตัดประวัติเก่าทิ้ง {len(dropped)} ข้อความ" if dropped else ""
        print(f"  ({time.perf_counter() - start:.1f} วินาที, ประวัติ {memory.last_prompt_tokens} token{note})")


def main() -> None:
    ap = argparse.ArgumentParser(description="บทที่ 5: tool calling และ agent loop")
    ap.add_argument("--part", type=int, choices=[1, 2, 3, 4, 5], help="ทำเฉพาะส่วนนี้")
    ap.add_argument("--chat", action="store_true", help="คุยกับ agent เอง")
    args = ap.parse_args()

    if args.chat:
        chat_loop()
        return
    parts = {1: tool_demo, 2: one_call_demo, 3: loop_demo, 4: routing_eval, 5: memory_demo}
    for number, fn in parts.items():
        if args.part in (None, number):
            fn()


if __name__ == "__main__":
    main()
