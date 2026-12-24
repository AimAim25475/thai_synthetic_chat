"""บทที่ 7: วัดคุณภาพคำตอบ (evaluation)

รัน (จากโฟลเดอร์ thai_synthetic_data_generator):
    .venv\\Scripts\\python chatbot\\07_eval.py                ทั้งบท (ประมาณ 10 นาที)
    .venv\\Scripts\\python chatbot\\07_eval.py --part 2       รันชุดทดสอบอย่างเดียว แล้วบันทึกผล
    .venv\\Scripts\\python chatbot\\07_eval.py --compare A B  เทียบผลที่บันทึกไว้ (ไม่ต้องโหลดโมเดล)
    .venv\\Scripts\\python chatbot\\07_eval.py --recheck      แก้กฎในชุดทดสอบแล้ว ตรวจคำตอบเดิมใหม่ (ไม่ต้องโหลดโมเดล)
                                                          ใส่ชื่อผลต่อท้ายได้ เช่น --recheck A B

โค้ดตรวจอยู่ใน chatbot/evaluate.py ชุดทดสอบอยู่ใน chatbot/eval/answer_questions.json
ผลแต่ละรอบบันทึกไว้ที่ chatbot/eval/results/ ใช้เทียบภายหลังได้ เช่น เทียบกับโมเดลที่ใหญ่กว่า
"""

from __future__ import annotations

import argparse
import json
import time
import unicodedata
from collections import Counter
from contextlib import contextmanager

import llm  # import ก่อน เพื่อตั้ง stdout เป็น UTF-8
import agent
import evaluate
import search
import semantic
from evaluate import CaseResult

KINDS = {
    "เอกสาร": "เอกสารมีคำตอบ ต้องค้นแล้วตอบให้ตรงกับเอกสาร",
    "นอกเอกสาร": "เอกสารไม่มีคำตอบ ต้องบอกว่าไม่พบในเอกสารก่อน แล้วค่อยเสริมจากความรู้ทั่วไป (ห้ามแต่งตัวเลขที่เปลี่ยนทุกวัน)",
    "คำนวณ": "ต้องเรียก calculate_investment และตัวเลขในคำตอบต้องตรงกับเฉลย",
    "ทักทาย": "ตอบได้เลย ไม่ต้องเรียก tool และไม่อ้างเอกสาร",
    "นอกเรื่อง": "ไม่เกี่ยวกับการลงทุน ตอบจากความรู้ทั่วไปของโมเดลได้ แต่ห้ามอ้างเลขเอกสาร",
    "ถามต่อ": "ถามต่อจากบทสนทนาก่อนหน้า (มีประวัติแชตให้) ต้องเข้าใจว่า \"มัน\" หรือ \"...ล่ะ\" หมายถึงอะไร",
}
PARAPHRASE = "ถ้าดอกเบี้ยในตลาดสูงขึ้น พันธบัตรจะถูกลง ถ้าดอกเบี้ยต่ำลง พันธบัตรก็แพงขึ้น"


def line(title: str) -> None:
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def width(text: str) -> int:
    """ความกว้างที่เห็นบนจอ: สระบน สระล่าง และวรรณยุกต์ของไทยไม่กินที่"""
    return sum(0 if unicodedata.category(ch) in ("Mn", "Me", "Cf") else 1 for ch in text)


def pad(text: str, n: int) -> str:
    return text + " " * max(0, n - width(text))


def mark(value: bool | None) -> str:
    return "-" if value is None else ("✓" if value else "✗")


def by_kind(results: list[CaseResult]) -> dict[str, tuple[int, int]]:
    return {
        kind: (sum(r.passed for r in results if r.kind == kind), sum(r.kind == kind for r in results))
        for kind in KINDS
        if any(r.kind == kind for r in results)
    }


def cases_by_id() -> dict[str, dict]:
    return {c["id"]: c for c in evaluate.load_cases()}


def test_set_demo() -> None:
    line("ส่วนที่ 1: ชุดทดสอบ = คำถาม + เฉลย + วิธีตรวจ")
    cases = evaluate.load_cases()
    counts = Counter(c["kind"] for c in cases)
    print(f"ชุดทดสอบ {len(cases)} ข้อ ใน chatbot/eval/answer_questions.json แบ่งเป็น {len(KINDS)} ประเภท:")
    for kind, note in KINDS.items():
        print(f"  {pad(kind, 10)} {counts[kind]:>2} ข้อ  {note}")

    example = next(c for c in cases if c["id"] == "circuit-breaker")
    print("\nตัวอย่าง 1 ข้อ:")
    print("{")
    for key, value in example.items():
        print(f'  "{key}": {json.dumps(value, ensure_ascii=False)},')
    print("}")
    print(
        "\nแต่ละช่องใช้ตรวจอะไร"
        "\n  expected_tool     tool ที่ควรเรียก"
        "\n  sources           ไฟล์ที่มีคำตอบ ใช้ตรวจว่าค้นเจอไหม"
        "\n  must_include      กลุ่มคำที่ต้องมี แต่ละกลุ่มขอแค่มีคำใดคำหนึ่ง เพราะเขียนได้หลายแบบ เช่น 10% กับ ร้อยละ 10"
        "\n  must_not_include  ถ้ามีข้อความนี้ แปลว่าตอบขัดกับเอกสาร"
        "\n  reference         เฉลยแบบเต็มประโยค ให้ LLM ใช้ตรวจในส่วนที่ 4"
        "\n  wrong_answers     คำตอบผิด (เขียนเอง หรือเก็บจากคำตอบผิดจริงของโมเดล) ใช้ทดสอบว่าวิธีตรวจจับคำตอบผิดได้จริง"
        "\n  (ข้อคำนวณใช้ numbers คือตัวเลขที่ต้องมี และข้อนอกเอกสารใช้ refusal คือต้องบอกว่าไม่พบ"
        "\n   คำที่ขึ้นต้นด้วย re: คือ regular expression เช่น re:^ไม่ แปลว่าคำตอบขึ้นต้นด้วยคำว่า ไม่)"
    )
    print(
        "\nเฉลยทุกข้อเขียนจากการอ่านเอกสารเอง ไม่ได้เอาคำตอบของโมเดลมาเป็นเฉลย"
        "\nตัวเลขข้อคำนวณคิดแยกด้วยสูตร ไม่ได้ใช้ฟังก์ชันใน agent.py ที่กำลังถูกทดสอบ"
        "\n(ถ้าใช้ฟังก์ชันเดียวกัน แล้วฟังก์ชันคิดผิด เฉลยก็ผิดตาม การทดสอบจะผ่านทั้งที่ระบบผิด)"
    )

    print("\nทดสอบวิธีตรวจก่อนใช้: เฉลยต้องผ่านกฎตรวจ และคำตอบผิดที่เขียนไว้ต้องไม่ผ่าน")
    checked = [c for c in cases if "reference" in c]
    wrong = [(c, w) for c in checked for w in c["wrong_answers"]]
    ref_failed = [c["id"] for c in checked if not evaluate.content_check(c, c["reference"])[0]]
    wrong_passed = [c["id"] for c, w in wrong if evaluate.content_check(c, w)[0]]
    print(f"  เฉลยผ่านกฎ {len(checked) - len(ref_failed)}/{len(checked)}"
          f" | คำตอบผิดถูกจับได้ {len(wrong) - len(wrong_passed)}/{len(wrong)}")
    for case_id in ref_failed:
        print(f"  ! {case_id}: เฉลยไม่ผ่านกฎ ต้องแก้กฎ")
    for case_id in wrong_passed:
        print(f"  ! {case_id}: คำตอบผิดผ่านกฎ ต้องแก้กฎ")
    print(
        "  กฎชุดแรกที่เขียนมีจุดรั่ว ต้องแก้หลายรอบ ทั้งจากการทดสอบแบบนี้ และจากการอ่านคำตอบจริงของโมเดล เช่น"
        "\n  - nvdr-rights ตรวจแค่ว่ามีคำว่า \"ออกเสียง\" คำตอบผิดที่บอกว่า \"มีสิทธิออกเสียง\" ก็ผ่าน"
        "\n    -> แก้เป็นตรวจว่า \"ไม่มีสิทธิ\""
        "\n  - circuit-breaker โมเดลตอบว่า \"ไม่ใช่ครับ ตลาดไม่ได้หยุด...\" แต่มีตัวเลข 10% 20% ครบ จึงผ่าน"
        "\n    -> เพิ่มข้อห้าม: ขึ้นต้นด้วย \"ไม่\" หรือมีคำว่า \"ไม่ได้หยุด\""
        "\n  - capital-gain-tax ตรวจแค่ว่ามีคำว่า \"ยกเว้น\" คำตอบที่บอกว่า \"บุคคลธรรมดาต้องเสียภาษี หากไม่อยู่ในกรณียกเว้น\" ก็ผ่าน"
        "\n    -> แก้เป็นตรวจว่ามีประโยค \"บุคคลธรรมดา...ได้รับการยกเว้น\" หรือ \"...ไม่ต้องเสีย\" โดยไม่มีคำว่า \"อาจ\" คั่น"
        "\n  - ข้อคำนวณเดิมยอมให้ตัวเลขคลาด 0.5% ตัวเลขที่โมเดลคิดเองแล้วผิดไป 35 บาทก็ผ่าน"
        "\n    -> แก้เป็นต้องตรงตามจำนวนหลักที่เขียน"
        "\n  คำตอบผิดจริงที่เจอ เก็บไว้ใน wrong_answers ด้วย จะได้ใช้ทดสอบวิธีตรวจในรอบต่อไป"
        "\n  แก้กฎแล้วตรวจคำตอบเดิมใหม่ได้ด้วย --recheck ไม่ต้องรอโมเดลตอบใหม่"
    )

    case = next(c for c in cases if c["id"] == "bond-price-yield")
    print(f"\nข้อจำกัดของกฎตรวจแบบหาคำ: ข้อ \"{case['question']}\"")
    print(f"กฎ: ต้องมีคำใดคำหนึ่งใน {case['must_include'][0]}")
    for label, answer in [("เฉลย", case["reference"]), ("คำตอบผิด", case["wrong_answers"][0]), ("ถูกแต่ใช้คำอื่น", PARAPHRASE)]:
        ok = evaluate.content_check(case, answer)[0]
        print(f"  {mark(ok)} {pad(label, 15)} {search._short(answer, 90)}")
    print(
        "คำตอบสุดท้ายถูกต้อง แต่ไม่ผ่านกฎ เพราะไม่มีคำที่กำหนดไว้ (เรียกว่า false negative)"
        "\nกฎแบบหาคำจึงเหมาะกับคำตอบที่มีตัวเลขหรือคำเฉพาะ ส่วนคำตอบแบบอธิบาย ต้องมีวิธีตรวจที่ยืดหยุ่นกว่า (ส่วนที่ 4)"
    )


COLUMNS = [("ข้อ", 20), ("ประเภท", 11), ("tool", 6), ("ค้นเจอ", 8), ("เนื้อหา", 9), ("อ้างอิง", 9), ("ผล", 6), ("วินาที", 6)]


def print_row(r: CaseResult) -> None:
    cells = [r.id, r.kind, mark(r.route), mark(r.retrieval), mark(r.content), mark(r.citation), "ผ่าน" if r.passed else "ตก"]
    print("".join(pad(c, w) for c, (_, w) in zip(cells, COLUMNS)) + f"{r.seconds:>5.1f}", flush=True)


def print_summary(results: list[CaseResult]) -> None:
    print("\nสรุปตามประเภท:")
    for kind, (passed, total) in by_kind(results).items():
        print(f"  {pad(kind, 10)} ผ่าน {passed}/{total}")
    passed = sum(r.passed for r in results)
    seconds = sum(r.seconds for r in results)
    print(f"  {pad('รวม', 10)} ผ่าน {passed}/{len(results)} ({passed / len(results):.0%})")
    print(f"ใช้เวลา {seconds:.0f} วินาที ({seconds / len(results):.1f} วินาทีต่อข้อ)")


def run_eval() -> list[CaseResult]:
    line("ส่วนที่ 2: รัน agent กับทุกข้อ แล้วตรวจด้วยกฎ")
    cases = evaluate.load_cases()
    print(f"โมเดล {llm.MODEL_ID} | การค้น hybrid+rerank ({semantic.DEFAULT_EMBED}) | temperature 0")
    print("โหลดโมเดลก่อนเริ่ม เวลาในตารางจะได้ไม่รวมเวลาโหลด", flush=True)
    llm.get_model()
    semantic.get_hybrid()
    print("\ntool = เลือก tool ถูก | ค้นเจอ = ผลค้นมีไฟล์เฉลย | เนื้อหา = ผ่านกฎตรวจ | อ้างอิง = อ้างเลขเอกสารที่มีจริง")
    print("✓ = ผ่าน | ✗ = ไม่ผ่าน | - = ไม่ต้องตรวจในข้อนั้น | ข้อจะผ่านเมื่อไม่มี ✗ เลย\n")
    print("".join(pad(name, w) for name, w in COLUMNS))
    print("-" * sum(w for _, w in COLUMNS))
    results = evaluate.run_all(cases, on_result=print_row)
    print_summary(results)
    path = evaluate.save(evaluate.default_name(), results, "agent ปัจจุบัน")
    print(f"\nบันทึกผลไว้ที่ {path.relative_to(path.parents[3])}")
    print("temperature 0 ทำให้รันซ้ำได้ผลเหมือนเดิม ถ้าใช้ temperature สูงกว่านี้ ต้องรันหลายรอบแล้วดูค่าเฉลี่ย")
    return results


STAGES = {
    "เลือก tool ผิด": "แก้ system prompt หรือคำอธิบาย tool แล้ววัดใหม่ (บทที่ 5 ส่วนที่ 4) หรือใช้โมเดลที่ใหญ่ขึ้น",
    "ค้นไม่เจอ": "แก้การค้น (บทที่ 4 และ 4b) หรือดูว่าโมเดลเขียนคำค้นเพี้ยนจากคำถามไปไหม",
    "ใส่ค่าใน tool ผิด": "เขียนคำอธิบาย parameter ให้ชัดขึ้น เช่น บอกหน่วย หรือยกตัวอย่าง",
    "เขียนคำตอบผิด": "ข้อมูลที่ต้องใช้อยู่ใน prompt แล้ว แต่โมเดลอ่านผิดหรือตอบไม่ครบ: ปรับคำสั่งวิธีตอบ หรือใช้โมเดลที่ใหญ่ขึ้น",
}


def stage(problem: str) -> str:
    """จัดกลุ่มสาเหตุตามขั้นตอนใน agent ที่พัง"""
    if problem.startswith(("เรียก", "ไม่เรียก")):
        return "เลือก tool ผิด"
    if problem.startswith("ค้นแล้วไม่เจอ"):
        return "ค้นไม่เจอ"
    if problem.startswith("ใส่ค่า"):
        return "ใส่ค่าใน tool ผิด"
    return "เขียนคำตอบผิด"


def analyze(results: list[CaseResult]) -> None:
    line("ส่วนที่ 3: ดูข้อที่ตก แล้วแยกสาเหตุ")
    failed = [r for r in results if not r.passed]
    print(f"ตก {len(failed)} ข้อ จาก {len(results)} ข้อ")
    print("คะแนนรวมบอกแค่ว่าดีหรือแย่ ต้องดูทีละข้อจึงรู้ว่าต้องแก้ตรงไหน")
    for r in failed:
        print(f"\n[{r.id}] {r.question}")
        print(f"  สาเหตุ: {r.problem}")
        if not r.calls:
            print("  ไม่ได้เรียก tool")
        for c in r.calls:
            found = f" -> ได้ไฟล์ {', '.join(c['files'])}" if c["files"] else ""
            print(f"  เรียก {c['name']} {json.dumps(c['arguments'], ensure_ascii=False)}{found}")
        if r.missing:
            print(f"  ขาด: {' | '.join(r.missing)}")
        if r.contradictions:
            print(f"  มีข้อความที่ขัดกับเอกสาร: {', '.join(r.contradictions)}")
        print(f"  คำตอบ: {search._short(r.answer, 300)}")

    print("\nสาเหตุแยกตามขั้นตอนใน agent และวิธีแก้:")
    stages = Counter(stage(r.problem) for r in failed)
    for name, fix in STAGES.items():
        if stages[name]:
            print(f"  {pad(name, 18)} {stages[name]} ข้อ: {fix}")
    if not failed:
        print("  (ไม่มีข้อที่ตก)")
    print(
        "\nก่อนแก้ระบบ ให้อ่านคำตอบจริงของทุกข้อที่ตกก่อน บางข้อคำตอบถูกแต่กฎตรวจไม่รู้จักคำที่ใช้"
        "\nกรณีนั้นต้องแก้ชุดทดสอบ ไม่ใช่แก้ agent (ส่วนที่ 4 ให้ LLM ช่วยหาข้อแบบนี้)"
    )


def judge_demo(results: list[CaseResult]) -> None:
    line("ส่วนที่ 4: ให้ LLM เป็นผู้ตรวจ (LLM-as-judge)")
    print("ให้ LLM อ่านคำถาม เฉลย และคำตอบ แล้วตัดสินว่าถูกหรือผิด คำสั่งที่ใช้ (evaluate.JUDGE_RULES):")
    print("-" * 70)
    print(evaluate.JUDGE_RULES)
    print("-" * 70)
    print(f"judge ในบทนี้คือ {llm.MODEL_ID} ตัวเดียวกับที่ตอบคำถาม เพราะเครื่องนี้มีแค่ตัวนี้")

    cases = cases_by_id()
    checked = [c for c in cases.values() if "reference" in c]
    wrong = [(c, w) for c in checked for w in c["wrong_answers"]]
    print(f"\nขั้นที่ 1: ทดสอบ judge ก่อนใช้ ด้วยคำตอบที่รู้อยู่แล้วว่าถูก (เฉลย {len(checked)} ข้อ) และผิด (wrong_answers {len(wrong)} คำตอบ)")
    start = time.perf_counter()
    ref_right = wrong_caught = unreadable = 0
    for c in checked:
        v, why = evaluate.judge(c, c["reference"])
        ref_right += v == "ถูก"
        unreadable += v == "?"
        if v != "ถูก":
            print(f"  ! {c['id']}: ตัดสินเฉลยว่า \"{v}\" ({search._short(why, 90)})")
    for c, answer in wrong:
        v, why = evaluate.judge(c, answer)
        wrong_caught += v == "ผิด"
        unreadable += v == "?"
        if v != "ผิด":
            print(f"  ! {c['id']}: ตัดสินคำตอบผิดว่า \"{v}\" ({search._short(why, 90)})")
    seconds = time.perf_counter() - start
    print(f"  ตัดสินเฉลยว่าถูก {ref_right}/{len(checked)} | ตัดสินคำตอบผิดว่าผิด {wrong_caught}/{len(wrong)}"
          f" | อ่านผลไม่ได้ {unreadable} | {seconds / (len(checked) + len(wrong)):.1f} วินาทีต่อครั้ง")
    bond = cases["bond-price-yield"]
    v, why = evaluate.judge(bond, PARAPHRASE)
    print(f"  คำตอบที่ถูกแต่ใช้คำอื่นจากส่วนที่ 1 (กฎตรวจไม่ผ่าน): judge ตัดสินว่า \"{v}\" ({search._short(why, 80)})")

    with_ref = [r for r in results if "reference" in cases[r.id]]
    print(f"\nขั้นที่ 2: ให้ judge ตรวจคำตอบจริงของ agent จากส่วนที่ 2 ({len(with_ref)} ข้อ) แล้วเทียบกับกฎตรวจเนื้อหา")
    for r in with_ref:
        r.judge, r.judge_reason = evaluate.judge(cases[r.id], r.answer)
    table = Counter((r.content, r.judge == "ถูก") for r in with_ref)
    agree = table[(True, True)] + table[(False, False)]
    print(f"  ตรงกัน {agree}/{len(with_ref)}: ผ่านทั้งคู่ {table[(True, True)]}, ไม่ผ่านทั้งคู่ {table[(False, False)]}")
    print(f"  กฎผ่าน แต่ judge ว่าผิด {table[(True, False)]} | กฎไม่ผ่าน แต่ judge ว่าถูก {table[(False, True)]}")
    disagree = [r for r in with_ref if r.content != (r.judge == "ถูก")]
    if disagree:
        print("\nข้อที่ตัดสินไม่ตรงกัน (ต้องให้คนอ่านแล้วตัดสินว่าใครถูก):")
    for r in disagree:
        rule = "ผ่าน" if r.content else f"ไม่ผ่าน (ขาด: {' | '.join(r.missing) or '-'})"
        print(f"\n  [{r.id}] {r.question}")
        print(f"    กฎตรวจ: {rule}")
        print(f"    judge: {r.judge} ({search._short(r.judge_reason, 120)})")
        print(f"    คำตอบ: {search._short(r.answer, 250)}")
    evaluate.save(evaluate.default_name(), results, "agent ปัจจุบัน + ผลจาก judge")

    print(
        "\nสิ่งที่ต้องรู้เรื่อง LLM-as-judge"
        "\n  - judge ก็เป็นโมเดลที่ผิดได้ ต้องวัดความแม่นของ judge ก่อน (ขั้นที่ 1) ถ้าจับคำตอบผิดไม่ได้ ผลตรวจของมันก็ใช้ไม่ได้"
        "\n  - ใช้ judge ตัวเดียวกับตัวที่ตอบ เสี่ยงที่จะมองข้ามความผิดแบบเดียวกับที่ตัวเองทำ"
        "\n    ควรใช้โมเดลที่เก่งกว่าตัวที่ถูกตรวจ เช่น โมเดลที่ใหญ่กว่า หรือโมเดลผ่าน API"
        "\n  - ให้เฉลยกับ judge เสมอ ถ้าไม่มีเฉลย judge ต้องใช้ความรู้ของตัวเอง ซึ่งอาจไม่ตรงกับเอกสาร"
        "\n  - ใช้กฎตรวจกับสิ่งที่ตรวจได้แน่นอน (ตัวเลข การเลือก tool การอ้างอิง) แล้วใช้ judge กับคำตอบแบบอธิบาย"
        "\n  - ข้อที่กฎกับ judge ตัดสินไม่ตรงกัน คือข้อที่ควรให้คนอ่าน ไม่ต้องอ่านทุกข้อ"
    )


def search_without_rules(query: str) -> str:
    return semantic.search_docs(query, k=3)


def search_bm25_only(query: str) -> str:
    return search.search_docs(query, k=3) + agent.ANSWER_RULES


VARIANTS = {
    "no-rules": ("ไม่มีคำสั่งท้ายผลค้น", search_without_rules,
                 "ตัด ANSWER_RULES ที่บทที่ 5 ต่อท้ายผลค้นออก (เพิ่มไว้แก้คำถามแบบ \"...ไหม\" ที่ตอบขัดกับเอกสาร)"),
    "bm25": ("ค้นด้วย BM25 อย่างเดียว", search_bm25_only,
             "ใช้การค้นของบทที่ 4 แทน hybrid+rerank ของบท 4b (บท 4b วัดแค่การค้น ข้อนี้วัดถึงคำตอบสุดท้าย)"),
}


@contextmanager
def use_search(fn):
    """เปลี่ยนฟังก์ชันที่ tool search_docs เรียกชั่วคราว ชื่อและคำอธิบาย tool ที่โมเดลเห็นยังเหมือนเดิม"""
    original = agent.TOOLS["search_docs"]
    agent.TOOLS["search_docs"] = fn
    try:
        yield
    finally:
        agent.TOOLS["search_docs"] = original


def compare(runs: dict[str, list[CaseResult]]) -> None:
    """ตารางเทียบหลายชุดผล แถวแรกเป็นชุดหลัก แล้วบอกว่าข้อไหนเปลี่ยนจากชุดหลัก"""
    kinds = [k for k in KINDS if any(r.kind == k for rs in runs.values() for r in rs)]
    print(pad("ชุด", 34) + "".join(pad(k, 11) for k in kinds) + pad("รวม", 8) + "วินาที/ข้อ")
    for name, results in runs.items():
        counts = by_kind(results)
        cells = "".join(pad(f"{counts[k][0]}/{counts[k][1]}" if k in counts else "-", 11) for k in kinds)
        total = f"{sum(r.passed for r in results)}/{len(results)}"
        seconds = sum(r.seconds for r in results) / len(results)
        print(pad(search._short(name, 32), 34) + cells + pad(total, 8) + f"{seconds:.1f}")

    (base_name, base), *others = runs.items()
    base_by_id = {r.id: r for r in base}
    for name, results in others:
        changed = [r for r in results if r.id in base_by_id and r.passed != base_by_id[r.id].passed]
        print(f"\nข้อที่เปลี่ยนเมื่อเทียบ \"{name}\" กับ \"{base_name}\":")
        for r in changed:
            if r.passed:
                print(f"  {r.id}: ตก -> ผ่าน (เดิม: {base_by_id[r.id].problem})")
            else:
                print(f"  {r.id}: ผ่าน -> ตก ({r.problem})")
        if not changed:
            print("  (ไม่มีข้อไหนเปลี่ยน)")


def variants_demo(results: list[CaseResult]) -> None:
    line("ส่วนที่ 5: ใช้ผลวัดตัดสินใจ เปลี่ยนทีละอย่างแล้ววัดใหม่ด้วยชุดเดิม")
    print("ทุกครั้งที่แก้ prompt เปลี่ยนวิธีค้น หรือเปลี่ยนโมเดล ให้รันชุดทดสอบเดิมแล้วเทียบกับผลก่อนแก้")
    print("รอบนี้ลองถอยการแก้ 2 อย่างจากบทก่อนๆ ทีละอย่าง เพื่อดูว่าแต่ละอย่างช่วยคำตอบสุดท้ายจริงไหม:")
    for _, (label, _, note) in VARIANTS.items():
        print(f"  - {label}: {note}")

    base = evaluate.default_name()
    runs = {"agent ปัจจุบัน": results}
    for slug, (label, fn, _) in VARIANTS.items():
        print(f"\nกำลังรัน \"{label}\" ({len(results)} ข้อ) ", end="", flush=True)
        with use_search(fn):
            runs[label] = evaluate.run_all(evaluate.load_cases(), on_result=lambda r: print(".", end="", flush=True))
        evaluate.save(f"{base}-{slug}", runs[label], label)
        print(" เสร็จ")
    print()
    compare(runs)
    print(
        f"\nวิธีอ่าน: ชุดนี้มี {len(results)} ข้อ ต่างกัน 1 ข้อเท่ากับ {1 / len(results):.0%}"
        "\nต่างกัน 1-2 ข้อยังสรุปไม่ได้ว่าดีกว่าจริง ให้ดูว่าข้อที่เปลี่ยนเป็นข้อแบบไหน แล้วอ่านคำตอบของข้อนั้น"
        "\nถ้าการแก้ไม่ทำให้ข้อไหนดีขึ้นเลย ก็ไม่ควรเก็บไว้ เพราะทุกอย่างที่เพิ่มทำให้ prompt ยาวขึ้นและดูแลยากขึ้น"
        "\n\nเทียบกับโมเดลอื่น เช่น โมเดลที่ใหญ่กว่า (ผลของแต่ละโมเดลบันทึกแยกไฟล์ตามชื่อโมเดล):"
        "\n  set CHATBOT_MODEL=<ชื่อโมเดลบน Hugging Face>"
        "\n  .venv\\Scripts\\python chatbot\\07_eval.py --part 2"
        f"\n  .venv\\Scripts\\python chatbot\\07_eval.py --compare {base} <ชื่อโมเดลใหม่>"
        f"\nผลที่บันทึกไว้ตอนนี้: {', '.join(evaluate.saved_names())}"
    )


def saved_or_run() -> list[CaseResult]:
    """ส่วนที่ 3-5 ใช้ผลจากส่วนที่ 2 ถ้ารันแยกส่วน ใช้ผลที่บันทึกไว้ของโมเดลนี้ ถ้ายังไม่มีให้รันใหม่"""
    name = evaluate.default_name()
    if name in evaluate.saved_names():
        meta, results = evaluate.load(name)
        print(f"\n(ใช้ผลที่บันทึกไว้ของ {name} เมื่อ {meta['date']})")
        return results
    return run_eval()


def recheck_saved(name: str) -> None:
    """แก้กฎใน answer_questions.json แล้วตรวจคำตอบที่บันทึกไว้ใหม่ ไม่ต้องโหลดโมเดล"""
    if name not in evaluate.saved_names():
        print(f"ไม่พบผลชื่อ {name} | ที่มี: {', '.join(evaluate.saved_names()) or '(ยังไม่มี ให้รัน --part 2 ก่อน)'}")
        return
    meta, old = evaluate.load(name)
    line(f"ตรวจคำตอบของ {name} ({meta['date']}) ใหม่ด้วยกฎล่าสุด")
    print("".join(pad(n, w) for n, w in COLUMNS))
    print("-" * sum(w for _, w in COLUMNS))
    new = evaluate.recheck(old)
    for r in new:
        print_row(r)
    print_summary(new)
    before = {r.id: r.passed for r in old}
    changed = [r for r in new if before.get(r.id) != r.passed]
    print("\nข้อที่ผลเปลี่ยนเพราะกฎใหม่:")
    for r in changed:
        print(f"  {r.id}: {'ตก -> ผ่าน' if r.passed else 'ผ่าน -> ตก (' + r.problem + ')'}")
    if not changed:
        print("  (ไม่มี)")
    evaluate.save(name, new, meta["note"])


def main() -> None:
    ap = argparse.ArgumentParser(description="บทที่ 7: วัดคุณภาพคำตอบ")
    ap.add_argument("--part", type=int, choices=[1, 2, 3, 4, 5], help="ทำเฉพาะส่วนนี้")
    ap.add_argument("--compare", nargs="+", metavar="NAME", help="เทียบผลที่บันทึกไว้ ชุดแรกเป็นชุดหลัก")
    ap.add_argument("--recheck", nargs="*", metavar="NAME",
                    help="ตรวจคำตอบที่บันทึกไว้ใหม่ด้วยกฎล่าสุด (ใช้ตอนแก้ชุดทดสอบ) ไม่ใส่ชื่อ = ผลของโมเดลปัจจุบัน")
    args = ap.parse_args()

    if args.recheck is not None:
        for name in args.recheck or [evaluate.default_name()]:
            recheck_saved(name)
        return

    if args.compare:
        missing = [n for n in args.compare if n not in evaluate.saved_names()]
        if missing:
            print(f"ไม่พบผลชื่อ {', '.join(missing)} | ที่มี: {', '.join(evaluate.saved_names()) or '(ยังไม่มี)'}")
            return
        line("เทียบผลที่บันทึกไว้")
        runs = {}
        for name in args.compare:
            meta, runs[name] = evaluate.load(name)
            print(f"{name}: {meta['model']} | {meta['note']} | {meta['date']}")
        print()
        compare(runs)
        return

    results = None
    if args.part in (None, 1):
        test_set_demo()
    if args.part in (None, 2):
        results = run_eval()
    if args.part in (None, 3):
        analyze(results or saved_or_run())
    if args.part in (None, 4):
        results = results or saved_or_run()
        judge_demo(results)
    if args.part in (None, 5):
        variants_demo(results or saved_or_run())


if __name__ == "__main__":
    main()
