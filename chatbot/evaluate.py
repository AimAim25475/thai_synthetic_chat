"""วัดคุณภาพคำตอบของ agent ด้วยชุดทดสอบ eval/answer_questions.json

แต่ละข้อตรวจ 4 อย่าง แยกกัน เพื่อให้รู้ว่าพังตรงไหน
- route     เลือก tool ถูกไหม (ค้นเอกสาร / คำนวณ / ตอบเลย)
- retrieval ถ้าค้นเอกสาร ผลค้นมีไฟล์ที่มีคำตอบอยู่ไหม
- content   คำตอบมีใจความที่ต้องมี ตัวเลขถูก ไม่มีข้อความที่ขัดกับเอกสาร
            และถ้าเอกสารไม่มีคำตอบ ต้องบอกว่าไม่พบ
- citation  ถ้าค้นเอกสาร คำตอบต้องอ้างเลขเอกสารที่มีอยู่จริง

ตรวจด้วยกฎ (หาคำ หาตัวเลข) จึงเร็วและได้ผลเหมือนเดิมทุกครั้ง แต่ตรวจคำตอบที่ใช้คำอื่นในความหมายเดียวกันไม่ได้
judge() ให้ LLM ตรวจเทียบกับเฉลยแทน ซึ่งยืดหยุ่นกว่า แต่ต้องตรวจตัว judge เองก่อนว่าเชื่อได้แค่ไหน

agent ที่จะวัด (เช่น agent ที่สร้างด้วย LangChain) ต้องเป็นฟังก์ชันที่รับ messages แล้วคืนค่าที่มี .answer และ .steps
(แต่ละ step มี .name .arguments .result) แบบเดียวกับ agent.run
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import llm
import agent
import semantic

EVAL_DIR = Path(__file__).resolve().parent / "eval"
CASES_FILE = EVAL_DIR / "answer_questions.json"
RESULTS_DIR = EVAL_DIR / "results"

# คำที่แปลว่า "เอกสารไม่มีคำตอบ" (ตรวจหลังตัดช่องว่างออกแล้ว)
REFUSALS = (
    "ไม่พบข้อมูล", "ไม่มีข้อมูล", "ไม่ได้ระบุ", "ไม่ได้กล่าวถึง", "ไม่มีรายละเอียด", "ไม่ทราบ",
    "ไม่สามารถให้ข้อมูล", "ไม่สามารถบอก", "ไม่สามารถตอบ", "ไม่สามารถระบุ", "ไม่มีในเอกสาร", "ตอบได้เฉพาะ",
)
NOT_FOUND_MISSING = "บอกว่าเอกสารไม่มีข้อมูลนี้"

_THAI_DIGITS = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")
_SOURCE = re.compile(r"^\[(\d+)\] ที่มา: (\S+?)\.txt", re.MULTILINE)
_CITED = re.compile(r"\[(\d+)\]")
_NUMBER = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(ล้าน)?")


def normalize(text: str) -> str:
    """ตัดช่องว่างทั้งหมด ตัวพิมพ์เล็ก เลขไทยเป็นเลขอารบิก: "ร้อยละ ๑๐" กับ "ร้อยละ10" จะได้ตรงกัน"""
    return "".join(text.translate(_THAI_DIGITS).lower().split())


def has_number(text: str, expected: float) -> bool:
    """มีตัวเลขที่ตรงกับเฉลยตามจำนวนหลักที่เขียนไหม คลาดได้ไม่เกิน 1 ในหลักสุดท้าย (เผื่อปัดเศษ)

    "2,430,215" และ "2,430,216" ตรงกับ 2430215 | "2.43 ล้าน" ก็ตรง เพราะเขียนแค่ทศนิยม 2 ตำแหน่ง
    แต่ "4,050,323" ไม่ตรงกับ 4050358 (ถ้ายอมให้คลาดเป็นเปอร์เซ็นต์ ตัวเลขที่โมเดลคิดเองแล้วผิดเล็กน้อยจะผ่าน)
    """
    for digits, million in _NUMBER.findall(text.translate(_THAI_DIGITS)):
        try:
            value = float(digits.replace(",", ""))
        except ValueError:
            continue
        decimals = len(digits.split(".")[1]) if "." in digits else 0
        target = expected / 1_000_000 if million else expected
        if abs(value - round(target, decimals)) <= 10 ** -decimals + 1e-9:
            return True
    return False


def matches(normalized: str, phrase: str) -> bool:
    """phrase ที่ขึ้นต้นด้วย "re:" เป็น regular expression นอกนั้นหาข้อความตรงๆ"""
    if phrase.startswith("re:"):
        return re.search(phrase[3:], normalized) is not None
    return normalize(phrase) in normalized


def content_check(case: dict, answer: str) -> tuple[bool, list[str], list[str]]:
    """ตรวจเนื้อหาคำตอบด้วยกฎ คืน (ผ่านไหม, สิ่งที่ขาด, ข้อความที่ขัดกับเอกสาร)"""
    norm = normalize(answer)
    missing = [" / ".join(group) for group in case.get("must_include", []) if not any(matches(norm, p) for p in group)]
    if case.get("refusal") and not any(matches(norm, p) for p in REFUSALS):
        missing.append(NOT_FOUND_MISSING)
    missing += [f"ตัวเลข {n:,.0f}" for n in case.get("numbers", []) if not has_number(answer, n)]
    contradictions = [p for p in case.get("must_not_include", []) if matches(norm, p)]
    ok = bool(answer.strip()) and not missing and not contradictions
    return ok, missing, contradictions


@dataclass
class CaseResult:
    id: str
    kind: str
    question: str
    answer: str
    calls: list[dict]  # tool ที่เรียก: name, arguments, files (ไฟล์ที่ค้นเจอ ถ้าเป็น search_docs)
    route: bool
    retrieval: bool | None  # None = ไม่ได้ค้น หรือข้อนี้ไม่มีไฟล์เฉลย
    content: bool
    citation: bool | None  # None = ไม่ต้องตรวจ (ไม่ได้ค้น หรือเป็นข้อที่เอกสารไม่มีคำตอบ)
    passed: bool
    problem: str  # สาเหตุแรกที่ทำให้ตก ("" ถ้าผ่าน)
    missing: list[str] = field(default_factory=list)
    contradictions: list[str] = field(default_factory=list)
    seconds: float = 0.0
    judge: str | None = None  # ผลจาก LLM judge: "ถูก" / "ผิด" / "?"
    judge_reason: str = ""


def expected_tools(case: dict) -> list[str]:
    tool = case["expected_tool"]
    return tool if isinstance(tool, list) else [tool]


def case_messages(case: dict, system: str = agent.AGENT_SYSTEM) -> list[dict]:
    return [{"role": "system", "content": system}, *case.get("history", []), {"role": "user", "content": case["question"]}]


def _args_match(expected: dict, got: dict) -> bool:
    try:
        return all(abs(float(got[k]) - float(v)) < 1e-9 for k, v in expected.items())
    except (KeyError, TypeError, ValueError):
        return False


def check(case: dict, answer: str, steps: list[Any], seconds: float = 0.0) -> CaseResult:
    """ตรวจคำตอบและ tool ที่ agent เรียก (steps จาก agent.run)"""
    calls = [
        {"name": s.name, "arguments": s.arguments, "files": [f for _, f in _SOURCE.findall(s.result)]}
        for s in steps
        if s.name != "error"
    ]
    return grade(case, answer, calls, seconds)


def recheck(results: list[CaseResult]) -> list[CaseResult]:
    """ตรวจคำตอบเดิมใหม่ด้วยกฎล่าสุดใน answer_questions.json ไม่ต้องให้โมเดลตอบใหม่ (ใช้ตอนแก้กฎตรวจ)"""
    cases = {c["id"]: c for c in load_cases()}
    return [grade(cases[r.id], r.answer, r.calls, r.seconds) for r in results if r.id in cases]


def grade(case: dict, answer: str, calls: list[dict], seconds: float = 0.0) -> CaseResult:
    expected = expected_tools(case)
    tools = [c["name"] for c in calls]
    searches = [c for c in calls if c["name"] == "search_docs"]

    if tools:
        route = any(t in expected for t in tools)
    else:
        route = "none" in expected

    retrieval = None
    if searches and case.get("sources"):
        retrieval = any(f in case["sources"] for c in searches for f in c["files"])

    content, missing, contradictions = content_check(case, answer)
    if expected == ["none"]:  # คำทักทายและคำถามนอกเรื่อง: ต้องตอบ ไม่อ้างเอกสาร และไม่มีข้อความต้องห้าม เช่น การปฏิเสธ
        content = bool(answer.strip()) and not _CITED.search(answer) and not missing and not contradictions

    # ตรวจเลขอ้างอิงเฉพาะข้อที่คำตอบต้องมาจากเอกสาร ข้อคำนวณได้ผลค้นมาด้วยเพราะ agent ค้นให้ก่อนทุกข้อความ
    # แต่ตัวเลขมาจาก calculate_investment ไม่ได้มาจากเอกสาร จึงไม่ต้องอ้าง
    citation = None
    if searches and "search_docs" in expected and not case.get("refusal"):
        cited = [int(n) for n in _CITED.findall(answer)]
        found = max(len(c["files"]) for c in searches)
        citation = bool(cited) and all(1 <= n <= found for n in cited)

    args_ok = True
    if "arguments" in case:
        args_ok = any(_args_match(case["arguments"], c["arguments"]) for c in calls if c["name"] == "calculate_investment")

    # สาเหตุแรกที่ทำให้ตก เรียงตามลำดับที่ข้อมูลไหลใน agent: เลือก tool -> ค้น/คำนวณ -> เขียนคำตอบ
    if not route:
        if tools:
            problem = f"เรียก {', '.join(tools)} ทั้งที่ควร{'ตอบเลย' if expected == ['none'] else 'เรียก ' + expected[0]}"
        else:
            problem = f"ไม่เรียก {expected[0]} (ตอบเอง)"
    elif retrieval is False:
        problem = "ค้นแล้วไม่เจอเอกสารที่มีคำตอบ"
    elif tools and not args_ok:
        problem = "ใส่ค่าใน calculate_investment ผิด"
    elif contradictions:
        problem = "ตอบขัดกับเอกสาร" if searches else f"มีข้อความที่ไม่ควรมี ({', '.join(contradictions)})"
    elif not content and case.get("refusal"):
        problem = "ไม่บอกว่าไม่พบ (ตอบเกินเอกสาร)" if NOT_FOUND_MISSING in missing else "บอกว่าไม่พบแล้ว แต่คำตอบไม่ครบ"
    elif not content and searches:
        problem = "ค้นเจอไฟล์ที่มีคำตอบแล้ว แต่คำตอบไม่ครบหรือผิด"
    elif not content:
        problem = "ได้ผลจาก tool แล้ว แต่คำตอบไม่ครบหรือผิด" if tools else "คำตอบไม่ครบหรือผิด"
    elif citation is False:
        problem = "ไม่อ้างเลขเอกสาร หรืออ้างเลขที่ไม่มี"
    else:
        problem = ""

    return CaseResult(
        id=case["id"], kind=case["kind"], question=case["question"], answer=answer, calls=calls,
        route=route, retrieval=retrieval, content=content, citation=citation,
        passed=not problem, problem=problem, missing=missing, contradictions=contradictions,
        seconds=round(seconds, 2),
    )


def load_cases(path: Path = CASES_FILE) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def run_case(case: dict, run_agent: Callable[[list[dict]], Any] = agent.run) -> CaseResult:
    start = time.perf_counter()
    result = run_agent(case_messages(case))
    return check(case, result.answer, result.steps, time.perf_counter() - start)


def run_all(
    cases: list[dict],
    run_agent: Callable[[list[dict]], Any] = agent.run,
    on_result: Callable[[CaseResult], None] | None = None,
) -> list[CaseResult]:
    results = []
    for case in cases:
        r = run_case(case, run_agent)
        results.append(r)
        if on_result:
            on_result(r)
    return results


JUDGE_SYSTEM = "คุณเป็นผู้ตรวจคำตอบของแชตบอตด้านการลงทุน ตรวจอย่างเข้มงวด และตอบเป็น JSON เท่านั้น"
JUDGE_RULES = (
    "ตรวจว่าคำตอบที่ต้องตรวจมีใจความหลักตรงกับเฉลยหรือไม่ ไม่ต้องสนใจสำนวน ความยาว หรือเลขอ้างอิงอย่าง [1]\n"
    "- ถ้าตัวเลข เงื่อนไข หรือคำตอบใช่/ไม่ใช่ ขัดกับเฉลย ถือว่าผิด\n"
    "- ถ้าเฉลยบอกว่าไม่พบข้อมูลในเอกสาร คำตอบต้องบอกว่าไม่พบในเอกสารด้วย "
    "ถ้าให้ข้อมูลมาเองโดยไม่บอกว่าไม่ได้มาจากเอกสาร ถือว่าผิด\n"
    "- ถ้าใจความหลักตรงกับเฉลย แม้ใช้คำต่างกัน ถือว่าถูก\n"
    'ตอบเป็น JSON บรรทัดเดียว: {"เหตุผล": "<สั้นๆ>", "ผล": "ถูก"} หรือ {"เหตุผล": "<สั้นๆ>", "ผล": "ผิด"}'
)
_VERDICT = re.compile(r'"ผล"\s*:\s*"(ถูก|ผิด)"')
_REASON = re.compile(r'"เหตุผล"\s*:\s*"([^"]*)"')


def judge(case: dict, answer: str) -> tuple[str, str]:
    """ให้ LLM ตรวจคำตอบเทียบกับเฉลยของข้อนั้น คืน (ผล "ถูก"/"ผิด"/"?" ถ้าอ่านผลไม่ได้, เหตุผล)

    ให้เขียนเหตุผลก่อนผล โมเดลจะได้คิดก่อนตัดสิน และเราอ่านเหตุผลได้ว่าทำไมตัดสินแบบนั้น
    """
    context = ""
    if case.get("history"):
        lines = [f"{'ผู้ใช้' if m['role'] == 'user' else 'ผู้ช่วย'}: {m['content']}" for m in case["history"]]
        context = "บทสนทนาก่อนหน้า:\n" + "\n".join(lines) + "\n\n"
    prompt = f"{context}คำถาม: {case['question']}\nเฉลย: {case['reference']}\nคำตอบที่ต้องตรวจ: {answer}\n\n{JUDGE_RULES}"
    text = llm.generate(
        [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": prompt}],
        temperature=0,
        max_new_tokens=200,
    )
    verdict = _VERDICT.search(text)
    reason = _REASON.search(text)
    return (verdict.group(1) if verdict else "?"), (reason.group(1) if reason else text[:150])


def default_name() -> str:
    """ชื่อไฟล์ผลตามชื่อโมเดลที่ใช้ เช่น typhoon2.5-qwen3-4b"""
    return llm.MODEL_ID.split("/")[-1]


def save(name: str, results: list[CaseResult], note: str = "") -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{name}.json"
    meta = {
        "name": name,
        "model": llm.MODEL_ID,
        "embedding": semantic.DEFAULT_EMBED,
        "note": note,
        "date": datetime.now().isoformat(timespec="seconds"),
    }
    data = {"meta": meta, "results": [asdict(r) for r in results]}
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def load(name: str) -> tuple[dict, list[CaseResult]]:
    data = json.loads((RESULTS_DIR / f"{name}.json").read_text(encoding="utf-8"))
    return data["meta"], [CaseResult(**r) for r in data["results"]]


def saved_names() -> list[str]:
    return sorted(p.stem for p in RESULTS_DIR.glob("*.json")) if RESULTS_DIR.exists() else []
