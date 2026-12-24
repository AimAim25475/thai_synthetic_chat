"""Agent แบบง่าย: ให้ LLM เลือกเองว่าจะเรียก tool ไหน แล้ววนจนได้คำตอบ

agent loop
0. ค้นเอกสารด้วยข้อความล่าสุดของผู้ใช้ให้ก่อน (retrieve_first) แล้วใส่ผลค้น หรือบอกว่าไม่พบ ลงใน messages
1. ส่ง messages พร้อมรายการ tool (JSON schema) ให้โมเดล
2. ถ้าโมเดลตอบเป็น <tool_call>{"name": ..., "arguments": {...}}</tool_call>
   โค้ดของเราจะรันฟังก์ชันนั้น แล้วส่งผลกลับเป็นข้อความ role "tool" จากนั้นกลับไปข้อ 1
3. ถ้าโมเดลตอบเป็นข้อความธรรมดา แปลว่าได้คำตอบสุดท้ายแล้ว
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Callable

from transformers.utils import get_json_schema

import llm
import semantic


# ต่อท้ายผลค้นเพื่อกำกับวิธีตอบ ถ้าเอกสารมีคำตอบต้องตอบตามเอกสาร ถ้าไม่มี (เช่น Bitcoin ETF) ให้บอกว่าไม่พบ
# แล้วเสริมจากความรู้ของโมเดลได้ โดยแยกให้เห็นว่าส่วนไหนไม่ได้มาจากเอกสาร (ดู CHANGELOG.md)
ANSWER_RULES = (
    "\n\n---\nตอบคำถามล่าสุดของผู้ใช้จากเอกสารข้างบนก่อน เริ่มด้วยสิ่งที่เอกสารบอกตรงๆ ห้ามตอบขัดกับเอกสาร "
    "และอ้างเลขเอกสาร เช่น [1] ถ้าผู้ใช้ถามว่าใช่หรือไม่ ให้ตอบ ใช่ หรือ ไม่ ให้ตรงกับเอกสาร แล้วอธิบายเงื่อนไข\n"
    "ถ้าเอกสารไม่มีคำตอบ ให้บอกว่า \"ไม่พบข้อมูลนี้ในเอกสาร\" แล้วอธิบายจากความรู้ทั่วไปของคุณได้สั้นๆ "
    "โดยขึ้นต้นส่วนนั้นว่า \"จากความรู้ทั่วไป:\" และไม่ต้องอ้างเลขเอกสาร "
    "ห้ามบอกตัวเลขที่เปลี่ยนทุกวัน เช่น ราคาหุ้นหรืออัตราดอกเบี้ยตอนนี้ เพราะคุณไม่มีข้อมูลล่าสุด"
)


# docstring และ type hint ของ tool ถูกแปลงเป็น JSON schema ให้โมเดลอ่าน (tool_schema)
# แก้คำอธิบายแล้วการเลือก tool เปลี่ยนได้ ต้องวัดผลใหม่ทุกครั้ง
def search_docs(query: str) -> str:
    """ค้นเอกสารความรู้การลงทุน (หุ้น กองทุนรวม ตราสารหนี้ DW NVDR ภาษี กฎและเวลาซื้อขายของตลาดหลักทรัพย์) คืนเนื้อหา 3 ชิ้นที่เกี่ยวข้องที่สุดพร้อมเลขอ้างอิง

    Args:
        query: คำค้นภาษาไทยที่ครบใจความในตัวเอง ถ้าผู้ใช้พูดว่า "มัน" หรือ "อันนั้น" ให้แทนด้วยชื่อสิ่งที่หมายถึง
    """
    return semantic.search_docs(query, k=3) + ANSWER_RULES


def future_value(monthly_amount: float, years: float, annual_return_percent: float) -> tuple[float, float]:
    """คืน (เงินต้นรวม, มูลค่าเมื่อครบกำหนด) ของการลงทุนทุกสิ้นเดือน ผลตอบแทนทบต้นรายเดือน"""
    months = round(years * 12)
    rate = annual_return_percent / 100 / 12
    invested = monthly_amount * months
    # สูตรมูลค่าอนาคตของเงินงวด (future value of annuity)
    future = invested if rate == 0 else monthly_amount * ((1 + rate) ** months - 1) / rate
    return invested, future


def calculate_investment(monthly_amount: float, years: int, annual_return_percent: float) -> str:
    """คำนวณเงินที่จะได้เมื่อลงทุนเท่ากันทุกเดือน (DCA) โดยผลตอบแทนทบต้นทุกเดือน

    Args:
        monthly_amount: เงินลงทุนต่อเดือน หน่วยบาท
        years: จำนวนปีที่ลงทุน
        annual_return_percent: ผลตอบแทนเฉลี่ยต่อปี หน่วยเปอร์เซ็นต์ เช่น 7 หมายถึง 7% ต่อปี
    """
    invested, future = future_value(monthly_amount, years, annual_return_percent)
    return (
        f"เงินต้นรวม {invested:,.0f} บาท | มูลค่าเมื่อครบ {years} ปี {future:,.0f} บาท | "
        f"กำไร {future - invested:,.0f} บาท "
        f"(สมมติผลตอบแทนคงที่ {annual_return_percent:g}% ต่อปี ทบต้นรายเดือน ลงทุนทุกสิ้นเดือน)"
    )


TOOLS: dict[str, Callable[..., str]] = {fn.__name__: fn for fn in (search_docs, calculate_investment)}


def tool_schema(fn: Callable) -> dict:
    """สร้าง JSON schema จาก type hint และ docstring (วิธีเดียวกับ @tool ของ LangChain)"""
    schema = get_json_schema(fn)
    schema["function"].pop("return", None)  # ไม่ต้องบอกชนิดของค่าที่คืน โมเดลไม่ได้ใช้
    return schema


SCHEMAS = [tool_schema(fn) for fn in TOOLS.values()]

AGENT_SYSTEM = (
    "คุณคือผู้ช่วยด้านการลงทุน ตอบเป็นภาษาไทย สั้นและชัดเจน\n"
    "- คำถามความรู้เรื่องการลงทุน เช่น หุ้น กองทุนรวม ตราสารหนี้ ภาษี กฎของตลาด ให้เรียก search_docs ก่อนตอบทุกครั้ง "
    "แล้วตอบจากผลค้นเท่านั้น พร้อมบอกเลขอ้างอิง เช่น [1] ถ้าผลค้นไม่มีคำตอบ ให้ตอบว่า \"ไม่พบข้อมูลนี้ในเอกสาร\"\n"
    "- การคำนวณเงินลงทุน ให้เรียก calculate_investment ห้ามคิดเลขเอง\n"
    "- คำทักทาย คำขอบคุณ หรือคุยเรื่องทั่วไป ตอบได้เลยโดยไม่ต้องเรียก tool"
)

# run() ค้นเอกสารให้ก่อนทุกข้อความ ไม่รอให้โมเดลเลือกเรียก search_docs เอง เพราะโมเดลไม่ค้นในบางคำถามที่ควรค้น
# และการตัดสินใจพลิกได้จากเรื่องเล็กๆ เช่นเครื่องหมายคำพูด ถ้าคะแนน reranker ของชิ้นที่ดีที่สุดต่ำกว่าเกณฑ์ ถือว่าไม่มีเอกสารที่เกี่ยวข้อง
# เกณฑ์มาจากการวัด: คำทักทายและคำถามนอกเรื่องได้ไม่เกิน 0.002 ส่วนคำถามที่เอกสารมีคำตอบได้ตั้งแต่ 0.062 (ดู CHANGELOG.md)
RELEVANCE_THRESHOLD = 0.01
NO_DOCS_NOTE = (
    "ระบบค้นเอกสารให้แล้ว ไม่พบเอกสารที่เกี่ยวข้องกับข้อความล่าสุดของผู้ใช้ ให้ตอบจากความรู้ทั่วไปของคุณตามปกติ "
    "ไม่ต้องอ้างเลขเอกสาร\n"
    "- ถ้าผู้ใช้ถามว่าเก็บเงิน ออมเงิน หรือลงทุนทุกเดือน แล้วจะได้เงินเท่าไร ให้เรียก calculate_investment (ไม่มีผลตอบแทนให้ใส่ 0)\n"
    "- ห้ามบอกตัวเลขที่เปลี่ยนทุกวัน เช่น ราคาหุ้นหรืออัตราดอกเบี้ยตอนนี้ เพราะคุณไม่มีข้อมูลล่าสุด"
)


def relevance(query: str) -> float:
    """คะแนน reranker (0-1) ของชิ้นเอกสารที่ตรงกับข้อความที่สุด"""
    hits = semantic.get_hybrid().search(query, k=1)
    return hits[0][1] if hits else 0.0


_TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_CITATION = re.compile(r"[ \t]*\[\d+\]")


def parse_tool_calls(text: str) -> tuple[str, list[dict], list[str]]:
    """แยกข้อความของโมเดลเป็น (ข้อความธรรมดา, tool call ที่อ่านได้, ข้อผิดพลาด)

    โมเดลเล็กอาจเขียน JSON ผิดรูปแบบ หรือถูกตัดกลางคันเพราะ max_new_tokens
    จึงต้องเก็บข้อผิดพลาดไว้ส่งกลับให้โมเดลแก้ แทนที่จะปล่อยให้โปรแกรมพัง
    """
    calls: list[dict] = []
    errors: list[str] = []
    for raw in _TOOL_CALL.findall(text):
        try:
            data = json.loads(raw)
            arguments = data.get("arguments", {})
            if isinstance(arguments, str):  # บางโมเดลส่ง arguments มาเป็นข้อความ JSON
                arguments = json.loads(arguments)
            calls.append({"name": data["name"], "arguments": arguments})
        except (json.JSONDecodeError, KeyError, TypeError, AttributeError) as e:
            errors.append(f"ผิดพลาด: อ่าน tool call ไม่ได้ ({type(e).__name__}) ต้องเป็น JSON ที่มี name และ arguments: {raw[:200]}")
    content = _TOOL_CALL.sub("", text).strip()
    if "<tool_call>" in content:
        errors.append("ผิดพลาด: tool call ไม่ครบ ไม่มี </tool_call> ปิดท้าย")
        content = content.split("<tool_call>")[0].strip()
    return content, calls, errors


def run_tool(name: str, arguments: dict) -> str:
    fn = TOOLS.get(name)
    if fn is None:
        return f"ผิดพลาด: ไม่มี tool ชื่อ {name} (มีแค่ {', '.join(TOOLS)})"
    try:
        return str(fn(**arguments))
    except Exception as e:  # ส่งข้อผิดพลาดกลับให้โมเดลอ่าน เช่น ใส่ชื่อ argument ผิด
        return f"ผิดพลาด: เรียก {name} ไม่สำเร็จ ({type(e).__name__}: {e})"


def check_citations(answer: str, steps: list["Step"]) -> str:
    """ตรวจคำตอบก่อนส่งให้ผู้ใช้: ถ้ารอบนี้ไม่ได้ค้นเอกสาร เลขอ้างอิงอย่าง [1] ก็ไม่ได้ชี้ไปที่เอกสารจริง จึงลบออก

    โมเดลเล็กมักใส่ [1] ตามประวัติแชตหรือตามผลคำนวณ ทั้งที่ไม่มีเอกสาร การตรวจด้วยโค้ดแบบนี้แน่นอนกว่าการสั่งใน prompt
    """
    if any(step.name == "search_docs" for step in steps):
        return answer
    return _CITATION.sub("", answer).strip()


@dataclass
class Step:
    name: str  # ชื่อ tool หรือ "error"
    arguments: dict
    result: str


@dataclass
class AgentResult:
    answer: str
    steps: list[Step] = field(default_factory=list)
    messages: list[dict] = field(default_factory=list)  # ข้อความทั้งหมดของรอบนี้ รวม tool call และผลของ tool
    discarded: list[str] = field(default_factory=list)  # ข้อความที่โมเดลเขียนไว้ก่อนเรียก tool (ถูกทิ้ง)


def run(
    messages: list[dict],
    max_steps: int = 4,
    on_step: Callable[[Step], None] | None = None,
    temperature: float = 0.0,
    max_new_tokens: int = 512,
    retrieve_first: bool = True,
) -> AgentResult:
    """วน: ให้โมเดลเลือก tool -> รัน tool -> ส่งผลกลับ จนกว่าโมเดลจะตอบเป็นข้อความธรรมดา

    max_steps จำกัดจำนวนรอบ กันโมเดลเรียก tool วนไม่จบ
    on_step ถูกเรียกทุกครั้งที่รัน tool เสร็จ (ใช้แสดงความคืบหน้า)
    retrieve_first ค้นเอกสารด้วยข้อความล่าสุดของผู้ใช้ก่อนให้โมเดลเริ่มคิด
        ถ้าไม่มีเอกสารที่เกี่ยวข้อง จะบอกโมเดลแทนว่าไม่พบ ให้ตอบจากความรู้ทั่วไป
        ปิดได้ถ้าอยากเห็นโมเดลเลือกเรียก tool เองทั้งหมด
    """
    messages = list(messages)
    steps: list[Step] = []
    discarded: list[str] = []

    def record(step: Step) -> None:
        steps.append(step)
        if on_step:
            on_step(step)

    if retrieve_first and messages and messages[-1]["role"] == "user":
        query = messages[-1]["content"]
        if relevance(query) >= RELEVANCE_THRESHOLD:
            # ใส่ผลค้นในรูปเดียวกับที่โมเดลเรียก tool เอง โมเดลจึงอ่านและอ้างอิงได้เหมือนเดิม
            call = {"name": "search_docs", "arguments": {"query": query}}
            result = run_tool(call["name"], call["arguments"])
            messages.append({"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": call}]})
            messages.append({"role": "tool", "name": call["name"], "content": result})
            record(Step(call["name"], call["arguments"], result))
        else:
            messages.append({"role": "system", "content": NO_DOCS_NOTE})

    for _ in range(max_steps):
        text = llm.generate(messages, tools=SCHEMAS, temperature=temperature, max_new_tokens=max_new_tokens)
        content, calls, errors = parse_tool_calls(text)
        if not calls and not errors:
            answer = check_citations(content, steps)
            messages.append({"role": "assistant", "content": answer})
            return AgentResult(answer, steps, messages, discarded)
        if errors:
            # เก็บข้อความเดิมของโมเดลไว้ให้มันเห็นว่าเขียนผิดตรงไหน แล้วส่งข้อผิดพลาดกลับไปให้ลองใหม่
            messages.append({"role": "assistant", "content": text})
            for error in errors:
                record(Step("error", {}, error))
                messages.append({"role": "tool", "content": error})
            continue
        # โมเดลเล็กบางครั้งเขียนคำตอบเดาไว้ก่อนเรียก tool ข้อความนั้นเขียนก่อนเห็นข้อมูลจริง
        # ถ้าเก็บไว้ในประวัติ รอบถัดไปโมเดลมักลอกคำตอบเดาเดิมแทนที่จะอ่านผลของ tool จึงทิ้งไป
        if content:
            discarded.append(content)
        messages.append({
            "role": "assistant",
            "content": "",
            "tool_calls": [{"type": "function", "function": call} for call in calls],
        })
        for call in calls:
            result = run_tool(call["name"], call["arguments"])
            record(Step(call["name"], call["arguments"], result))
            messages.append({"role": "tool", "name": call["name"], "content": result})

    # ครบจำนวนรอบแล้วยังไม่ได้คำตอบ: ไม่ส่ง tool ให้อีก บังคับให้ตอบจากข้อมูลที่มี
    messages.append({"role": "system", "content": "ห้ามเรียก tool เพิ่ม ให้ตอบผู้ใช้จากข้อมูลที่มีอยู่ตอนนี้"})
    answer = check_citations(llm.generate(messages, temperature=temperature, max_new_tokens=max_new_tokens), steps)
    messages.append({"role": "assistant", "content": answer})
    return AgentResult(answer, steps, messages, discarded)


def first_choice(messages: list[dict], max_new_tokens: int = 150) -> tuple[str, dict, str]:
    """ดูแค่รอบแรกว่าโมเดลเลือก tool อะไร (ใช้วัดผลการเลือก tool) คืน (ชื่อ tool หรือ "none", arguments, ข้อความดิบ)"""
    text = llm.generate(messages, tools=SCHEMAS, temperature=0, max_new_tokens=max_new_tokens)
    _, calls, errors = parse_tool_calls(text)
    if calls:
        return calls[0]["name"], calls[0]["arguments"], text
    if errors:
        return "error", {}, text
    return "none", {}, text
