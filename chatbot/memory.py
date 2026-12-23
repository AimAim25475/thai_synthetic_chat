"""ความจำของ chatbot: เก็บประวัติแยกตามผู้ใช้ และตัดให้ไม่เกินงบ token
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Literal

import llm

Strategy = Literal["window", "summary"]

SUMMARY_SYSTEM = (
    "สรุปบทสนทนาระหว่างผู้ใช้กับผู้ช่วยให้สั้นที่สุด ไม่เกิน 2 ประโยค "
    "ประโยคแรกเก็บข้อมูลของผู้ใช้ให้ครบ (เช่น ชื่อ อายุ เป้าหมาย งบประมาณ) โดยขึ้นต้นว่า \"ผู้ใช้\" "
    "ประโยคที่สองบอกแค่ชื่อหัวข้อที่คุยไปแล้ว ไม่ต้องใส่เนื้อหาคำตอบ "
    "ตอบเป็นข้อความสรุปอย่างเดียว"
)


@dataclass
class Session:
    # เก็บเฉพาะข้อความ user / assistant ส่วน system prompt จะเติมให้ตอนสร้าง prompt
    messages: list[dict] = field(default_factory=list)
    # สรุปของข้อความที่ถูกตัดทิ้งไปแล้ว (ใช้เมื่อ strategy="summary")
    summary: str = ""


class ChatMemory:
    """เก็บประวัติแชตแยกตาม session_id (เช่น user id ของแต่ละคน)

    max_prompt_tokens คืองบ token ของ prompt (system + ประวัติ + คำถามล่าสุด)
    ต้องเหลือที่ให้คำตอบด้วย จึงควรตั้งเป็น  งบ context ทั้งหมด - max_new_tokens

    strategy
      "window"  ทิ้งคู่ถาม-ตอบที่เก่าที่สุดจนกว่าจะไม่เกินงบ ง่ายและเร็ว แต่ลืมเรื่องเก่าหมด
      "summary" ให้ LLM สรุปส่วนที่จะทิ้งเก็บไว้ใน system prompt ก่อน จำใจความได้ แต่ต้องเรียก LLM เพิ่ม
    """

    def __init__(self, system_prompt: str, max_prompt_tokens: int, strategy: Strategy = "window"):
        self.system_prompt = system_prompt
        self.max_prompt_tokens = max_prompt_tokens
        self.strategy = strategy
        self.sessions: dict[str, Session] = {}
        # ขนาด prompt ที่ส่งให้โมเดลจริงในการเรียก chat() ครั้งล่าสุด
        self.last_prompt_tokens = 0

    def session(self, session_id: str) -> Session:
        return self.sessions.setdefault(session_id, Session())

    def reset(self, session_id: str) -> None:
        self.sessions.pop(session_id, None)

    def messages(self, session_id: str) -> list[dict]:
        """messages ที่จะส่งให้โมเดลจริง: system (และสรุป ถ้ามี) ตามด้วยประวัติ"""
        s = self.session(session_id)
        system = self.system_prompt
        if s.summary:
            system += f"\n\nสรุปบทสนทนาก่อนหน้านี้กับผู้ใช้คนนี้: {s.summary}"
        return [{"role": "system", "content": system}, *s.messages]

    def prompt_tokens(self, session_id: str) -> int:
        return llm.count_tokens(llm.build_prompt(self.messages(session_id)))

    def trim(self, session_id: str) -> list[dict]:
        """ตัดประวัติเก่าทีละคู่ (user + assistant) จนกว่า prompt จะไม่เกินงบ แล้วคืนข้อความที่ถูกตัด"""
        s = self.session(session_id)
        dropped: list[dict] = []
        # เหลือไว้อย่างน้อย 1 ข้อความเสมอ คือคำถามล่าสุดของผู้ใช้
        while len(s.messages) > 1 and self.prompt_tokens(session_id) > self.max_prompt_tokens:
            pair, s.messages = s.messages[:2], s.messages[2:]
            dropped.extend(pair)
            if self.strategy == "summary":
                s.summary = summarize(s.summary, pair)
        return dropped

    def chat(
        self,
        session_id: str,
        user_text: str,
        respond: Callable[[list[dict]], str] | None = None,
        **generate_kwargs,
    ) -> tuple[str, list[dict]]:
        """รับข้อความผู้ใช้ -> ตัดประวัติให้อยู่ในงบ -> สร้างคำตอบ -> บันทึกคำตอบ

        คืนค่า (คำตอบ, ข้อความที่ถูกตัดทิ้งในรอบนี้)
        respond คือฟังก์ชันที่รับ messages แล้วคืนคำตอบ (เช่น agent.run) ถ้าไม่ใส่จะใช้ llm.generate
        generate_kwargs ส่งต่อให้ llm.generate เช่น temperature, stream
        """
        s = self.session(session_id)
        s.messages.append({"role": "user", "content": user_text})
        dropped = self.trim(session_id)
        self.last_prompt_tokens = self.prompt_tokens(session_id)
        messages = self.messages(session_id)
        reply = respond(messages) if respond else llm.generate(messages, **generate_kwargs)
        s.messages.append({"role": "assistant", "content": reply})
        return reply, dropped


def summarize(old_summary: str, dropped: list[dict]) -> str:
    """รวมข้อความที่กำลังจะถูกทิ้งเข้ากับสรุปเดิม ให้เป็นสรุปใหม่"""
    lines = [f"{'ผู้ใช้' if m['role'] == 'user' else 'ผู้ช่วย'}: {m['content']}" for m in dropped]
    content = f"สรุปเดิม: {old_summary}\n\n" if old_summary else ""
    content += "บทสนทนาที่ต้องรวมเข้าไปในสรุป:\n" + "\n".join(lines)
    return llm.generate(
        [{"role": "system", "content": SUMMARY_SYSTEM}, {"role": "user", "content": content}],
        temperature=0,
        max_new_tokens=200,
    )
