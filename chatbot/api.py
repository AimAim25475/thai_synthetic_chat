"""บทที่ 6: ทำ chatbot เป็น API พร้อมหน้าเว็บแชต

รัน (จากโฟลเดอร์ thai_synthetic_data_generator):
    ดับเบิลคลิก start_chatbot.bat
    หรือ .venv\\Scripts\\python chatbot\\api.py              เปิด server แล้วเปิดเบราว์เซอร์ให้เอง
         .venv\\Scripts\\python chatbot\\api.py --port 8080  เปลี่ยน port

endpoint
    GET  /                      หน้าเว็บแชต (chatbot/web/index.html)
    GET  /health                โหลดโมเดลเสร็จหรือยัง
    POST /chat                  {"session_id", "message"} -> คำตอบ + tool ที่เรียก (สำหรับโปรแกรมอื่น เช่น n8n, LINE)
    POST /chat/stream           เหมือน /chat แต่ส่งความคืบหน้าทีละขั้น (Server-Sent Events) หน้าเว็บใช้ตัวนี้
    GET  /history/{session_id}  ประวัติแชตที่ยังอยู่ในความจำ
    POST /reset                 {"session_id"} ล้างความจำของผู้ใช้คนนั้น
    GET  /docs                  เอกสาร API ที่ FastAPI สร้างให้เอง ลองยิง API จากหน้านี้ได้
"""

from __future__ import annotations

import argparse
import json
import queue
import threading
import time
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path

import llm  # import ก่อน เพื่อตั้ง stdout เป็น UTF-8
import agent
import semantic
from memory import ChatMemory

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

WEB_DIR = Path(__file__).resolve().parent / "web"
MAX_MESSAGE_CHARS = 2000
MAX_PROMPT_TOKENS = 2000  # งบ token ของ system prompt + ประวัติแชต (ไม่รวม tool และผลค้น)

memory = ChatMemory(agent.AGENT_SYSTEM, max_prompt_tokens=MAX_PROMPT_TOKENS)
gpu_lock = threading.Lock()  # โมเดลบน GPU ตอบได้ทีละคำถาม คำถามที่มาพร้อมกันต้องรอคิว
status = {"ready": False, "error": None}


def load_models() -> None:
    try:
        llm.get_model()
        semantic.get_hybrid()
        status["ready"] = True
        print("[พร้อมใช้งาน]", flush=True)
    except Exception as e:  # แจ้งผ่าน /health ให้หน้าเว็บแสดง
        status["error"] = f"{type(e).__name__}: {e}"
        print(f"[โหลดโมเดลไม่สำเร็จ] {status['error']}", flush=True)


@asynccontextmanager
async def lifespan(_: FastAPI):
    # โหลดโมเดลในอีก thread เพื่อให้ server เปิดหน้าเว็บได้ทันที หน้าเว็บจะถาม /health จนกว่าจะพร้อม
    threading.Thread(target=load_models, daemon=True).start()
    yield


class UTF8JSONResponse(JSONResponse):
    # ระบุ charset ให้ชัด โปรแกรมบางตัว (เช่น PowerShell 5.1) จะได้ไม่อ่านภาษาไทยในคำตอบเพี้ยน
    media_type = "application/json; charset=utf-8"


app = FastAPI(
    title="Thai investment chatbot",
    description="chatbot ความรู้การลงทุน: ค้นเอกสาร (hybrid search) และคำนวณการลงทุนผ่าน tool calling",
    lifespan=lifespan,
    default_response_class=UTF8JSONResponse,
)


class ChatRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)  # ตัดช่องว่างหัวท้ายก่อนตรวจความยาว ข้อความที่มีแต่ช่องว่างจึงถูกปฏิเสธ

    session_id: str = Field(min_length=1, max_length=100, description="รหัสผู้ใช้ ใช้แยกความจำ เช่น user id ของ LINE")
    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS, description="ข้อความของผู้ใช้")


class ToolStep(BaseModel):
    name: str
    arguments: dict
    result: str


class ChatResponse(BaseModel):
    reply: str
    steps: list[ToolStep] = Field(description="tool ที่บอทเรียกในคำถามนี้ ตามลำดับ")
    prompt_tokens: int = Field(description="ขนาด system prompt + ประวัติแชตที่ส่งให้โมเดล (ไม่รวม tool)")
    seconds: float


class SessionRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=100)


def require_ready() -> None:
    if status["error"]:
        raise HTTPException(500, f"โหลดโมเดลไม่สำเร็จ: {status['error']}")
    if not status["ready"]:
        raise HTTPException(503, "กำลังโหลดโมเดล ลองใหม่อีกครั้งในไม่กี่วินาที")


def answer(req: ChatRequest, on_step=None) -> ChatResponse:
    """ส่งข้อความเข้า agent โดยใช้ความจำของ session นั้น"""
    require_ready()
    start = time.perf_counter()
    steps: list[agent.Step] = []

    def respond(messages: list[dict]) -> str:
        result = agent.run(messages, on_step=on_step)
        steps.extend(result.steps)
        return result.answer

    with gpu_lock:
        reply, _ = memory.chat(req.session_id, req.message, respond=respond)
        prompt_tokens = memory.last_prompt_tokens
    return ChatResponse(
        reply=reply,
        steps=[ToolStep(name=s.name, arguments=s.arguments, result=s.result) for s in steps],
        prompt_tokens=prompt_tokens,
        seconds=round(time.perf_counter() - start, 1),
    )


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/health")
def health() -> dict:
    return {**status, "model": llm.MODEL_ID, "embedding": semantic.DEFAULT_EMBED, "busy": gpu_lock.locked()}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    # ใช้ def ธรรมดา (ไม่ใช่ async) FastAPI จะรันใน thread แยก งาน GPU ที่ใช้เวลานานจึงไม่บล็อก request อื่น
    return answer(req)


def sse(event: str, data: dict) -> str:
    """รูปแบบ Server-Sent Events: ชื่อเหตุการณ์ + ข้อมูล JSON คั่นแต่ละเหตุการณ์ด้วยบรรทัดว่าง"""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/chat/stream")
def chat_stream(req: ChatRequest) -> StreamingResponse:
    """ส่งเหตุการณ์ status / step / answer / error ทีละอัน ระหว่างที่ agent ทำงาน"""
    require_ready()
    events: queue.Queue = queue.Queue()

    def worker() -> None:
        try:
            if gpu_lock.locked():
                events.put(("status", {"text": "มีคำถามอื่นกำลังประมวลผลอยู่ กำลังรอคิว..."}))
            on_step = lambda s: events.put(("step", {"name": s.name, "arguments": s.arguments, "result": s.result}))
            events.put(("answer", answer(req, on_step=on_step).model_dump()))
        except HTTPException as e:
            events.put(("error", {"detail": e.detail}))
        except Exception as e:  # ส่งข้อผิดพลาดให้หน้าเว็บแสดง แทนที่ stream จะเงียบหายไป
            events.put(("error", {"detail": f"{type(e).__name__}: {e}"}))
        finally:
            events.put(None)

    threading.Thread(target=worker, daemon=True).start()

    def stream():
        yield sse("status", {"text": "กำลังคิด..."})
        while (item := events.get()) is not None:
            yield sse(*item)

    return StreamingResponse(stream(), media_type="text/event-stream; charset=utf-8")


@app.get("/history/{session_id}")
def history(session_id: str) -> dict:
    session = memory.sessions.get(session_id)
    return {"messages": list(session.messages) if session else [], "summary": session.summary if session else ""}


@app.post("/reset")
def reset(req: SessionRequest) -> dict:
    memory.reset(req.session_id)
    return {"ok": True}


def main() -> None:
    ap = argparse.ArgumentParser(description="บทที่ 6: chatbot API + หน้าเว็บแชต")
    ap.add_argument("--host", default="127.0.0.1", help="127.0.0.1 = เปิดได้เฉพาะเครื่องนี้ (ปลอดภัยที่สุด)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true", help="ไม่ต้องเปิดเบราว์เซอร์ให้")
    args = ap.parse_args()

    url = f"http://{'127.0.0.1' if args.host == '0.0.0.0' else args.host}:{args.port}"
    print(f"หน้าเว็บแชต: {url}")
    print(f"เอกสาร API : {url}/docs")
    print("กด Ctrl+C เพื่อปิด server")
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, args=(url,)).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
