"""โค้ดกลางที่ทุกบทใช้ร่วมกัน: โหลดโมเดล, แปลง messages เป็น prompt, นับ token และสร้างคำตอบ

โมเดลจะถูกโหลดครั้งแรกที่เรียก get_model() แล้วเก็บไว้ใช้ซ้ำ
เปลี่ยนโมเดลได้ด้วยตัวแปรแวดล้อม CHATBOT_MODEL
"""

from __future__ import annotations

import os
import sys

# Windows: ให้ print / input ภาษาไทยได้ แม้ stdout หรือ stdin ถูก redirect เป็นไฟล์หรือ pipe
for _stream in (sys.stdout, sys.stderr, sys.stdin):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, TextStreamer

MODEL_ID = os.getenv("CHATBOT_MODEL", "typhoon-ai/typhoon2.5-qwen3-4b")

# ค่าที่ model card ของ Typhoon 2.5 แนะนำ
DEFAULT_TEMPERATURE = 0.6
DEFAULT_TOP_P = 0.95
DEFAULT_REPETITION_PENALTY = 1.05

_tokenizer = None
_model = None
_config = None


def get_tokenizer():
    global _tokenizer
    if _tokenizer is None:
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    return _tokenizer


def get_model():
    global _model
    if _model is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[กำลังโหลด {MODEL_ID} ไปที่ {device} ...]", flush=True)
        # use_kernels=False: ไม่ให้ transformers ดาวน์โหลด kernel เสริมจาก Hub (ต้องใช้ triton ซึ่งไม่มีบน Windows)
        _model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, dtype=torch.bfloat16, device_map=device, use_kernels=False
        )
        _model.eval()
    return _model


def get_config():
    """ค่าตั้งของโมเดล (จำนวนชั้น, จำนวน head, context window ฯลฯ) อ่านได้โดยไม่ต้องโหลดน้ำหนักโมเดล"""
    global _config
    if _config is None:
        _config = AutoConfig.from_pretrained(MODEL_ID)
    return _config


def context_window() -> int:
    """จำนวน token สูงสุดที่โมเดลรับได้ในครั้งเดียว (prompt + คำตอบรวมกัน)"""
    return get_config().max_position_embeddings


def build_prompt(messages: list[dict], tools: list[dict] | None = None) -> str:
    """แปลงรายการ messages เป็นข้อความที่โมเดลเห็นจริง ตาม chat template ของโมเดล"""
    return get_tokenizer().apply_chat_template(
        messages, tools=tools, tokenize=False, add_generation_prompt=True
    )


def count_tokens(text: str) -> int:
    return len(get_tokenizer()(text, add_special_tokens=False)["input_ids"])


def generate(
    messages: list[dict],
    temperature: float = DEFAULT_TEMPERATURE,
    top_p: float = DEFAULT_TOP_P,
    max_new_tokens: int = 256,
    repetition_penalty: float = DEFAULT_REPETITION_PENALTY,
    tools: list[dict] | None = None,
    stream: bool = False,
) -> str:
    """สร้างคำตอบต่อจาก messages

    temperature = 0 หมายถึงเลือก token ที่น่าจะเป็นที่สุดทุกครั้ง (greedy) ผลจึงออกมาเหมือนเดิมทุกรอบ
    stream=True จะพิมพ์คำตอบออกจอทีละส่วนระหว่างที่โมเดลกำลังสร้าง
    """
    tokenizer = get_tokenizer()
    model = get_model()

    prompt = build_prompt(messages, tools)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)

    if temperature > 0:
        sampling = {"do_sample": True, "temperature": temperature, "top_p": top_p}
    else:
        sampling = {"do_sample": False}

    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True) if stream else None

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            repetition_penalty=repetition_penalty,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            streamer=streamer,
            **sampling,
        )

    new_tokens = output[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
