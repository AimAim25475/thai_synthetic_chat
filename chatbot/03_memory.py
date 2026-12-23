"""บทที่ 3: context window และความจำ

รัน (จากโฟลเดอร์ thai_synthetic_data_generator):
    .venv\\Scripts\\python chatbot\\03_memory.py              ทั้งบท
    .venv\\Scripts\\python chatbot\\03_memory.py --part 2     เฉพาะส่วนที่ 2
    .venv\\Scripts\\python chatbot\\03_memory.py --chat       คุยเอง สลับผู้ใช้ได้ ดูว่าอะไรถูกตัด

โค้ดความจำที่ใช้จริงอยู่ใน chatbot/memory.py
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

import llm
from memory import ChatMemory

CONTEXT_DIR = Path(__file__).resolve().parent.parent / "context"

SYSTEM_PROMPT = "คุณคือผู้ช่วยด้านการลงทุนสำหรับมือใหม่ ตอบเป็นภาษาไทย สั้นไม่เกิน 2 ประโยค"


def kv_cache_bytes_per_token() -> int:
    """ทุก token ที่อยู่ใน prompt โมเดลต้องเก็บ Key และ Value ไว้ในทุกชั้น (เรียกว่า KV cache)"""
    cfg = llm.get_config()
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    bytes_per_value = 2  # bfloat16 = 2 byte
    return 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * head_dim * bytes_per_value


def cost_demo(measure: bool) -> None:
    print("=" * 70)
    print("ส่วนที่ 1: context window ใช้ทรัพยากรเท่าไร")
    print("=" * 70)

    cfg = llm.get_config()
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    per_token = kv_cache_bytes_per_token()
    print(
        f"\nKV cache ต่อ 1 token = 2 (K,V) x {cfg.num_hidden_layers} ชั้น x {cfg.num_key_value_heads} head"
        f" x {head_dim} มิติ x 2 byte = {per_token / 1024:.0f} KB"
    )
    window = llm.context_window()
    print()
    for n in (2_000, 8_000, 32_000, 128_000, window):
        print(f"  prompt {n:>8,} token -> KV cache {n * per_token / 2**30:6.2f} GB")

    full = window * per_token / 2**30
    if torch.cuda.is_available():
        vram = torch.cuda.get_device_properties(0).total_memory / 2**30
        print(f"\nสรุป: โมเดลรับได้ {window:,} token แต่ถ้าใช้เต็ม KV cache อย่างเดียวก็ {full:.0f} GB")
        print(f"      การ์ดนี้มี VRAM {vram:.1f} GB และต้องแบ่งให้น้ำหนักโมเดลด้วย จึงใช้เต็ม context window ไม่ได้")

    if not measure:
        return

    print("\nวัดจริง: เวลาที่โมเดลใช้อ่าน prompt และ VRAM ที่ใช้เพิ่ม (ใช้ข้อความจาก context/)")
    tokenizer, model = llm.get_tokenizer(), llm.get_model()
    print(f"  น้ำหนักโมเดลใช้ VRAM {model.get_memory_footprint() / 2**30:.1f} GB")
    text = "\n".join(f.read_text(encoding="utf-8") for f in sorted(CONTEXT_DIR.glob("*.txt")))
    all_ids = tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"]

    def run(n: int) -> tuple[float, float]:
        ids = all_ids[:, :n].to(model.device)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        start = time.perf_counter()
        with torch.no_grad():
            # logits_to_keep=1: คำนวณ logits เฉพาะตำแหน่งสุดท้าย (ตำแหน่งเดียวที่ใช้ทาย token ถัดไป)
            model(input_ids=ids, use_cache=True, logits_to_keep=1)
        torch.cuda.synchronize()
        return time.perf_counter() - start, (torch.cuda.max_memory_allocated() - before) / 2**30

    run(50)  # รอบแรกช้าเป็นพิเศษเพราะ GPU ต้องเตรียมตัว จึงไม่นับ
    for n in (500, 2_000, 8_000):
        seconds, extra_gb = run(n)
        print(f"  prompt {n:>6,} token: อ่าน {seconds:5.2f} วินาที, VRAM เพิ่ม {extra_gb:5.2f} GB")
    print("สังเกต: prompt ยาวขึ้น -> ช้าขึ้นและกิน VRAM มากขึ้น ทุกครั้งที่ถาม เพราะต้องส่งประวัติทั้งหมดไปใหม่")


TURNS = [
    "สวัสดีครับ ผมชื่อต้น อายุ 25 ปี อยากเริ่มลงทุนเดือนละ 3,000 บาท",
    "กองทุนรวมคืออะไร",
    "หุ้นกู้ต่างจากหุ้นยังไง",
    "ผมชื่ออะไร อายุเท่าไร และอยากลงทุนเดือนละเท่าไร",
]

# งบเล็กเพื่อให้เห็นการตัดเร็วๆ ของจริงตั้งหลักพันถึงหลักหมื่น token
SMALL_BUDGET = 400
MAX_NEW_TOKENS = 100


def short(text: str, width: int = 60) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 3] + "..."


def run_conversation(title: str, memory: ChatMemory) -> None:
    print(f"\n--- {title} ---")
    for turn in TURNS:
        reply, dropped = memory.chat("ต้น", turn, temperature=0, max_new_tokens=MAX_NEW_TOKENS)
        print(f"ผู้ใช้: {turn}")
        print(f"บอท  : {reply}")
        note = f"ส่งให้โมเดล {memory.last_prompt_tokens:,} token"
        if dropped:
            note += f" | ตัดทิ้ง {len(dropped)} ข้อความ: " + ", ".join(short(m["content"], 25) for m in dropped if m["role"] == "user")
        print(f"       [{note}]")

    session = memory.session("ต้น")
    if session.summary:
        print(f"สรุปที่เก็บไว้ใน system prompt: {session.summary}")


def trimming_demo() -> None:
    print("\n" + "=" * 70)
    print("ส่วนที่ 2: ตัดประวัติตามงบ token")
    print("=" * 70)
    max_prompt = SMALL_BUDGET - MAX_NEW_TOKENS
    print(f"งบ context {SMALL_BUDGET} token - เผื่อคำตอบ {MAX_NEW_TOKENS} token = prompt ได้ไม่เกิน {max_prompt} token")
    print("คำถามสุดท้ายถามถึงข้อมูลในข้อความแรก เพื่อดูว่าบอทยังจำได้ไหม (ใช้ temperature 0)")

    run_conversation(
        "ไม่ตัดเลย (งบเท่า context window)",
        ChatMemory(SYSTEM_PROMPT, max_prompt_tokens=llm.context_window() - MAX_NEW_TOKENS),
    )
    run_conversation(
        f"window: ทิ้งของเก่าเมื่อเกิน {max_prompt} token",
        ChatMemory(SYSTEM_PROMPT, max_prompt_tokens=max_prompt, strategy="window"),
    )
    run_conversation(
        f"summary: สรุปของเก่าก่อนทิ้ง เมื่อเกิน {max_prompt} token",
        ChatMemory(SYSTEM_PROMPT, max_prompt_tokens=max_prompt, strategy="summary"),
    )
    print(
        "\nสรุป: window ทำให้บอทลืมข้อความแรก ส่วน summary จำใจความได้แต่ต้องเรียก LLM เพิ่มทุกครั้งที่ตัด"
        "\n      LangChain มีทั้งสองแบบให้เลือก (เช่น trim_messages และ summary memory)"
    )


SESSION_SCRIPT = [
    ("A", "ผมชื่อเอ รับความเสี่ยงได้น้อย"),
    ("B", "ผมชื่อบี รับความเสี่ยงได้สูง"),
    ("A", "ผมชื่ออะไร และควรเริ่มลงทุนกับอะไร"),
]


def sessions_demo() -> None:
    print("\n" + "=" * 70)
    print("ส่วนที่ 3: แยกความจำตามผู้ใช้")
    print("=" * 70)

    def run(title: str, session_of) -> None:
        print(f"\n--- {title} ---")
        memory = ChatMemory(SYSTEM_PROMPT, max_prompt_tokens=2_000)
        for user, text in SESSION_SCRIPT:
            reply, _ = memory.chat(session_of(user), text, temperature=0, max_new_tokens=MAX_NEW_TOKENS)
            print(f"ผู้ใช้ {user}: {text}")
            print(f"บอท    : {reply}")

    run("ประวัติก้อนเดียวใช้ร่วมกัน (แบบ bot_api.py เดิม)", lambda user: "ทุกคน")
    run("ประวัติแยกตาม session_id", lambda user: user)
    print(
        "\nสรุป: ถ้าใช้ประวัติร่วมกัน ตอนตอบ A บอทเห็นข้อความของ B ด้วย จึงแยกไม่ออกว่าใครเป็นใคร"
        "\n      อาจตอบชื่อผิด ไม่ยอมตอบ หรือเอาข้อมูลของคนหนึ่งไปบอกอีกคน (ข้อมูลรั่ว)"
        "\n      API จริงจึงต้องให้ผู้ใช้ส่ง session_id มาทุกครั้ง (บทที่ 6)"
    )


def chat_loop(budget: int, strategy: str) -> None:
    max_new_tokens = 256
    if budget <= max_new_tokens:
        raise SystemExit(f"--budget ต้องมากกว่า {max_new_tokens} เพราะต้องเหลือที่ให้คำตอบ {max_new_tokens} token")
    memory = ChatMemory(SYSTEM_PROMPT, max_prompt_tokens=budget - max_new_tokens, strategy=strategy)
    user = "ผู้ใช้1"
    print("=" * 70)
    print(f"คุยกับบอท | งบ {budget:,} token | วิธีตัด {strategy}")
    print("คำสั่ง: /user ชื่อ = สลับผู้ใช้ | /show = ดูสิ่งที่จะส่งให้โมเดล | ออก = จบ")
    print("=" * 70)
    llm.get_model()

    while True:
        try:
            text = input(f"\n[{user}] คุณ: ").strip()
        except EOFError:
            break
        if not text:
            continue
        if text.lower() in {"ออก", "exit", "quit"}:
            break
        if text.startswith("/user"):
            user = text.removeprefix("/user").strip() or user
            print(f"สลับเป็น {user} (ประวัติ {len(memory.session(user).messages)} ข้อความ)")
            continue
        if text == "/show":
            for m in memory.messages(user):
                print(f"  {m['role']:>9}: {short(m['content'], 80)}")
            print(f"  [ประวัติตอนนี้ {memory.prompt_tokens(user):,} / {memory.max_prompt_tokens:,} token ก่อนเพิ่มคำถามใหม่]")
            continue

        print("บอท: ", end="", flush=True)
        _, dropped = memory.chat(user, text, max_new_tokens=max_new_tokens, stream=True)
        note = f"ส่งให้โมเดล {memory.last_prompt_tokens:,} / {memory.max_prompt_tokens:,} token"
        if dropped:
            note += f" | ตัดทิ้ง {len(dropped)} ข้อความเก่า"
        print(f"\n[{note}]")


def main() -> None:
    ap = argparse.ArgumentParser(description="บทที่ 3: context window และความจำ")
    ap.add_argument("--part", type=int, choices=[1, 2, 3], help="ทำเฉพาะส่วนนี้")
    ap.add_argument("--no-measure", action="store_true", help="ส่วนที่ 1 คำนวณอย่างเดียว ไม่โหลดโมเดลมาวัด")
    ap.add_argument("--chat", action="store_true", help="คุยกับบอทเอง")
    ap.add_argument("--budget", type=int, default=1_000, help="งบ token ทั้งหมดในโหมด --chat")
    ap.add_argument("--strategy", choices=["window", "summary"], default="window", help="วิธีตัดในโหมด --chat")
    args = ap.parse_args()

    if args.chat:
        chat_loop(args.budget, args.strategy)
        return
    if args.part in (None, 1):
        cost_demo(measure=not args.no_measure)
    if args.part in (None, 2):
        trimming_demo()
    if args.part in (None, 3):
        sessions_demo()


if __name__ == "__main__":
    main()
