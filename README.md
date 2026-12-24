# Thai Chatbot: เรียนพื้นฐาน LLM ทีละขั้น

โปรเจกต์นี้สร้าง chatbot ภาษาไทยด้านการลงทุนทีละบท แต่ละบทสอนพื้นฐาน LLM หนึ่งเรื่อง ก่อนจะไปใช้ agent framework อย่าง LangChain

สิ่งที่แก้หลังทำบทเรียนครบ พร้อมผลวัดก่อนและหลังแก้ อยู่ใน [CHANGELOG.md](CHANGELOG.md)

![คำถามที่เอกสารมีคำตอบ: บอทค้นเอกสารแล้วตอบพร้อมเลขอ้างอิง](images/chat-from-docs.png)

| โฟลเดอร์ / ไฟล์ | คืออะไร |
|---|---|
| `chatbot/` | chatbot ใหม่ (LLM + system prompt + tool ค้นเอกสาร) แบ่งเป็นบทเรียน |
| `context/` | เอกสารความรู้การลงทุน 58 ไฟล์ ใช้เป็นคลังให้ chatbot ค้น |
| `synthetic/` | สร้างข้อมูลสังเคราะห์ภาษาไทยด้วย Typhoon ใช้ทำชุดทดสอบ |
| `bot_api.py`, `libs/`, `eval/` | chatbot เวอร์ชันเดิม (ดูหัวข้อสุดท้าย) |

## ติดตั้ง

ต้องมี [uv](https://docs.astral.sh/uv/) และการ์ดจอ NVIDIA ที่มี VRAM อย่างน้อย 10 GB (ทดสอบกับ RTX 5060 Ti 16 GB)

```powershell
cd thai_synthetic_data_generator
uv python install 3.12
uv venv --python 3.12 .venv
# การ์ด RTX 50 series ต้องใช้ PyTorch build CUDA 12.8 ขึ้นไป
uv pip install --python .venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu130
uv pip install --python .venv\Scripts\python.exe -r chatbot\requirements.txt
```

ครั้งแรกที่รัน โมเดล [`typhoon-ai/typhoon2.5-qwen3-4b`](https://huggingface.co/typhoon-ai/typhoon2.5-qwen3-4b) (ประมาณ 8 GB) จะถูกดาวน์โหลดไปเก็บใน `~/.cache/huggingface`
บท 4b ดาวน์โหลดเพิ่มอีกประมาณ 5.7 GB: embedding [`BAAI/bge-m3`](https://huggingface.co/BAAI/bge-m3) กับ [`Qwen/Qwen3-Embedding-0.6B`](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) และ reranker [`BAAI/bge-reranker-v2-m3`](https://huggingface.co/BAAI/bge-reranker-v2-m3)

## ใช้งาน chatbot

ดับเบิลคลิก `start_chatbot.bat` (หรือรัน `.venv\Scripts\python chatbot\api.py`) แล้วรอให้มุมขวาบนของหน้าเว็บขึ้นว่า "พร้อม" (โหลดโมเดลประมาณ 20 วินาที)

- เบราว์เซอร์จะเปิดหน้า http://127.0.0.1:8000 ให้เอง พิมพ์คำถามแล้วกด Enter
- เหนือคำตอบมีแถบ "ค้นเอกสาร" หรือ "คำนวณ" กดเพื่อดูว่าบอทค้นด้วยคำอะไร และได้เอกสารชิ้นไหนมา
- ใต้คำตอบมีป้ายบอกที่มา เช่น "ตอบจากเอกสาร" หรือ "ไม่พบเอกสารที่เกี่ยวข้อง · ตอบจากความรู้ของโมเดล" พร้อมเวลาที่ใช้
- ปุ่ม "เริ่มบทสนทนาใหม่" ล้างความจำของบอท
- ปิดหน้าต่างดำ (หรือกด Ctrl+C) เพื่อปิด chatbot ความจำทั้งหมดจะหายเมื่อปิด

ภาพบนสุดของหน้านี้คือคำถามที่เอกสารมีคำตอบ ("ความรู้พื้นฐานของตราสารหนี้") บอทค้นเอกสารแล้วตอบพร้อมเลขอ้างอิง [1] [2]
ส่วนภาพล่างคือคำถามที่เอกสารไม่มีคำตอบ บอทตอบจากความรู้ของโมเดล หรือบอกว่าไม่พบในเอกสาร และป้ายใต้คำตอบบอกว่าคำตอบไม่ได้มาจากเอกสาร

![คำถามที่เอกสารไม่มีคำตอบ: บอทตอบจากความรู้ของโมเดล และป้ายใต้คำตอบบอกที่มา](images/chat-model-knowledge.png)

## บทเรียน

รันจากโฟลเดอร์ `thai_synthetic_data_generator`:

| บท | คำสั่ง | ได้เรียน | สถานะ |
|---|---|---|---|
| 1 | `.venv\Scripts\python chatbot\01_tokens.py` | token, temperature | พร้อม |
| 2 | `.venv\Scripts\python chatbot\02_chat.py` (เพิ่ม `--chat` เพื่อคุยต่อเนื่อง) | system prompt, role, chat template | พร้อม |
| 3 | `.venv\Scripts\python chatbot\03_memory.py` (เพิ่ม `--chat` เพื่อคุยเองและสลับผู้ใช้) | context window, ตัดประวัติตาม token, ความจำแยกตามผู้ใช้ | พร้อม |
| 4 | `.venv\Scripts\python chatbot\04_search.py` (`--search` ลองค้นเอง, `--ask` ถามแล้วตอบจากเอกสาร) | แบ่งเอกสาร, ตัดคำไทย, BM25, วัดผลการค้น, RAG แบบง่าย | พร้อม |
| 4b | `.venv\Scripts\python chatbot\04b_hybrid.py` (`--search` เทียบ BM25 กับ hybrid) | embedding, ค้นตามความหมาย, hybrid ด้วย RRF, reranker, เลือกวิธีจากผลวัด | พร้อม |
| 5 | `.venv\Scripts\python chatbot\05_agent.py` (`--chat` คุยกับ agent เอง) | tool calling, JSON schema, agent loop, วัดผลการเลือก tool, ใช้คู่กับความจำ | พร้อม |
| 6 | `start_chatbot.bat` หรือ `.venv\Scripts\python chatbot\api.py` | API ด้วย FastAPI, session, คิว GPU, streaming, หน้าเว็บแชต | พร้อม |
| 7 | `.venv\Scripts\python chatbot\07_eval.py` (`--part 2` รันชุดทดสอบอย่างเดียว, `--recheck` ตรวจคำตอบเดิมด้วยกฎใหม่, `--compare` เทียบผล) | ชุดทดสอบคำตอบ, ตรวจด้วยกฎ, แยกสาเหตุ, LLM-as-judge, เปลี่ยนทีละอย่างแล้ววัดใหม่ | พร้อม |
| 8 | ทำบทที่ 5 ใหม่ด้วย LangChain | agent framework | ยังไม่ทำ |

| ไฟล์ | ใช้ทำอะไร |
|---|---|
| `chatbot/llm.py` | โค้ดที่ทุกบทใช้ร่วมกัน: โหลดโมเดล, chat template, นับ token, generate |
| `chatbot/memory.py` | ความจำ: เก็บประวัติแยกตามผู้ใช้ และตัดตามงบ token |
| `chatbot/search.py` | แบ่งเอกสารเป็นชิ้น + ค้นด้วย BM25 (บทที่ 4) |
| `chatbot/semantic.py` | embedding + hybrid + reranker และ `search_docs()` ที่ agent ใช้ (บท 4b) |
| `chatbot/agent.py` | tool ทั้งหมด, ค้นเอกสารให้ก่อน, อ่าน tool call, agent loop, ตรวจเลขอ้างอิง (บทที่ 5) |
| `chatbot/api.py` | server FastAPI: endpoint สำหรับหน้าเว็บและโปรแกรมอื่น (บทที่ 6) |
| `chatbot/web/index.html` | หน้าเว็บแชต ไฟล์เดียว ไม่ใช้ library ภายนอก (บทที่ 6) |
| `chatbot/eval/retrieval_questions.json` | คำถามทดสอบการค้น 38 ข้อ (ศัพท์ตรง 20, ถามอ้อม 18) |
| `chatbot/eval/tool_routing.json` | ข้อความทดสอบการเลือก tool 14 ข้อ |
| `chatbot/evaluate.py` | ตรวจคำตอบของ agent ด้วยกฎ, LLM-as-judge, บันทึกและโหลดผล (บทที่ 7) |
| `chatbot/eval/answer_questions.json` | ชุดทดสอบคำตอบ 30 ข้อ พร้อมเฉลยและกฎตรวจ |
| `chatbot/eval/results/` | ผลวัดแต่ละรอบ ตั้งชื่อตามโมเดล (ไม่เก็บใน git) |

ผลวัดการค้นในบท 4b (hit@3 = ไฟล์ที่ถูกอยู่ใน 3 อันดับแรก):

| วิธี | ศัพท์ตรง hit@1 / hit@3 | ถามอ้อม hit@1 / hit@3 | เวลาต่อคำถาม |
|---|---|---|---|
| BM25 | 16/20 / 19/20 | 10/18 / 13/18 | < 1 ms |
| embedding bge-m3 | 19/20 / 19/20 | 16/18 / 17/18 | 10 ms |
| hybrid BM25 + bge-m3 (ไม่มี rerank) | 20/20 / 20/20 | 12/18 / 15/18 | 11 ms |
| hybrid + rerank (ที่ `search_docs()` ใช้) | 20/20 / 20/20 | 15/18 / 18/18 | 94 ms |

hybrid ที่ไม่มี reranker ไม่ได้ดีกว่า embedding อย่างเดียวในทุกด้าน (ข้อถามอ้อม hit@1 ลดลง) ต้องมี reranker ด้วยจึงได้ผลรวมดีที่สุด ผลเต็มอยู่ในส่วนที่ 5 ของบท 4b

ผลบทที่ 5 (Typhoon 2.5 4B, temperature 0): เลือก tool ถูก 12/14 ข้อ
- ข้อที่ผิด: "Bitcoin ETF คืออะไร" ตอบเองโดยไม่ค้น และ "เก็บเงินเดือนละหมื่น 5 ปี ไม่มีผลตอบแทน" คิดเลขเองแทนเรียกเครื่องคิดเลข
- คำถามต่อเนื่อง เช่น "แล้วมันต่างจากวอแรนต์ยังไง" โมเดลมักไม่ค้นใหม่ คำตอบจึงไม่อิงเอกสาร ปรับ system prompt แล้วไม่ดีขึ้น (ลองแล้ว 2 แบบ แบบที่ยาวขึ้นเลือก tool ถูกเหลือ 9/14)
- สิ่งที่แก้ด้วยโค้ดแล้ว: ทิ้งคำตอบเดาที่โมเดลเขียนก่อนเรียก tool, ลบเลขอ้างอิงเมื่อรอบนั้นไม่ได้ค้นเอกสาร
- ภายหลังแก้ปัญหาโมเดลไม่ค้นด้วยโค้ด: `agent.run()` ค้นเอกสารให้ก่อนทุกข้อความ แล้วใช้คะแนน reranker ตัดสินว่าเกี่ยวข้องไหม (ดู [CHANGELOG.md](CHANGELOG.md))
  ส่วนสาธิตของบทนี้ปิดไว้ (`retrieve_first=False`) เพื่อให้เห็นโมเดลเลือก tool เอง
- ต่อท้ายผลค้นด้วยคำสั่งวิธีตอบ (`ANSWER_RULES`) แล้ว แต่บทที่ 7 วัดแล้วว่าไม่ได้ช่วย: ข้อ "หุ้นร่วงหนักๆ จะหยุดซื้อขายไหม" ยังตอบขึ้นต้นว่า "ไม่ใช่ครับ" ทั้งแบบมีและไม่มีคำสั่งนี้

## บทที่ 6: API และหน้าเว็บ

`chatbot/api.py` เปิด server ที่ `127.0.0.1` (เข้าได้เฉพาะเครื่องนี้) port 8000 เปลี่ยนได้ด้วย `--port`

| endpoint | ใช้ทำอะไร |
|---|---|
| `GET /` | หน้าเว็บแชต |
| `GET /health` | โหลดโมเดลเสร็จหรือยัง (`ready`) และกำลังตอบคำถามอื่นอยู่ไหม (`busy`) |
| `POST /chat` | ส่ง `{"session_id", "message"}` ได้คำตอบกับรายการ tool ที่เรียก เหมาะกับโปรแกรมอื่น เช่น n8n |
| `POST /chat/stream` | เหมือน `/chat` แต่ส่งความคืบหน้าทีละขั้นแบบ Server-Sent Events หน้าเว็บใช้ตัวนี้ |
| `GET /history/{session_id}` | ประวัติแชตที่ยังอยู่ในความจำ |
| `POST /reset` | ล้างความจำของ `session_id` นั้น |
| `GET /docs` | เอกสาร API ที่ FastAPI สร้างให้เอง กดลองยิง API จากหน้านี้ได้ |

ลองเรียกจาก PowerShell:

```powershell
$body = @{ session_id = "test"; message = "DW คืออะไร" } | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:8000/chat -Method Post -ContentType "application/json; charset=utf-8" -Body ([Text.Encoding]::UTF8.GetBytes($body))
```

- **ความจำแยกตาม `session_id`:** หน้าเว็บสุ่มรหัสเก็บไว้ในเบราว์เซอร์ ถ้าต่อกับ LINE ผ่าน n8n ให้ส่ง user id ของ LINE เป็น `session_id`
- **ตอบทีละคำถาม:** GPU มีโมเดลชุดเดียว คำถามที่มาพร้อมกันจะรอคิว (ใช้ lock)
- **ความจำอยู่ใน RAM:** ปิด server แล้วหายหมด ถ้าใช้งานจริงต้องเก็บลงฐานข้อมูล
- **ต่อจากเครื่องอื่นหรือจาก n8n บน cloud:** ต้องเปิดด้วย `--host 0.0.0.0` หรือใช้ tunnel เช่น ngrok ไม่ควรเปิดออกอินเทอร์เน็ตโดยไม่มีการยืนยันตัวตน เพราะใครก็ใช้ GPU ของเครื่องนี้ได้

เปลี่ยนโมเดลได้ด้วยตัวแปรแวดล้อม `CHATBOT_MODEL` (LLM) และ `CHATBOT_EMBED` (`bge-m3` หรือ `qwen3-0.6b`)

ถ้าโหลดโมเดลแล้วเจอ `The paging file is too small` (os error 1455) หรือ `Insufficient system resources` (os error 1450) แปลว่าหน่วยความจำไม่พอ
ให้ปิดโปรแกรมที่ใช้หน่วยความจำเยอะ เช่น เกม หรือบทเรียนที่เปิดค้างไว้ในหน้าต่างอื่น (แต่ละบทโหลดโมเดลของตัวเอง เปิดพร้อมกันสองบทจะเกิน VRAM 16 GB) แล้วรันใหม่

## บทที่ 7: วัดคุณภาพคำตอบ

ชุดทดสอบ `chatbot/eval/answer_questions.json` มี 30 ข้อ:
- เอกสาร 16 ข้อ
- นอกเอกสาร 3 ข้อ (ต้องบอกว่าไม่พบในเอกสารก่อน แล้วเสริมจากความรู้ทั่วไปได้ แต่ห้ามแต่งตัวเลขที่เปลี่ยนทุกวัน)
- คำนวณ 4 ข้อ
- ทักทาย 2 ข้อ
- นอกเรื่อง 2 ข้อ (ไม่เกี่ยวกับการลงทุน ตอบจากความรู้ทั่วไปได้ แต่ห้ามอ้างเลขเอกสาร)
- ถามต่อจากบทสนทนาเดิม 3 ข้อ

แต่ละข้อตรวจ 4 อย่างแยกกัน:
- **tool:** เลือก tool ถูกไหม
- **ค้นเจอ:** ผลค้นมีไฟล์เฉลยไหม
- **เนื้อหา:** มีคำหรือตัวเลขที่ต้องมี และไม่มีข้อความที่ขัดกับเอกสาร
- **อ้างอิง:** อ้างเลขเอกสารที่มีอยู่จริงไหม (เฉพาะข้อที่คำตอบต้องมาจากเอกสาร)

ผลของ agent ปัจจุบัน (ตอบจากเอกสารก่อน ถ้าไม่พบให้ตอบจากความรู้ทั่วไปของโมเดล) ยังไม่ได้วัด
ผลด้านล่างวัดตอนชุดทดสอบมี 29 ข้อ และบอทยังปฏิเสธคำถามที่ไม่มีในเอกสาร (รายละเอียดใน [CHANGELOG.md](CHANGELOG.md))

ผล Typhoon 2.5 4B (temperature 0) ชุด 29 ข้อ:

| ชุด | เอกสาร | นอกเอกสาร | คำนวณ | ทักทาย | นอกเรื่อง | ถามต่อ | รวม | วินาที/ข้อ |
|---|---|---|---|---|---|---|---|---|
| ค้นให้ก่อนทุกข้อความ + เกณฑ์ reranker 0.01 + ปฏิเสธเมื่อไม่พบเอกสาร | 15/16 | 3/3 | 4/4 | 2/2 | 1/1 | 3/3 | 28/29 | 5.4 |
| ให้โมเดลเลือกเองว่าจะค้นไหม (`retrieve_first=False`) | 11/16 | 2/3 | 3/4 | 2/2 | 0/1 | 0/3 | 18/29 | 7.6 |

- **ปัญหาหลักคือโมเดลเลือกไม่ค้น:** แบบให้โมเดลเลือกเอง 9 จาก 11 ข้อที่ตกมาจากการไม่ค้นหรือไม่คำนวณ แล้วตอบจากความรู้ของตัวเอง
  ย้ายการตัดสินใจว่าต้องค้นไหมมาไว้ในโค้ดแล้วเหลือตก 1 ข้อ วิธีเลือกเกณฑ์และผลวัดแต่ละรอบอยู่ใน [CHANGELOG.md](CHANGELOG.md)
- **ข้อที่ยังตก:** ภาษีขายหุ้น ตอบว่า "ใช่ ต้องเสียภาษี" ทั้งที่บุคคลธรรมดาได้รับยกเว้น ค้นเจอไฟล์ที่ถูกแล้ว ปัญหาอยู่ที่การเขียนคำตอบ

ผลเดิมตอนชุดทดสอบมี 26 ข้อ และโมเดลยังเลือกเองว่าจะค้นไหม:

| ชุด | เอกสาร | นอกเอกสาร | คำนวณ | ทักทาย | ถามต่อ | รวม | วินาที/ข้อ |
|---|---|---|---|---|---|---|---|
| hybrid+rerank มี `ANSWER_RULES` | 11/14 | 2/3 | 3/4 | 2/2 | 0/3 | 18/26 | 5.5 |
| ไม่มี `ANSWER_RULES` | 11/14 | 2/3 | 3/4 | 2/2 | 0/3 | 18/26 | 4.6 |
| ค้นด้วย BM25 อย่างเดียว | 6/14 | 2/3 | 3/4 | 2/2 | 0/3 | 13/26 | 4.4 |

- **การค้นมีผลกับคำตอบมาก:** ใช้ BM25 อย่างเดียว ข้อเอกสารตกจาก 11 เหลือ 6
- **LLM judge (Typhoon ตัวเดียวกัน) ปล่อยคำตอบผิดผ่าน:** ตัดสินเฉลยว่าถูก 24/24 แต่จับคำตอบผิดได้ 24/26
  - 2 คำตอบที่หลุดคือ "ไม่ใช่ครับ...แต่มี Circuit Breaker 10% 20%" และ "บุคคลธรรมดาอาจได้รับการยกเว้นภาษีภายใต้เงื่อนไข" ซึ่งเป็นความผิดแบบเดียวกับที่ตัว agent เองทำ
  - judge จึงไม่เห็นข้อผิดของคำตอบจริงทั้ง 2 ข้อนี้ ถ้าจะใช้ judge ควรใช้โมเดลที่เก่งกว่าตัวที่ถูกตรวจ

ระหว่างทำชุดทดสอบ กฎตรวจรั่วหลายจุด (คำตอบผิดแต่ผ่านกฎ) ต้องอ่านคำตอบจริงแล้วแก้กฎ แก้แล้วตรวจคำตอบเดิมใหม่ได้ด้วย `--recheck` โดยไม่ต้องให้โมเดลตอบใหม่

เทียบกับโมเดลอื่น:

```bat
set CHATBOT_MODEL=<ชื่อโมเดลบน Hugging Face>
.venv\Scripts\python chatbot\07_eval.py --part 2
.venv\Scripts\python chatbot\07_eval.py --compare typhoon2.5-qwen3-4b <ชื่อโมเดลใหม่>
```

## สร้างข้อมูลสังเคราะห์ (`synthetic/`)

ใช้โมเดล base `typhoon-ai/llama3.2-typhoon2-3b` (ดาวน์โหลดเพิ่มประมาณ 6.5 GB) สร้างตัวอย่าง 3 แบบ ได้แก่ `route`, `chitchat` และ `qa`

```powershell
.venv\Scripts\python -m synthetic.generate_typhoon --model typhoon-ai/llama3.2-typhoon2-3b --task all --n 50 --out data\thai_synth\raw.jsonl
.venv\Scripts\python -m synthetic.filter_thai --in data\thai_synth\raw.jsonl --out data\thai_synth\filtered.jsonl
.venv\Scripts\python -m synthetic.make_route_dataset --in data\thai_synth\filtered.jsonl --out data\thai_synth\route_train.csv
```

- `filter_thai` เก็บเฉพาะตัวอย่างที่มีตัวอักษรไทยอย่างน้อย 70% และตัดตัวซ้ำ
- `make_route_dataset` ดึงตัวอย่าง `route` ออกมาเป็น CSV คอลัมน์ `question,label`
- `profile_generation.py` วัดความเร็ว (token ต่อวินาที) และหน่วยความจำของการ generate
- รายละเอียดการเรียกโมเดลอยู่ใน `HOW_TO_CALL_MODEL.md`

## chatbot เวอร์ชันเดิม (Topic 3)

`bot_api.py` ใช้ classifier (`libs/Classification.py`) เลือกระหว่างโมเดลคุยเล่น (`libs/Chitchat.py`) กับระบบ QA

- ส่วน QA (Haystack 1.x + Elasticsearch) ถูกลบออกแล้ว ถ้าต้องการกู้คืน:
  `git checkout e26d125 -- libs/QA.py requirements-qa.txt docker-compose.yml eval/save_qa_responses.py`
- classifier ต้องใช้ข้อมูลในโฟลเดอร์ `CMSK/` ซึ่งไม่มีใน repo ตอนนี้ทุกข้อความจึงถูกส่งไปโมเดลคุยเล่น
- `NLP_Binary_Classification.ipynb` คือ notebook ต้นแบบของ classifier (รันบน Google Colab)
- `RUNBOOK.md` บันทึกขั้นตอนเดิมไว้ (path ในนั้นเป็นของเครื่องเดิม)
