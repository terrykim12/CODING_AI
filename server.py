# C:\Ai\coding_Ai\server.py
import os, re, uvicorn, torch
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

BASE = "Qwen/Qwen3-8B"
ADAPTER_DIR = Path(r"C:\Ai\coding_Ai\out\qwen3_8b_qlora_full")

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

tokenizer = None
model = None
device = None

def load_model():
    global tokenizer, model, device
    if tokenizer is not None:
        return
    bf16_ok = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if bf16_ok else torch.float16
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )
    tokenizer = AutoTokenizer.from_pretrained(BASE, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        BASE, device_map="auto", quantization_config=bnb, low_cpu_mem_usage=True
    )
    peft = PeftModel.from_pretrained(base, str(ADAPTER_DIR), local_files_only=True)
    peft.eval()
    model = peft
    device = next(model.parameters()).device

def build_prompt(messages: List[dict]) -> str:
    # 간단한 OpenAI chat → SFT(stage2) 프롬프트 변환
    # 마지막 user.content를 문제로 간주
    user_parts = [m["content"] for m in messages if m.get("role") == "user"]
    raw = user_parts[-1] if user_parts else ""
    return f"### 문제\n{raw}\n\n### 정답 코드\n"

def clean_text(s: str) -> str:
    s = s.replace("\n\nHuman:", "\n").replace("\n\nAssistant:", "\n")
    s = re.sub(r"\)\s*def\s", ")\n\ndef ", s)
    s = re.sub(r"^```.*?$", "", s, flags=re.M).replace("```", "")
    return s.strip()

def extract_code(text: str) -> str:
    # '### 정답 코드' 이후만 사용
    parts = text.split("### 정답 코드", 1)
    if len(parts) == 2:
        text = parts[1]
    # 첫 import/def/class 이전 제거
    m = re.search(r"(?ms)^(?:from\s+\S+\s+import|import\s+\S+|class\s+\w+|def\s+\w+)", text)
    if m: text = text[m.start():]
    return clean_text(text)

class ChatMsg(BaseModel):
    role: str
    content: str

class ChatReq(BaseModel):
    model: Optional[str] = "qwen3-8b-qlora"
    messages: List[ChatMsg]
    temperature: Optional[float] = 0.0
    top_p: Optional[float] = 0.9
    max_tokens: Optional[int] = 256

class Choice(BaseModel):
    index: int
    finish_reason: str
    message: dict

class ChatResp(BaseModel):
    id: str
    object: str
    choices: List[Choice]

@app.get("/healthz")
def healthz():
    return {"ok": True}

@app.post("/v1/chat/completions", response_model=ChatResp)
def chat(req: ChatReq):
    load_model()
    prompt = build_prompt([m.dict() for m in req.messages])
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    gen_kwargs = dict(
        **inputs,
        max_new_tokens=int(req.max_tokens or 256),
        repetition_penalty=1.15,
        no_repeat_ngram_size=6,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        do_sample=False if (req.temperature or 0.0) == 0.0 else True,
        temperature=max(0.0, float(req.temperature or 0.0)),
        top_p=float(req.top_p or 0.9),
    )
    with torch.inference_mode():
        out = model.generate(**gen_kwargs)
    full = tokenizer.decode(out[0], skip_special_tokens=True)
    code = extract_code(full)
    return ChatResp(
        id="local-1",
        object="chat.completion",
        choices=[Choice(index=0, finish_reason="stop", message={"role": "assistant", "content": code})],
    )

if __name__ == "__main__":
    load_model()
    uvicorn.run(app, host="127.0.0.1", port=8000)
