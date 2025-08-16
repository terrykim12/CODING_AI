import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

BASE = "Qwen/Qwen3-8B"
ADAPTER = Path(r"C:\Ai\coding_Ai\out\qwen3_8b_qlora_full")

# ---- load once ----
tok = AutoTokenizer.from_pretrained(BASE, use_fast=True)
if tok.pad_token is None: tok.pad_token = tok.eos_token
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=(torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16), bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4")
base = AutoModelForCausalLM.from_pretrained(BASE, device_map="auto", quantization_config=bnb, low_cpu_mem_usage=True)
model = PeftModel.from_pretrained(base, str(ADAPTER), local_files_only=True)
model.eval()
device = next(model.parameters()).device

app = FastAPI()

class Req(BaseModel):
    prompt: str
    max_new_tokens: int = 256
    temperature: float = 0.0
    top_p: float = 0.9
    only_code: bool = True
    strict_def: bool = True

def wrap_stage2(p: str) -> str:
    return f"### 문제\n{p}\n\n### 정답 코드\n"

import re, ast
FENCE_RE = re.compile(r"```(?:python)?\s*(.+?)```", re.DOTALL|re.I)
SIG_RE   = re.compile(r"(?ms)^(?:from\s+\S+\s+import|import\s+\S+|class\s+\w+|def\s+\w+)")

def sanitize_text(t:str)->str:
    t = re.sub(r'\)\s*def\s', ')\n\ndef ', t)
    t = re.sub(r'print\([^\)]*\)\s*def\s', '\n\ndef ', t)
    t = t.replace("\n\nHuman:","\n").replace("\n\nAssistant:","\n")
    return t

def strip_completion(full:str, prompt:str)->str:
    if full.startswith(prompt): return full[len(prompt):]
    k = full.rfind("### 정답 코드")
    return full[k+len("### 정답 코드"):] if k!=-1 else full

def extract_code(text:str)->str:
    m = FENCE_RE.findall(text)
    code = m[0] if m else text
    code = re.sub(r"^```.*?$","",code,flags=re.M).replace("```","")
    a = SIG_RE.search(code)
    if a: code = code[a.start():]
    lines = [ln.rstrip() for ln in code.splitlines()]
    dedup, prev = [], None
    for ln in lines:
        if ln != prev: dedup.append(ln); prev=ln
    return "\n".join(dedup).strip()

def extract_imports_plus_first_def(code:str)->str:
    m = re.search(r'(?m)^\s*def\s+\w+\s*\(.*\)\s*:', code)
    if not m: return code.strip()
    i = m.start()
    pre = code[:i].splitlines()
    kept = []
    for ln in pre:
        if re.match(r'^\s*(?:import\s+\S+|from\s+\S+\s+import\s+\S+)\s*$', ln) or ln.strip()=="":
            kept.append(ln.rstrip())
    rest = code[i:]
    out=[rest.splitlines()[0]]; indent=None
    for ln in rest.splitlines()[1:]:
        if not ln.strip(): out.append(ln); continue
        cur = len(ln)-len(ln.lstrip())
        if indent is None: indent=cur
        if cur < indent and ln.strip(): break
        out.append(ln)
    func="\n".join(out).rstrip()
    return ("\n".join([*kept, func])).strip()

def ensure_python_sane(code:str)->str:
    try:
        ast.parse(code); return code
    except SyntaxError:
        # 가벼운 보정
        code = code.replace("nonegative","non-negative")
        code = code.replace("(0[1-8]|[12][0-9]|3[01])","(0[1-9]|[12][0-9]|3[01])")
        try: ast.parse(code); return code
        except SyntaxError: return code

@app.post("/infer")
def infer(req: Req):
    prompt = wrap_stage2(req.prompt)
    inputs = tok(prompt, return_tensors="pt").to(device)
    kwargs = dict(**inputs, max_new_tokens=req.max_new_tokens, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, no_repeat_ngram_size=6, repetition_penalty=1.15)
    if req.temperature>0: kwargs.update(temperature=req.temperature, top_p=req.top_p, do_sample=True)
    with torch.inference_mode():
        out = model.generate(**kwargs)
    text = tok.decode(out[0], skip_special_tokens=True)
    text = sanitize_text(text)
    comp = strip_completion(text, prompt)
    code = extract_code("### 정답 코드\n"+comp)
    code = ensure_python_sane(code)
    if req.strict_def: code = extract_imports_plus_first_def(code)
    return {"code": code}
