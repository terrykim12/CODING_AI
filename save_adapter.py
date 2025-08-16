# save_adapter.py — LoRA 어댑터 폴더 강제 생성(학습 전)
import torch, os
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model

BASE   = "Qwen/Qwen3-8B"
OUTDIR = r"C:\Ai\coding_Ai\out\qwen3_8b_qlora"  # 절대경로 권장
os.makedirs(OUTDIR, exist_ok=True)

tok = AutoTokenizer.from_pretrained(BASE, use_fast=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
)

model = AutoModelForCausalLM.from_pretrained(
    BASE,
    device_map="auto",
    torch_dtype=torch.float16,
    quantization_config=bnb,
)

lora = LoraConfig(
    r=8, lora_alpha=16, lora_dropout=0.05, bias="none",
    target_modules=["q_proj","v_proj"], task_type="CAUSAL_LM"
)
model = get_peft_model(model, lora)

print("[info] saving adapter skeleton ->", OUTDIR)
model.save_pretrained(OUTDIR)
tok.save_pretrained(OUTDIR)
print("[done] expected files: adapter_config.json / adapter_model.safetensors")
