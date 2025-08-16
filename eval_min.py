# eval_min.py (간단한 통과율)
import os, json, torch, subprocess, tempfile, textwrap
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

BASE="Qwen/Qwen3-8B"; ADAPTER=r"C:\Ai\coding_Ai\out\qwen3_8b_qlora"
tok = AutoTokenizer.from_pretrained(BASE, use_fast=True); tok.pad_token = tok.eos_token
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4")
base = AutoModelForCausalLM.from_pretrained(BASE, device_map="auto", torch_dtype=torch.float16, quantization_config=bnb)
model = PeftModel.from_pretrained(base, ADAPTER, local_files_only=True)

problems = [
    "### 문제\n리스트에서 중복을 제거하고 정렬하여 반환하는 함수와 간단한 테스트를 작성\n\n### 정답 코드\n",
    "### 문제\nPyTorch에서 2개 선형층+ReLU 모델 만들고 임의 데이터로 한 스텝 학습\n\n### 정답 코드\n",
]
ok = 0
for p in problems:
    ids = tok(p, return_tensors="pt").to("cuda")
    out = model.generate(**ids, max_new_tokens=256, temperature=0.1, top_p=0.9)
    code = tok.decode(out[0], skip_special_tokens=True).split("### 정답 코드")[-1]
    code = code.replace("```python"," ").replace("```","" ).strip()
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(code+"\n"); path=f.name
    try:
        subprocess.run(["python", path], timeout=10, check=True, capture_output=True)
        ok += 1
    except Exception as e:
        pass
    finally:
        os.remove(path)
print("pass:", ok, "/", len(problems))