# train_qwen3_8b_qlora.py
# Usage:
#   conda activate qwen8b
#   python train_qwen3_8b_qlora.py --data data/train.jsonl --out out/qwen3_8b_qlora --epochs 1
#
# JSONL format (one sample per line):
# {"instruction": "요구사항 설명", "input": "", "output": "정답 코드(또는 풀이)"}

import os, json, argparse, math, time, warnings, torch, random
from dataclasses import dataclass
from typing import Dict, List, Optional
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    BitsAndBytesConfig,
)
from transformers.trainer_utils import get_last_checkpoint
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel  # 이어학습용


def set_seed(seed: int = 42):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

PROMPT_TMPL = """### 문제
{instruction}
{input}

### 정답 코드
"""

def build_prompt(ins: str, inp: str) -> str:
    return PROMPT_TMPL.format(instruction=ins.strip(), input=(inp or "").strip())

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="Qwen/Qwen3-8B", help="베이스 모델")
    p.add_argument("--data", default="data/train.jsonl", help="학습 데이터(JSONL)")
    p.add_argument("--out",  default="out/qwen3_8b_qlora", help="출력 디렉토리")
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--grad_accum", type=int, default=16)
    p.add_argument("--max_len", type=int, default=1024)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup_ratio", type=float, default=0.03)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save_steps", type=int, default=200)
    p.add_argument("--logging_steps", type=int, default=20)
    p.add_argument("--target", default="qv", choices=["qv","full"],
                   help="LoRA target modules: qv(가벼움) / full(조금 더 강함)")
    p.add_argument("--lora_r", type=int, default=8)
    p.add_argument("--lora_alpha", type=int, default=16)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    args = p.parse_args()

    set_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    print(f"[info] loading tokenizer: {args.base}")
    try:
        tok = AutoTokenizer.from_pretrained(args.base, use_fast=True)
    except Exception as e:
        print("[warn] fast tokenizer load failed, falling back to slow:", e)
        tok = AutoTokenizer.from_pretrained(args.base, use_fast=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    print(f"[info] loading 4bit base model: {args.base}")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )
    base = AutoModelForCausalLM.from_pretrained(
        args.base,
        device_map="auto",
        torch_dtype=torch.float16,
        quantization_config=bnb_config,  # ✅ 최신 방식
    )

    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
    base.config.use_cache = False
    base.enable_input_require_grads()
    # ---- 이어학습: 기존 어댑터가 있으면 로드, 없으면 새로 생성 ----
    def _has_adapter(p):
        return p and os.path.isfile(os.path.join(p, "adapter_config.json"))

    # 가장 최근 체크포인트 우선 → 없으면 out 루트
    ckpt_dir = get_last_checkpoint(args.out) if os.path.isdir(args.out) else None
    adapter_dir = ckpt_dir if _has_adapter(ckpt_dir) else (args.out if _has_adapter(args.out) else None)

    if adapter_dir:
        print(f"[info] loading existing LoRA from {adapter_dir}")
        try:
            model = PeftModel.from_pretrained(base, adapter_dir, is_trainable=True)
        except TypeError:
            # 일부 peft 버전은 is_trainable 인자를 받지 않음
            model = PeftModel.from_pretrained(base, adapter_dir)
            # LoRA 파라미터를 학습 가능으로 보장
            for n, p in model.named_parameters():
                if "lora_" in n:
                    p.requires_grad = True
    else:
        target_modules = (["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]
                          if args.target == "full" else ["q_proj","v_proj"])
        lora = LoraConfig(
            r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
            bias="none", target_modules=target_modules, task_type="CAUSAL_LM",
        )
        model = get_peft_model(base, lora)

    # 디버그: 학습 가능한 파라미터 확인(선택)
    try:
        model.print_trainable_parameters()
    except Exception:
        pass

    # 소량 데이터도 빠르게 확인 가능하도록 기본 train split만 사용
    print(f"[info] loading dataset: {args.data}")
    ds = load_dataset("json", data_files={"train": args.data})["train"]

    def preprocess(ex):
        prompt = build_prompt(ex["instruction"], ex.get("input",""))
        x = tok(prompt, truncation=True, max_length=args.max_len)
        y = tok(ex["output"], truncation=True, max_length=args.max_len)
        input_ids = x["input_ids"] + y["input_ids"]
        attention_mask = [1]*len(input_ids)
        # 프롬프트 부분은 -100으로 마스킹 → 정답 코드 토큰만 loss 계산
        labels = [-100]*len(x["input_ids"]) + y["input_ids"]
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

    print("[info] tokenizing...")
    ds_tok = ds.map(preprocess, remove_columns=ds.column_names)

    print("[info] training args...")
    eval_ds = None # No eval dataset
    sig = signature(TrainingArguments)

    base_kwargs = dict(
        output_dir=args.out,
        overwrite_output_dir=True,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=3,
        optim="paged_adamw_8bit",
        bf16=(get_dtype()==torch.bfloat16),
        fp16=(get_dtype()==torch.float16),
        gradient_checkpointing=True,
        dataloader_num_workers=2,
        report_to=[],
    )

    # eval_ds가 있을 때만, 그리고 해당 인자를 지원할 때만 넣기
    if eval_ds is not None:
        if "evaluation_strategy" in sig.parameters:
            base_kwargs["evaluation_strategy"] = "steps"
        elif "eval_strategy" in sig.parameters:
            base_kwargs["eval_strategy"] = "steps"
        if "eval_steps" in sig.parameters:
            base_kwargs["eval_steps"] = max(50, args.save_steps // 2)
        if "load_best_model_at_end" in sig.parameters:
            base_kwargs["load_best_model_at_end"] = True
    else:
        if "evaluation_strategy" in sig.parameters:
            base_kwargs["evaluation_strategy"] = "no"
        elif "eval_strategy" in sig.parameters:
            base_kwargs["eval_strategy"] = "no"

    targs = TrainingArguments(**base_kwargs)

    trainer = Trainer(model=model, args=targs, train_dataset=ds_tok)
    # adapter_dir가 체크포인트라면 그걸로 재개, 아니면 완전 새 스케줄로
    resume_ckpt = ckpt_dir if _has_adapter(ckpt_dir) else False
    print(f"[info] start training  (resume_from_checkpoint={resume_ckpt})")
    try:
        trainer.train(resume_from_checkpoint=resume_ckpt)
    finally:
        print("[info] saving adapter/tokenizer")
        model.save_pretrained(args.out)
        tok.save_pretrained(args.out)
        print(f"[done] saved to: {args.out}")

if __name__ == "__main__":
    main()