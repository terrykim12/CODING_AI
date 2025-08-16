# C:\Ai\coding_Ai\train_qwen3_8b_qlora_perf.py
import os, json, argparse, math, time, warnings, torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer, AutoModelForCausalLM,
    TrainingArguments, Trainer, BitsAndBytesConfig, TrainerCallback
)
from transformers.trainer_utils import get_last_checkpoint
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel
from inspect import signature
from transformers.utils import logging as hf_logging

# 즉시 출력
os.environ["PYTHONUNBUFFERED"] = "1"

# 시끄러운 경고 억제
warnings.filterwarnings("ignore", message=".*flash attention.*")
warnings.filterwarnings("ignore", message=".*scaled_dot_product_attention.*")
hf_logging.set_verbosity_error()

def get_dtype():
    return torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16

def build_bnb():
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=get_dtype(),
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )

def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3-8B")
    ap.add_argument("--data", required=True, help="jsonl 또는 와일드카드")
    ap.add_argument("--out",  required=True)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--grad_accum", type=int, default=24)
    ap.add_argument("--save_steps", type=int, default=200)
    ap.add_argument("--logging_steps", type=int, default=10)
    # 성능/안정 하이퍼
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup_ratio", type=float, default=0.06)
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument("--max_grad_norm", type=float, default=0.3)
    # LoRA
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.1)
    ap.add_argument("--target", default="full", choices=["qv","full"])
    # eval 분할
    ap.add_argument("--eval_ratio", type=float, default=0.02)
    # ▶ 재개 제어
    ap.add_argument("--resume", default="", help="재개할 checkpoint 경로(ex. ...\\checkpoint-201). 비우면 자동탐지")
    ap.add_argument("--mode", default="true_resume", choices=["true_resume","warm_start"])
    # Windows 권장: 0
    ap.add_argument("--dataloader_num_workers", type=int, default=0)
    # 재현성
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()

# 진행률/ETA 콜백
class EtaCallback(TrainerCallback):
    def __init__(self, total_steps, logging_steps=10):
        self.total_steps = max(1, int(total_steps))
        self.logging_steps = max(1, logging_steps)
        self.start = None
        self._last_t = 0
        self._last_loss = None

    def _fmt(self, sec):
        h = int(sec // 3600); m = int((sec % 3600) // 60); s = int(sec % 60)
        return f"{h}h {m}m {s}s"

    def on_train_begin(self, args, state, control, **kw):
        self.start = time.time()
        print(f"[eta] total_steps={self.total_steps}", flush=True)

    def on_log(self, args, state, control, logs=None, **kw):
        if logs and "loss" in logs:
            try: self._last_loss = float(logs["loss"])
            except: pass
        gs = int(state.global_step)
        now = time.time()
        if gs > 0 and (now - self._last_t) >= 2:
            elapsed = now - self.start
            avg = elapsed / gs
            remain = max(0, (self.total_steps - gs) * avg)
            pct = 100.0 * gs / self.total_steps
            msg = f"[eta] step {gs}/{self.total_steps} ({pct:.1f}%)  ~  {self._fmt(remain)}"
            if self._last_loss is not None:
                msg += f"  |  loss={self._last_loss:.4f}"
            print(msg, flush=True)
            self._last_t = now

def _has(path, name):  # 파일 존재 체크
    return path and os.path.isfile(os.path.join(path, name))

def main():
    args = get_args()

    # 안전장치: torch >= 2.6 권고 (HF의 torch.load 보안 제한)
    from packaging import version
    if version.parse(torch.__version__) < version.parse("2.6"):
        print(f"[warn] torch {torch.__version__} < 2.6 → true_resume 불가. warm_start로 진행 권장.", flush=True)
        args.mode = "warm_start"

    # TF32 허용
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if args.seed is not None:
        try:
            from transformers import set_seed
            set_seed(args.seed)
        except Exception:
            pass

    print(f"[info] dtype={get_dtype()} bf16_supported={torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False}")

    print(f"[info] loading tokenizer: {args.base}")
    tok = AutoTokenizer.from_pretrained(args.base, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    print(f"[info] loading 4bit base model: {args.base}")
    base = AutoModelForCausalLM.from_pretrained(
        args.base,
        device_map="auto",
        torch_dtype=get_dtype(),
        quantization_config=build_bnb(),
        low_cpu_mem_usage=True,
    )
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
    base.config.use_cache = False
    base.enable_input_require_grads()

    # 데이터
    print(f"[info] loading dataset: {args.data}")
    ds = load_dataset("json", data_files={"train": args.data})["train"]

    # eval 분리
    eval_ds = None
    if args.eval_ratio > 0 and len(ds) >= 50:
        n_eval = max(10, int(len(ds) * args.eval_ratio))
        ds = ds.shuffle(seed=args.seed or 42)
        eval_ds = ds.select(range(n_eval))
        train_ds = ds.select(range(n_eval, len(ds)))
    else:
        train_ds = ds

    def build_text(ex):
        ins = (ex.get("instruction") or "").strip()
        ipt = (ex.get("input") or "").strip()
        out = (ex.get("output") or "").strip()
        if ipt:
            prompt = f"### 문제\n{ins}\n\n### 입력\n{ipt}\n\n### 정답 코드\n"
        else:
            prompt = f"### 문제\n{ins}\n\n### 정답 코드\n"
        return prompt + out

    def enc(ex):
        e = tok(build_text(ex), truncation=True, max_length=args.max_len, padding="max_length")
        e["labels"] = e["input_ids"].copy()  # 필요시 -100 마스킹 적용 가능
        return e

    print("[info] tokenizing...")
    train_ds = train_ds.map(enc, remove_columns=train_ds.column_names, num_proc=1)
    if eval_ds is not None:
        eval_ds = eval_ds.map(enc, remove_columns=eval_ds.column_names, num_proc=1)

    # 총 스텝 (ETA용)
    per_device_bs = 1
    dataloader_steps = math.ceil(len(train_ds) / per_device_bs)
    steps_per_epoch = math.ceil(dataloader_steps / max(1, args.grad_accum))
    total_steps = int(steps_per_epoch * args.epochs)
    print(f"[info] steps_per_epoch={steps_per_epoch}, total_steps={total_steps}")

    # ----- 재개 경로 탐지 -----
    ckpt_dir = None
    if args.resume:
        ckpt_dir = args.resume
    else:
        ckpt_dir = get_last_checkpoint(args.out) if os.path.isdir(args.out) else None

    # LoRA 타깃 모듈
    target_modules = (["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]
                      if args.target == "full" else ["q_proj","v_proj"])

    # 모델 구성: true_resume vs warm_start
    resume_ckpt = False
    if args.mode == "true_resume" and ckpt_dir and os.path.isdir(ckpt_dir):
        # 체크포인트 안에 어댑터가 있으면 그걸로 로드 + trainer가 옵티마이저/스케줄러까지 복원
        if _has(ckpt_dir, "adapter_config.json") or _has(ckpt_dir, "adapter_model.safetensors"):
            print(f"[info] true-resume: loading PeftModel from {ckpt_dir}")
            try:
                model = PeftModel.from_pretrained(base, ckpt_dir, is_trainable=True)
            except TypeError:
                model = PeftModel.from_pretrained(base, ckpt_dir)
                for n,p in model.named_parameters():
                    if "lora_" in n: p.requires_grad = True
            resume_ckpt = ckpt_dir  # ← optimizer/scheduler까지 복원
        else:
            print(f"[warn] checkpoint found but no adapter in {ckpt_dir} → fallback to warm_start")
            args.mode = "warm_start"

    if args.mode == "warm_start":
        print("[info] warm-start: 새 LoRA 구성 후 가중치만 이어 학습(optimizer는 리셋)")
        lora = LoraConfig(
            r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
            bias="none", target_modules=target_modules, task_type="CAUSAL_LM",
        )
        model = get_peft_model(base, lora)
        # out 루트에 어댑터가 있으면 그걸 초기값으로 로드(선택)
        root_adapter = args.out if _has(args.out, "adapter_config.json") else ""
        if root_adapter:
            print(f"[info] warm-start init from {root_adapter}")
            model = PeftModel.from_pretrained(base, root_adapter, is_trainable=True)

    # ---- TrainingArguments (버전 호환 키만 사용) ----
    sig = signature(TrainingArguments)
    def add_if(d, k, v):
        if k in sig.parameters and v is not None: d[k] = v

    ta = {}
    add_if(ta, "output_dir", args.out)
    add_if(ta, "overwrite_output_dir", True)
    add_if(ta, "per_device_train_batch_size", 1)
    add_if(ta, "gradient_accumulation_steps", args.grad_accum)
    add_if(ta, "num_train_epochs", args.epochs)
    add_if(ta, "learning_rate", args.lr)
    add_if(ta, "lr_scheduler_type", "cosine")
    add_if(ta, "warmup_ratio", args.warmup_ratio)
    add_if(ta, "weight_decay", args.weight_decay)
    add_if(ta, "max_grad_norm", args.max_grad_norm)
    add_if(ta, "logging_steps", args.logging_steps)
    add_if(ta, "save_steps", args.save_steps)
    add_if(ta, "save_total_limit", 3)
    add_if(ta, "optim", "paged_adamw_8bit")
    # dtype
    if get_dtype() == torch.bfloat16: add_if(ta, "bf16", True)
    else: add_if(ta, "fp16", True)
    # 체크포인트/로깅
    add_if(ta, "gradient_checkpointing", True)
    add_if(ta, "report_to", [])
    add_if(ta, "disable_tqdm", True)
    # Windows 안전값 반영
    add_if(ta, "dataloader_num_workers", args.dataloader_num_workers)
    # (선택) 재현성
    add_if(ta, "seed", args.seed)

    if eval_ds is not None:
        if "evaluation_strategy" in sig.parameters: ta["evaluation_strategy"] = "steps"
        elif "eval_strategy" in sig.parameters:     ta["eval_strategy"] = "steps"
        add_if(ta, "eval_steps", max(50, args.save_steps // 2))
        add_if(ta, "do_eval", True)
        add_if(ta, "load_best_model_at_end", True)
    else:
        if "evaluation_strategy" in sig.parameters: ta["evaluation_strategy"] = "no"
        elif "eval_strategy" in sig.parameters:     ta["eval_strategy"] = "no"
        add_if(ta, "do_eval", False)

    print("[info] TrainingArguments kwargs:", sorted(ta.keys()))
    targs = TrainingArguments(**ta)

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        callbacks=[EtaCallback(total_steps, logging_steps=args.logging_steps)],
    )

    print(f"[info] start training  (resume_from_checkpoint={resume_ckpt})")
    trainer.train(resume_from_checkpoint=resume_ckpt)
    print("[info] saving adapter/tokenizer")
    trainer.model.save_pretrained(args.out, safe_serialization=True)
    tok.save_pretrained(args.out)
    print(f"[done] saved to: {args.out}")

if __name__ == "__main__":
    main()



