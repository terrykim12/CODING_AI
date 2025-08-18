"""
OpenAI-compatible local LLM server (FastAPI)
- Endpoints: /v1/models, /v1/chat/completions (SSE stream), /v1/completions, /v1/embeddings
- Qwen3-8B + optional PEFT LoRA adapter
- Code-only mode (Stage2 + sanitize via infer.py) and Chat mode (history-aware)

Run:
  conda activate qwen8b
  python server_local.py --base Qwen/Qwen3-8B --adapter C:/Ai/coding_Ai/out/qwen3_8b_qlora_full --host 127.0.0.1 --port 8000
"""

from __future__ import annotations
import os, time, json, argparse, threading, re
from typing import Any, Iterable, Optional, List, Dict

import torch
import uvicorn
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from pydantic import BaseModel, Field, ConfigDict
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, TextIteratorStreamer, GenerationConfig
from peft import PeftModel

# project-local
from infer import stage2_wrap, sanitize_and_extract

# ----------------- Defaults -----------------
DEFAULT_BASE = "Qwen/Qwen3-8B"
MODEL_ID = "qwen3-8b-local"
MAX_INPUT_LEN = 4096

TOK = None
MODEL = None
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ----------------- Schemas -----------------
class ChatMessage(BaseModel):
    role: str
    content: Any
    model_config = ConfigDict(extra="allow")  # tolerate tool_calls, name, etc.

class ChatRequest(BaseModel):
    model: Optional[str] = MODEL_ID
    messages: List[ChatMessage] = Field(..., min_length=1)
    temperature: Optional[float] = 0.0
    top_p: Optional[float] = 1.0
    top_k: Optional[int] = None
    max_tokens: Optional[int] = 160
    max_new_tokens: Optional[int] = None
    stream: Optional[bool] = False
    stop: Optional[Any] = None
    n: Optional[int] = 1

    # behavior toggles
    stage2: Optional[bool] = False
    postprocess: Optional[bool] = True
    stream_postprocess: Optional[bool] = False
    strip_think: Optional[bool] = True

    model_config = ConfigDict(extra="allow")

class CompletionRequest(BaseModel):
    model: Optional[str] = MODEL_ID
    prompt: Any = Field(..., description="str | List[str]")
    temperature: Optional[float] = 0.0
    top_p: Optional[float] = 1.0
    top_k: Optional[int] = None
    max_tokens: Optional[int] = 160
    stream: Optional[bool] = False
    stop: Optional[Any] = None
    n: Optional[int] = 1
    model_config = ConfigDict(extra="allow")

class EmbeddingsRequest(BaseModel):
    model: Optional[str] = MODEL_ID
    input: Any
    model_config = ConfigDict(extra="allow")

# ----------------- App -----------------
app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

# ----------------- Error handling -----------------
def _openai_err(status: int, message: str, err_type: str, code: Optional[str] = None):
    return JSONResponse(status_code=status, content={"error": {"message": message, "type": err_type, "param": None, "code": code or str(status)}}, media_type="application/json; charset=utf-8")

@app.exception_handler(RequestValidationError)
async def _vld_err(_: Request, exc: RequestValidationError):
    return _openai_err(400, f"Invalid request: {exc}", "invalid_request_error")

@app.exception_handler(StarletteHTTPException)
async def _http_err(_: Request, exc: StarletteHTTPException):
    if exc.status_code in (404, 405):
        return _openai_err(exc.status_code, exc.detail or ("Route not found" if exc.status_code==404 else "Method not allowed"), "invalid_request_error", str(exc.status_code))
    return _openai_err(exc.status_code, exc.detail or "HTTP error", "invalid_request_error")

@app.exception_handler(Exception)
async def _gen_err(_: Request, exc: Exception):
    return _openai_err(500, f"Server error: {exc}", "server_error", "500")

# ----------------- Auth -----------------
def _require_api_key(authorization: Optional[str] = Header(None)) -> None:
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        return
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing or invalid Authorization header")
    tok = authorization.split("Bearer ", 1)[1].strip()
    if tok != key:
        raise HTTPException(status_code=401, detail="Invalid API key")

# ----------------- Helpers -----------------

# ---- generation kwargs sanitizer ----
_ALLOWED_GEN_KEYS = None
def _get_allowed_gen_keys():
    global _ALLOWED_GEN_KEYS
    if _ALLOWED_GEN_KEYS is None:
        base = GenerationConfig().to_dict()
        if hasattr(MODEL, "generation_config") and MODEL.generation_config is not None:
            base.update(MODEL.generation_config.to_dict())
        _ALLOWED_GEN_KEYS = set(base.keys())
    return _ALLOWED_GEN_KEYS

def _sanitize_gen_kwargs(d: dict) -> dict:
    allowed = _get_allowed_gen_keys()
    passthrough = {"inputs", "input_ids", "attention_mask", "streamer"}
    return {k: v for k, v in d.items() if (k in allowed or k in passthrough)}

# ---- OOM safe generate ----
def _safe_generate(gen_fn, **gen_kwargs):
    try:
        return gen_fn(**_sanitize_gen_kwargs(gen_kwargs))
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        # Fallback: retry with settings that have a lower memory peak
        try:
            if hasattr(MODEL, "config"):
                setattr(MODEL.config, "attn_implementation", "eager")
            gen_kwargs["use_cache"] = False
            if "max_new_tokens" in gen_kwargs:
                gen_kwargs["max_new_tokens"] = max(32, int(gen_kwargs["max_new_tokens"]//2))
            return gen_fn(**_sanitize_gen_kwargs(gen_kwargs))
        except Exception:
            raise

def strip_think_blocks(text: str) -> str:
    """
    <think>...</think> 블록, "--- CODE ---" 같은 메타 마커 제거
    """
    if not text:
        return text
    # 1) <think>...</think> 전부 제거
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    # 2) 흔한 마커 제거
    text = text.replace("--- CODE ---", "")
    # 3) 양끝 공백 정리
    return text.strip()

def _flatten_message_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts = []
        for part in content:
            if isinstance(part, dict):
                if part.get("type") == "text" and "text" in part:
                    texts.append(str(part["text"]))
                elif "text" in part:
                    texts.append(str(part["text"]))
        return "\n".join(texts)
    if isinstance(content, dict):
        if content.get("type") == "text" and "text" in content:
            return str(content["text"])
        if "content" in content and isinstance(content["content"], str):
            return content["content"]
    return ""

def _last_user_text(req_msgs: List[ChatMessage]) -> str:
    for m in reversed(req_msgs):
        if (m.role or "").lower() == "user":
            return _flatten_message_content(m.content)
    return "\n\n".join(_flatten_message_content(m.content) for m in req_msgs)

def _to_hf_msgs(req_msgs: List[ChatMessage]) -> List[Dict[str, str]]:
    out = []
    for m in req_msgs:
        role = (m.role or "user").lower()
        if role not in {"system", "user", "assistant"}:
            role = "user"
        out.append({"role": role, "content": _flatten_message_content(m.content)})
    return out

DEFAULT_CHAT_SYSTEM = (
    "너는 한국어로 대화하는 도움봇이다. "
    "내부 사고과정(think/analysis/chain-of-thought)을 출력하지 말고, "
    "필요할 때만 간단한 코드 조각을 제시하라. 기본은 자연어로 짧게 답하라."
)

def _build_inputs_from_req(req: ChatRequest):
    if req.stage2:
        user_text = _last_user_text(req.messages)
        prompt = stage2_wrap(user_text)
        return TOK(prompt, return_tensors="pt", truncation=True, max_length=MAX_INPUT_LEN).to(DEVICE)
    
    msgs = _to_hf_msgs(req.messages)
    if not any((m["role"] == "system") for m in msgs):
        msgs = [{"role": "system", "content": DEFAULT_CHAT_SYSTEM}] + msgs
    return TOK.apply_chat_template(
        msgs, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    ).to(DEVICE)

def _apply_stops(text: str, stop) -> str:
    if not stop:
        return text
    stops = stop if isinstance(stop, list) else [stop]
    cut = len(text)
    for s in stops:
        if not s:
            continue
        i = text.find(s)
        if i != -1:
            cut = min(cut, i)
    return text[:cut]

def _gen_kwargs_from_req(max_new: int, temperature: float, top_p: float, top_k: Optional[int]):
    kwargs = dict(max_new_tokens=max_new, eos_token_id=TOK.eos_token_id, pad_token_id=TOK.pad_token_id, repetition_penalty=1.1, do_sample=temperature > 0.0)
    if temperature > 0.0:
        kwargs.update(temperature=float(temperature), top_p=float(top_p))
        if top_k is not None:
            kwargs.update(top_k=int(top_k))
    
    # do_sample=False면 샘플링 인자 제거
    if not kwargs.get("do_sample", False):
        for k in ("temperature", "top_p", "top_k"):
            kwargs.pop(k, None)
    return kwargs

# ----------------- Model load -----------------
def load_model(base_model: str, adapter_dir: Optional[str] = None) -> None:
    global TOK, MODEL, DEVICE
    TOK = AutoTokenizer.from_pretrained(base_model, use_fast=True, trust_remote_code=True)
    if TOK.pad_token is None:
        TOK.pad_token = TOK.eos_token

    if torch.cuda.is_available():
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16, bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4")
        base = AutoModelForCausalLM.from_pretrained(base_model, device_map="auto", quantization_config=bnb, low_cpu_mem_usage=True, trust_remote_code=True)
        DEVICE = next(base.parameters()).device
    else:
        base = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.float32, device_map={"":"cpu"}, trust_remote_code=True)
        DEVICE = torch.device("cpu")

    MODEL = PeftModel.from_pretrained(base, adapter_dir, local_files_only=True) if adapter_dir else base
    MODEL.eval()

# ----------------- Generation -----------------
def _generate_text_from_prompt(prompt: str, max_new: int, temperature: float, top_p: float, top_k: Optional[int]) -> str:
    inputs = TOK(prompt, return_tensors="pt", truncation=True, max_length=MAX_INPUT_LEN).to(DEVICE)
    gen_kwargs = dict(**inputs, **_gen_kwargs_from_req(max_new, temperature, top_p, top_k))
    with torch.inference_mode():
        out = _safe_generate(MODEL.generate, **gen_kwargs)
    new_tokens = out[0, inputs["input_ids"].shape[1]:]
    return TOK.decode(new_tokens, skip_special_tokens=True).strip()

def _sse_pack(obj: Dict[str, Any]) -> str:
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"

def _stream_chat_from_prompt(prompt: str, req: ChatRequest) -> Iterable[bytes]:
    max_new = int(req.max_new_tokens or req.max_tokens or 160)
    temp = float(req.temperature or 0.0)
    top_p = float(req.top_p or 1.0)
    top_k = int(req.top_k) if req.top_k is not None else None

    now = int(time.time())
    chunk_base = {"id": f"chatcmpl-{now}", "object": "chat.completion.chunk", "created": now, "model": req.model or MODEL_ID}

    inputs = TOK(prompt, return_tensors="pt", truncation=True, max_length=MAX_INPUT_LEN).to(DEVICE)
    streamer = TextIteratorStreamer(TOK, skip_prompt=True, skip_special_tokens=True)
    
    gen_kwargs = dict(**inputs, streamer=streamer, **_gen_kwargs_from_req(max_new, temp, top_p, top_k))
    gen_kwargs = _sanitize_gen_kwargs(gen_kwargs)

    thread = threading.Thread(target=MODEL.generate, kwargs=gen_kwargs)
    thread.start()

    yield _sse_pack({**chunk_base, "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}] }).encode("utf-8")

    try:
        drop_think = getattr(req, "strip_think", True)
        buffer = ""
        in_think = False

        for piece in streamer:
            if not piece:
                continue
            if not drop_think:
                yield _sse_pack({**chunk_base, "choices":[{"index":0,"delta":{"content":piece},"finish_reason":None}] }).encode("utf-8")
                continue

            buffer += piece
            if "<think>" in buffer.lower() and not in_think:
                in_think = True
                parts = re.split(r"(?i)<think>", buffer, maxsplit=1)
                head = parts[0]
                if head:
                    yield _sse_pack({**chunk_base, "choices":[{"index":0,"delta":{"content":head},"finish_reason":None}] }).encode("utf-8")
                buffer = parts[1] # Correctly assign the rest of the buffer

            if in_think:
                if "</think>" in buffer.lower():
                    parts = re.split(r"(?i)</think>", buffer, maxsplit=1)
                    tail = parts[1]
                    if tail:
                        yield _sse_pack({**chunk_base, "choices":[{"index":0,"delta":{"content":tail},"finish_reason":None}] }).encode("utf-8")
                    buffer = ""  # Reset buffer after processing the block
                    in_think = False
                else:
                    # Still inside the think block, keep buffering
                    continue
            else:
                # Not in a think block, yield the content
                if buffer:
                    yield _sse_pack({**chunk_base, "choices":[{"index":0,"delta":{"content":buffer},"finish_reason":None}] }).encode("utf-8")
                    buffer = ""

    except Exception as e:
        yield _sse_pack({**chunk_base, "choices": [{"index": 0, "delta": {}, "finish_reason": "error"}], "error": str(e)}).encode("utf-8")

    yield _sse_pack({**chunk_base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}).encode("utf-8")
    yield b"data: [DONE]\n\n"


# ----------------- Routes -----------------
@app.get("/")
def root():
    payload = {"ok": True, "model": MODEL_ID, "device": str(DEVICE)}
    return JSONResponse(content=payload, media_type="application/json; charset=utf-8")

@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    from fastapi.responses import Response
    return Response(status_code=204)

@app.get("/v1/models")
@app.get("/v1/models/")
@app.get("/models")
def list_models(authorization: Optional[str] = Header(None)) -> Dict[str, Any]:
    _require_api_key(authorization)
    payload = {"object": "list", "data": [{"id": MODEL_ID, "object": "model"}]}
    return JSONResponse(content=payload, media_type="application/json; charset=utf-8")

@app.post("/v1/chat/completions")
def chat_completions(req: ChatRequest, authorization: Optional[str] = Header(None)):
    _require_api_key(authorization)

    max_new = int(req.max_new_tokens or req.max_tokens or 160)
    temp = float(req.temperature or 0.0)
    top_p = float(req.top_p or 1.0)
    top_k = int(req.top_k) if req.top_k is not None else None

    if req.stage2:
        user_text = _last_user_text(req.messages)
        prompt = stage2_wrap(user_text)
    else:
        prompt = TOK.apply_chat_template(_to_hf_msgs(req.messages), tokenize=False, add_generation_prompt=True)

    if req.stream:
        if req.stream_postprocess:
            text = _generate_text_from_prompt(prompt, max_new, temp, top_p, top_k)
            text = _apply_stops(text, req.stop)
            if getattr(req, "strip_think", True):
                text = strip_think_blocks(text)
            result = sanitize_and_extract(text, artifacts_dir=os.path.join(os.getcwd(), "server_artifacts")) if getattr(req, "postprocess", True) else {"final_code": text}
            def _one_chunk():
                now = int(time.time())
                base = {"id": f"chatcmpl-{now}", "object": "chat.completion.chunk", "created": now, "model": req.model or MODEL_ID}
                yield _sse_pack({**base, "choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":None}]})
                yield _sse_pack({**base, "choices":[{"index":0,"delta":{"content":result["final_code"]},"finish_reason":None}]})
                yield _sse_pack({**base, "choices":[{"index":0,"delta":{},"finish_reason":"stop"}]})
                yield "data: [DONE]\n\n"
            return StreamingResponse(_one_chunk(), media_type="text/event-stream")
        else:
            return StreamingResponse(_stream_chat_from_prompt(prompt, req), media_type="text/event-stream; charset=utf-8")

    text = _generate_text_from_prompt(prompt, max_new, temp, top_p, top_k)
    text = _apply_stops(text, req.stop)
    
    if getattr(req, "strip_think", True):
        text = strip_think_blocks(text)

    if getattr(req, "postprocess", True):
        result = sanitize_and_extract(text, artifacts_dir=os.path.join(os.getcwd(), "server_artifacts"))
        final_text = result["final_code"]
    else:
        final_text = text

    now = int(time.time())
    prompt_tokens = len(TOK(prompt, return_tensors="pt", truncation=True, max_length=MAX_INPUT_LEN)["input_ids"][0])
    completion_tokens = len(TOK(final_text)["input_ids"])
    payload = {
        "id": f"chatcmpl-{now}",
        "object": "chat.completion",
        "created": now,
        "model": req.model or MODEL_ID,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": final_text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": int(prompt_tokens), "completion_tokens": int(completion_tokens), "total_tokens": int(prompt_tokens + completion_tokens)},
        "x_received": {k: getattr(req, k, None) for k in ["stage2", "postprocess", "stream", "strip_think"]},
    }
    return JSONResponse(content=payload, media_type="application/json; charset=utf-8")

@app.post("/v1/completions")
def completions(req: CompletionRequest, authorization: Optional[str] = Header(None)):
    _require_api_key(authorization)
    prompts: List[str] = [str(p) for p in (req.prompt if isinstance(req.prompt, list) else [req.prompt])]
    max_new = int(req.max_tokens or 160)
    temp = float(req.temperature or 0.0)
    top_p = float(req.top_p or 1.0)
    top_k = int(req.top_k) if req.top_k is not None else None

    choices = []
    for i, p in enumerate(prompts):
        text = _generate_text_from_prompt(p, max_new, temp, top_p, top_k)
        text = _apply_stops(text, req.stop)
        # Completions API is simpler, just strip think blocks
        text = strip_think_blocks(text)
        choices.append({"index": i, "text": text, "finish_reason": "stop"})

    now = int(time.time())
    payload = {"id": f"cmpl-{now}", "object": "text_completion", "created": now, "model": req.model or MODEL_ID, "choices": choices}
    return JSONResponse(content=payload, media_type="application/json; charset=utf-8")


@app.post("/debug/echo")
def echo(req: ChatRequest):
    """Debug endpoint: return the flattened last user text for quick verification."""
    payload = {"received": _last_user_text(req.messages)}
    return JSONResponse(content=payload, media_type="application/json; charset=utf-8")

@app.post("/v1/embeddings")
def embeddings(req: EmbeddingsRequest, authorization: Optional[str] = Header(None)):
    _require_api_key(authorization)
    inputs: List[str] = [str(x) for x in (req.input if isinstance(req.input, list) else [req.input])]
    data = []
    for idx, text in enumerate(inputs):
        with torch.inference_mode():
            encoded = TOK(text, return_tensors="pt", padding=True, truncation=True, max_length=MAX_INPUT_LEN).to(DEVICE)
            out = MODEL(**encoded, output_hidden_states=True, use_cache=False)
            last = out.hidden_states[-1]
            mask = encoded["attention_mask"].unsqueeze(-1).to(last.dtype)
            pooled = (last * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            vec = pooled[0].float().cpu().tolist()
        data.append({"object": "embedding", "index": idx, "embedding": vec})
    payload = {"object": "list", "data": data, "model": req.model or MODEL_ID}
    return JSONResponse(content=payload, media_type="application/json; charset=utf-8")

# ----------------- Entrypoint -----------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default=DEFAULT_BASE)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    load_model(args.base, args.adapter)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")

if __name__ == "__main__":
    main()
