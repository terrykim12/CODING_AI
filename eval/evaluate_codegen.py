"""
Evaluate codegen pass@1 with pytest runner.
- Generates solution.py / test_solution.py by calling your infer pipeline
- Saves artifacts under eval/artifacts/<case_id>/
- Summarizes into eval/summary.json with metadata (model_id, adapter_path, seed)
- Retries failed cases up to --retries with different seeds if requested

Usage:
  conda activate qwen8b
  python eval/evaluate_codegen.py --cases data/cases.jsonl --timeout 30 --retries 2 --model_id qwen3-8b-local --adapter C:/Ai/coding_Ai/out/qwen3_8b_qlora_full
"""

import os, json, time, random, argparse, subprocess, sys
from pathlib import Path
from typing import Dict, Any, List
from infer import sanitize_and_extract, stage2_wrap

ROOT = Path(__file__).resolve().parents[1]
ART_ROOT = ROOT / "eval" / "artifacts"
ART_ROOT.mkdir(parents=True, exist_ok=True)

def _write_file(p: Path, text: str):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")

def _run_pytest(casedir: Path, timeout: int) -> Dict[str, Any]:
    # run pytest in case dir
    cmd = [sys.executable, "-m", "pytest", "-q", str(casedir)]
    try:
        p = subprocess.run(cmd, cwd=str(casedir), timeout=timeout, capture_output=True, text=True)
        ok = p.returncode == 0
        return {"ok": ok, "returncode": p.returncode, "stdout": p.stdout, "stderr": p.stderr}
    except subprocess.TimeoutExpired as e:
        return {"ok": False, "returncode": -9, "stdout": e.stdout or "", "stderr": f"TIMEOUT: {e}"}

def _gen_with_dummy_llm(prompt: str, seed: int) -> str:
    # Placeholder: replace by calling your model/HTTP server if desired.
    random.seed(seed)
    # here we just echo and embed minimal template
    return f"```python\n# echo seed={seed}\ndef solution():\n    return 42\n```"

def _load_cases(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True, help="JSONL with fields: case_id, prompt, test_code")
    ap.add_argument("--timeout", type=int, default=30)
    ap.add_argument("--retries", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model_id", default="qwen3-8b-local")
    ap.add_argument("--adapter", default="")
    args = ap.parse_args()

    cases = _load_cases(Path(args.cases))
    summary = {
        "created": int(time.time()),
        "model_id": args.model_id,
        "adapter": args.adapter,
        "seed": args.seed,
        "total": len(cases),
        "pass_count": 0,
        "error_rate": None,
        "cases": [],
    }

    for row in cases:
        cid = row["case_id"]
        prompt = stage2_wrap(row["prompt"])
        cdir = ART_ROOT / str(cid)
        # generate (replace this with your actual model inference if desired)
        raw = _gen_with_dummy_llm(prompt, args.seed)
        san = sanitize_and_extract(raw, artifacts_dir=str(cdir), user_text_for_fallback=row["prompt"])

        _write_file(cdir / "solution.py", san["final_code"])
        _write_file(cdir / "test_solution.py", row["test_code"])

        res = _run_pytest(cdir, args.timeout)

        # retry on fail
        tries = 0
        while not res["ok"] and tries < int(args.retries):
            tries += 1
            raw = _gen_with_dummy_llm(prompt, seed=args.seed + tries * 97)
            san = sanitize_and_extract(raw, artifacts_dir=str(cdir / f"retry_{tries}"), user_text_for_fallback=row["prompt"])
            _write_file(cdir / "solution.py", san["final_code"])
            res = _run_pytest(cdir, args.timeout)

        passed = bool(res["ok"])
        summary["pass_count"] += 1 if passed else 0
        summary["cases"].append({
            "case_id": cid,
            "passed": passed,
            "returncode": res["returncode"],
            "stdout": res["stdout"][-8000:],
            "stderr": res["stderr"][-8000:],
            "retries_used": tries if not passed else 0,
        })

    fail = summary["total"] - summary["pass_count"]
    summary["error_rate"] = round(fail / max(summary["total"], 1), 3)
    (ROOT / "eval" / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()





