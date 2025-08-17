"""
Code post-processing utilities for Stage2-style code generation.

Exports:
- stage2_wrap(user_prompt): Stage2 프롬프트 래핑
- ensure_python_sane(text): 규칙 파이프라인으로 코드 보정
- extract_imports_plus_first_def(text): 상단 import + 첫 def만 유지
- sanitize_and_extract(raw_text, artifacts_dir=None, user_text_for_fallback=None):
    raw/fixed/final_code 및 아티팩트 저장
"""

from __future__ import annotations
import os, re, json
from datetime import datetime
from typing import Callable, List, Optional, Dict

# -------- Stage2 프롬프트 래핑 --------
def stage2_wrap(user_prompt: str) -> str:
    return f"### 문제\n{user_prompt}\n\n### 정답 코드\n"

# -------- 규칙 정의 (각 규칙: str -> str) --------
FENCE_RE = re.compile(r"```(?:python)?\s*(.+?)```", re.DOTALL | re.IGNORECASE)
IMPORT_RE = re.compile(r"(?m)^(?:from\s+\S+\s+import\s+.+|import\s+\S+)\s*$")

def _strip_md_fences(s: str) -> str:
    m = FENCE_RE.search(s or "")
    return (m.group(1) if m else (s or "")).strip()

def _drop_inline_codeblock_markers(s: str) -> str:
    return (s or "").replace("```python", "").replace("```", "").strip()

def _repair_joined_imports(s: str) -> str:
    # return 뒤에 import가 붙거나, )def가 붙는 경우 보정
    s = re.sub(r"(?m)(return[^\n]*)(\s*import\s+[^\n]+)", r"\1\n# moved import ignored: \2", s)
    s = re.sub(r"\)(\s*)def\s", r")\n\ndef ", s)
    return s

def _ensure_raw_string_closed(s: str) -> str:
    # r'...' 또는 r"..." 이 줄바꿈으로 열리고 닫히지 않은 경우 보정(보수적)
    s = re.sub(r"r'([^'\n]*)\n", r"r'\1'\n", s)
    s = re.sub(r'r"([^"\n]*)\n', r'r"\1"\n', s)
    return s

def _remove_print_assert(s: str) -> str:
    s = re.sub(r"(?m)^\s*print\(.*?\)\s*$", "", s)
    s = re.sub(r"(?m)^\s*assert\s+.*?$", "", s)
    return s

def _inject_common_imports_if_used(s: str) -> str:
    # re/datetime 사용 시 자동 import 주입
    head, body = [], s
    m = re.match(r"(?s)^(\s*(?:from\s+\S+\s+import\s+.+|import\s+\S+)\s*\n)+", s)
    if m:
        head = [ln for ln in m.group(0).splitlines() if ln.strip()]
        body = s[len(m.group(0)):]
    needed = []
    if re.search(r"\bre\.", s):
        needed.append("import re")
    if re.search(r"\bdatetime\.", s):
        needed.append("from datetime import datetime")
    for n in needed:
        if not any(n == h.strip() for h in head):
            head.append(n)
    return ("\n".join(head) + ("\n\n" if head else "")) + body.lstrip()

def _keep_only_imports_and_first_def(s: str) -> str:
    """
    상단 import 전부 + '첫 번째 def 블록'만 남긴다.
    def 라인의 들여쓰기를 기준으로, 다음에 등장하는 '동일 이하 들여쓰기의 비공백 라인'
    (즉, 다음 최상위 블록) 직전까지만 함수 본문으로 취급한다.
    """
    # (1) 파일 어디에 있든 import 구문 모두 수집
    imports = IMPORT_RE.findall(s)

    lines = s.splitlines()
    n = len(lines)

    # (2) 첫 def 라인 찾기
    start = None
    base_indent = 0
    for i, ln in enumerate(lines):
        if re.match(r"^\s*def\s+\w+\s*\(.*\)\s*:\s*$", ln):
            start = i
            base_indent = len(ln) - len(ln.lstrip(" "))
            break

    if start is None:
        # def가 없으면 import만 반환
        return ("\n".join(imports) + ("\n" if imports else "")).rstrip()

    # (3) 함수 끝 경계 찾기: 다음에 등장하는 '같거나 더 작은 들여쓰기의 비공백 라인'
    end = n
    for j in range(start + 1, n):
        ln = lines[j]
        if not ln.strip():
            continue  # 빈 줄은 무시
        indent = len(ln) - len(ln.lstrip(" "))
        if indent <= base_indent:
            # 다음 최상위 블록 시작(예: try:, if __name__ == '__main__':, import 등)
            end = j
            break

    kept = "\n".join(imports) + ("\n\n" if imports else "")
    kept += "\n".join(lines[start:end]).rstrip() + "\n"
    return kept


def _ensure_nonempty_min_template(s: str) -> str:
    if s.strip():
        return s
    return "def solution():\n    \"\"\"Fallback empty solution to avoid empty output\"\"\"\n    pass\n"

# -------- 공개 파이프라인 --------
RULES_PIPELINE: List[Callable[[str], str]] = [
    _strip_md_fences,
    _drop_inline_codeblock_markers,
    _repair_joined_imports,
    _ensure_raw_string_closed,
    _remove_print_assert,
    _inject_common_imports_if_used,
    _keep_only_imports_and_first_def,
    _ensure_nonempty_min_template,
]

def ensure_python_sane(text: str, rules: Optional[List[Callable[[str], str]]] = None) -> str:
    s = text or ""
    for fn in (rules or RULES_PIPELINE):
        try:
            s = fn(s)
        except Exception:
            # 개별 규칙 실패는 무시하고 계속
            continue
    return s.strip() + ("" if s.endswith("\n") else "\n")

def extract_imports_plus_first_def(text: str) -> str:
    return _keep_only_imports_and_first_def(_strip_md_fences(text or ""))

def _date_task_fallback(user_text: str) -> Optional[str]:
    if re.search(r"\b\d{4}-\d{2}-\d{2}\b", user_text or ""):
        return (
            "from datetime import datetime\n\n"
            "def format_due_date(date_str: str) -> str:\n"
            "    dt = datetime.strptime(date_str, '%Y-%m-%d')\n"
            "    return dt.date().isoformat()\n"
        )
    return None

def sanitize_and_extract(raw_text: str, artifacts_dir: Optional[str] = None, user_text_for_fallback: Optional[str] = None) -> Dict[str, str]:
    """
    Args:
      raw_text: 모델 원문 출력
      artifacts_dir: 저장 디렉터리(없으면 저장 안 함)
      user_text_for_fallback: 사용자 프롬프트(날짜 과제 fallback 트리거용)
    Returns:
      dict(raw, fixed, final_code, artifacts_dir?)
    """
    raw = (raw_text or "").strip()
    fixed = ensure_python_sane(raw)

    fb = _date_task_fallback(user_text_for_fallback or raw)
    final_code = fb if (fb and not fixed.strip()) else (fixed or fb or _ensure_nonempty_min_template(""))

    out: Dict[str, str] = {"raw": raw, "fixed": fixed, "final_code": final_code}

    if artifacts_dir:
        os.makedirs(artifacts_dir, exist_ok=True)
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        run_dir = os.path.join(artifacts_dir, run_id)
        os.makedirs(run_dir, exist_ok=True)
        with open(os.path.join(run_dir, "raw.txt"), "w", encoding="utf-8") as f: f.write(raw)
        with open(os.path.join(run_dir, "fixed.py"), "w", encoding="utf-8") as f: f.write(fixed)
        with open(os.path.join(run_dir, "final.py"), "w", encoding="utf-8") as f: f.write(final_code)
        with open(os.path.join(run_dir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump({"ts": run_id}, f, ensure_ascii=False, indent=2)
        out["artifacts_dir"] = run_dir

    return out

