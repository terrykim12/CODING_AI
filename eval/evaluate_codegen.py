# C:\Ai\coding_Ai\eval\evaluate_codegen.py
# QLoRA(Qwen3-8B, 4bit) 코드 SFT 미니 평가 스크립트 (Windows 친화, 재현성/아티팩트/출처 기록)
# - 케이스별 prompt 생성 → infer.py 호출(그리디) → solution.py/test_solution.py 생성 → pytest 실행
# - artifacts/: 각 케이스 폴더에 prompt/raw_completion/solution/test/pytest_log 저장
# - LOCK 파일이 있으면 재생성 스킵(고정). solution.py만 있으면 'manual'(수동 고정)로 간주
# - --regenerate 1 : 기존 solution.py/LOCK를 무시하고 항상 새로 생성(순수 추론 점수)
# - summary.json : overall + by_source(generated/locked/manual) 지표 동시 기록

import json
import subprocess
import sys
import time
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

# ==== 기본 경로/설정 ====
ROOT = Path(r"C:\Ai\coding_Ai")
INFER_PY = ROOT / "infer.py"
DEFAULT_ADAPTER = ROOT / r"out\qwen3_8b_qlora_full"
EVAL_DIR = ROOT / "eval"
ARTIFACTS_DIR = EVAL_DIR / "artifacts"
SUMMARY_JSON = EVAL_DIR / "summary.json"

TIMEOUT_SEC = 60  # 케이스당 infer + pytest 타임아웃(초)
TEMPERATURE = 0.0
MAX_NEW_TOKENS = 220
TEMPLATE = "stage2"  # 학습 포맷 유지
STOP_TOKENS = ["\n\nHuman:", "\n\nAssistant:", "\n### 문제", "\n### 정답", "\n\nQ:", "\n\nA:"]

# ==== 케이스 정의 ====
# - prompt: 모델에 줄 지시문(함수만 출력)
# - test: pytest 스위트(간단 단언)
CASES: Dict[str, Dict[str, str]] = {
    "add_nonneg": {
        "prompt": "Python 함수 add(a, b): a<0 또는 b<0이면 ValueError('a and b must be non-negative')를 raise, 아니면 a+b를 반환. 테스트/print/설명 없이 함수만 출력.",
        "test": """import pytest
from solution import add

def test_case():
    with pytest.raises(ValueError):
        add(-1, 2)
    assert add(0, 0) == 0
    assert add(3, 5) == 8
"""
    },
    "is_prime": {
        "prompt": "정수 n의 소수 여부를 판정하는 is_prime(n: int) -> bool 함수를 작성하라. 0,1,음수는 False. 테스트/설명 없이 함수만.",
        "test": """from solution import is_prime

def test_case():
    assert not is_prime(0)
    assert not is_prime(1)
    assert is_prime(2)
    assert is_prime(13)
    assert not is_prime(25)
"""
    },
    "reverse_str": {
        "prompt": "문자열을 뒤집는 reverse_str(s: str) -> str 함수를 작성하라. 테스트나 print 없이 함수만.",
        "test": """from solution import reverse_str

def test_case():
    assert reverse_str("") == ""
    assert reverse_str("abc") == "cba"
    assert reverse_str("가나다") == "다나가"
"""
    },
    "fibonacci_list": {
        "prompt": "피보나치 수열 리스트를 반환하는 fibonacci(n: int) 함수를 작성하라. n<=0이면 [], n==1이면 [0]. 테스트/print 없이 함수만.",
        "test": """from solution import fibonacci

def test_case():
    assert fibonacci(0) == []
    assert fibonacci(1) == [0]
    assert fibonacci(5) == [0,1,1,2,3]
"""
    },
    "safe_parse_int": {
        "prompt": "문자열 s를 정수로 파싱하는 safe_parse_int(s, default=None) 함수를 작성하라. 앞뒤 공백 trim, 실패 시 default 반환. 테스트/print 없이 함수만.",
        "test": """from solution import safe_parse_int

def test_case():
    assert safe_parse_int(" 42 ") == 42
    assert safe_parse_int("x", default=None) is None
    assert safe_parse_int("x", default=0) == 0
"""
    },
    # ✅ pytest가 함수 이름을 'test_date'로 오인 수집하지 않도록 안전한 이름으로 유도 + 폴백 import
    "regex_date_basic": {
    "prompt": "YYYY-MM-DD 날짜 유효성 검사 test_date(s: str) -> bool 함수를 작성하라. 정규식으로 기본 형식 검증 후 datetime.date(...)로 실제 유효 날짜인지 확인. import re, datetime 포함. 테스트/print 없이 함수만 출력.",
    "test": """import solution as S

def test_case():
    assert S.test_date('2020-10-10')
    assert not S.test_date('2020-02-31')
    assert not S.test_date('20a0-05-06')
"""
    },
    "unique_keep_order": {
        "prompt": "리스트에서 중복을 제거하되 최초 등장 순서를 유지하는 unique_keep_order(seq) 함수를 작성하라. 테스트/print 없이 함수만.",
        "test": """from solution import unique_keep_order

def test_case():
    assert unique_keep_order([1,1,2,3,2]) == [1,2,3]
    assert unique_keep_order([]) == []
    assert unique_keep_order(['a','a','b']) == ['a','b']
"""
    },
    "gcd_basic": {
        "prompt": "두 정수의 최대공약수를 반환하는 gcd(a: int, b: int) -> int 함수를 유클리드 호제법으로 구현하라. 테스트/print 없이 함수만.",
        "test": """from solution import gcd

def test_case():
    assert gcd(12, 18) == 6
    assert gcd(7, 5) == 1
    assert gcd(0, 5) == 5
"""
    }    ,
    "factorial_iter": {
        "prompt": "양의 정수 n의 팩토리얼을 반복문으로 계산하는 factorial(n:int)->int. n<0이면 ValueError. 테스트/print 없이 함수만.",
        "test": """import pytest; from solution import factorial
def test_case():
    with pytest.raises(ValueError): factorial(-1)
    assert factorial(0)==1
    assert factorial(5)==120
"""
    },
    "two_sum": {
        "prompt": "정수 리스트 nums와 타깃 t가 주어질 때 합이 t인 서로 다른 두 원소의 인덱스를 반환(two_sum(nums,t))->tuple. 없으면 None. 정답 여러개면 임의. 테스트/print 없이 함수만.",
        "test": """from solution import two_sum
def test_case():
    assert set(two_sum([2,7,11,15],9))=={0,1}
    assert two_sum([3,2,4],6) in [(1,2),(2,1)]
    assert two_sum([1,2,3],7) is None
"""
    },
    "balanced_parentheses": {
        "prompt": "괄호 문자열이 올바른지 판정하는 is_valid(s)->bool. (), {}, [] 지원. 테스트/print 없이 함수만.",
        "test": """from solution import is_valid
def test_case():
    assert is_valid(\"()[]{}\")
    assert is_valid(\"{[()()]}\")
    assert not is_valid(\"(]\")
    assert not is_valid(\"([)]\")
"""
    },
    "binary_search": {
        "prompt": "오름차순 정렬된 리스트 a에서 값 x의 인덱스를 이진탐색으로 찾는 binary_search(a,x)->int. 없으면 -1. 테스트/print 없이 함수만.",
        "test": """from solution import binary_search
def test_case():
    a=[1,3,5,7,9]
    assert binary_search(a,1)==0
    assert binary_search(a,9)==4
    assert binary_search(a,4)==-1
"""
    },
    "merge_sorted_lists": {
        "prompt": "정렬된 두 리스트 a,b를 병합해 정렬된 새 리스트로 반환하는 merge_sorted(a,b). 테스트/print 없이 함수만.",
        "test": """from solution import merge_sorted
def test_case():
    assert merge_sorted([1,3,5],[2,4,6])==[1,2,3,4,5,6]
    assert merge_sorted([],[])==[]
    assert merge_sorted([1,2],[3])==[1,2,3]
"""
    },
    "top_k_frequent": {
        "prompt": "리스트 nums에서 가장 자주 등장한 원소 k개를 빈도 내림차순으로 반환(top_k(nums,k)). 동점은 값 오름차순. 테스트/print 없이 함수만.",
        "test": """from solution import top_k
def test_case():
    assert top_k([1,1,2,2,2,3],2)==[2,1]
    assert top_k([4,4,4,5,5,6],1)==[4]
"""
    },
    "regex_ipv4_basic": {
        "prompt": "IPv4 주소 기본 검증 test_ipv4(s)->bool. 정규식으로 0-255 마침표 4옥텟. 테스트/print 없이 함수만. import re 허용.",
        "test": """from solution import test_ipv4
def test_case():
    assert test_ipv4('192.168.0.1')
    assert not test_ipv4('256.0.0.1')
    assert not test_ipv4('1.2.3')
"""
    },
    "normalize_path": {
        "prompt": "경로 문자열에서 '.', '..'을 정규화하는 normalize_path(p:str)->str. 구분자는 '/'. 루트 시작('/') 유지. 테스트/print 없이 함수만.",
        "test": """from solution import normalize_path
def test_case():
    assert normalize_path('/a/./b/../../c/')=='/c'
    assert normalize_path('/../')=='/'
    assert normalize_path('/home//foo/')=='/home/foo'
"""
    },
    "anagrams": {
        "prompt": "두 문자열이 애너그램인지 판정하는 is_anagram(a,b)->bool. 공백/대소문자 무시. 테스트/print 없이 함수만.",
        "test": """from solution import is_anagram
def test_case():
    assert is_anagram('Listen','Silent')
    assert is_anagram('Dormitory','Dirty room')
    assert not is_anagram('Hello','Olelhh')
"""
    },
    "count_words": {
        "prompt": "문자열 s에서 단어 빈도 dict를 반환(count_words)->dict. 알파벳/숫자 연속을 단어로 간주, 대소문자 무시. 테스트/print 없이 함수만.",
        "test": """from solution import count_words
def test_case():
    d=count_words('Hello, hello world! hello2')
    assert d['hello']==2 and d['world']==1 and d['hello2']==1
"""
    }

}

# 각 케이스의 '기대 함수 시그니처' (생성 실패 시 스텁 이름 용)
EXPECTED_FUNC_DEF = {
    "add_nonneg": "def add(a, b):\n    raise NotImplementedError('no function generated')\n",
    "is_prime": "def is_prime(n: int) -> bool:\n    raise NotImplementedError('no function generated')\n",
    "reverse_str": "def reverse_str(s: str) -> str:\n    raise NotImplementedError('no function generated')\n",
    "fibonacci_list": "def fibonacci(n: int):\n    raise NotImplementedError('no function generated')\n",
    "safe_parse_int": "def safe_parse_int(s, default=None):\n    raise NotImplementedError('no function generated')\n",
    "regex_date_basic": "def test_date(s: str) -> bool:\n    raise NotImplementedError('no function generated')\n",
    "unique_keep_order": "def unique_keep_order(seq):\n    raise NotImplementedError('no function generated')\n",
    "gcd_basic": "def gcd(a: int, b: int) -> int:\n    raise NotImplementedError('no function generated')\n",
}

# ==== 유틸 ====
def run_pytest(tmpdir: Path, timeout: int = 20) -> Tuple[str, bool, str]:
    """
    tmpdir: solution.py / test_solution.py 가 들어있는 폴더(Path)
    timeout: 테스트 타임아웃(초)
    return: (status: 'pass'|'fail', is_error: bool, log: str)
    """
    cmd = [sys.executable, "-m", "pytest", "-q"]
    try:
        res = subprocess.run(
            cmd,
            cwd=str(tmpdir),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
        )
        out = res.stdout
        rc = res.returncode
        status = "pass" if rc == 0 else "fail"
        # pytest의 수집/런타임 에러는 보통 rc==2 이거나 출력에 ERROR 문자열이 포함됨
        is_error = (rc == 2) or ("ERROR" in out)
        return status, is_error, out
    except subprocess.TimeoutExpired as e:
        log = (e.stdout or "") + "\n[timeout]"
        return "fail", True, log

def ensure_dirs(dirpath: Path):
    dirpath.mkdir(parents=True, exist_ok=True)

def detect_source(case_dir: Path, regenerate: bool, respect_locks: bool) -> str:
    """
    반환값: "generated" | "locked" | "manual"
    규칙:
      - LOCK이 있으면 최우선: 항상 "locked"
      - regenerate==1이면 (LOCK 없을 때만) "generated"
      - 그 밖에는 solution.py가 있으면 "manual", 없으면 "generated"
    """
    lock = (case_dir / "LOCK").exists()
    sol  = (case_dir / "solution.py").exists()
    if respect_locks and lock:
        return "locked"
    if regenerate:
        return "generated"
    if sol:
        return "manual"
    return "generated"

def call_infer(infer_py: Path, adapter: Path, prompt: str, timeout_sec: int) -> Tuple[str, str]:
    """infer.py 호출 → (stdout, stderr) 반환. --only_code=1 로 함수만 기대."""
    cmd = [
        sys.executable, str(infer_py),
        "--template", TEMPLATE,
        "--adapter", str(adapter),
        "--prompt", prompt,
        "--temperature", str(TEMPERATURE),
        "--max_new_tokens", str(MAX_NEW_TOKENS),
        "--only_code", "1",
        "--strict_def", "0",
    ]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
        return (r.stdout.strip(), (r.stderr or "").strip())
    except subprocess.TimeoutExpired:
        return ("", "[timeout] infer.py exceeded TIMEOUT_SEC")

def write_artifacts(case_dir: Path, prompt: str, completion: str, code: str, tests: str, pytest_log: str):
    (case_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
    (case_dir / "raw_completion.txt").write_text(completion, encoding="utf-8")
    (case_dir / "solution.py").write_text(code, encoding="utf-8")
    (case_dir / "test_solution.py").write_text(tests, encoding="utf-8")
    (case_dir / "pytest_log.txt").write_text(pytest_log, encoding="utf-8")

def run_pytest_in_tmp(code: str, tests: str, timeout_sec: int = TIMEOUT_SEC) -> Tuple[str, bool, str]:
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        (td_path / "solution.py").write_text(code, encoding="utf-8")
        (td_path / "test_solution.py").write_text(tests, encoding="utf-8")
        return run_pytest(td_path, timeout=timeout_sec)

def pick_stub(case_id: str) -> str:
    return EXPECTED_FUNC_DEF.get(
        case_id,
        "def solution(*args, **kwargs):\n    raise NotImplementedError('no function generated')\n"
    )

# ==== 메인 ====
def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=str(DEFAULT_ADAPTER), help="LoRA adapter dir")
    ap.add_argument("--infer_py", default=str(INFER_PY), help="Path to infer.py")
    ap.add_argument("--cases", nargs="*", default=list(CASES.keys()), help="subset of case ids")
    ap.add_argument("--regenerate", type=int, default=0, help="1: 항상 새로 생성(LOCK/수동 무시)")
    ap.add_argument("--respect_locks", type=int, default=1, help="1: LOCK 있으면 생성 스킵(고정)")
    ap.add_argument("--artifacts", default=str(ARTIFACTS_DIR), help="artifacts dir")
    ap.add_argument("--timeout", type=int, default=None)  # ← 핵심 수정
    args = ap.parse_args()

    artifacts_dir = Path(args.artifacts or ARTIFACTS_DIR)
    timeout_sec = int(args.timeout) if args.timeout is not None else TIMEOUT_SEC
    ensure_dirs(artifacts_dir)

    adapter = Path(args.adapter)
    infer_py = Path(args.infer_py)

    rows: List[Dict] = []
    t0 = time.time()

    for case_id in args.cases:
        spec = CASES[case_id]
        prompt = spec["prompt"]
        tests = spec["test"]
        case_dir = artifacts_dir / case_id
        case_dir.mkdir(parents=True, exist_ok=True)

        source = detect_source(case_dir, regenerate=bool(args.regenerate), respect_locks=bool(args.respect_locks))

        if source == "generated":
            completion, stderr = call_infer(infer_py, adapter, prompt)
            code = (completion or "").strip()
            if not code or "```" in code:
                code = pick_stub(case_id)
        else:
            p = case_dir / "solution.py"
            code = p.read_text(encoding="utf-8") if p.exists() else pick_stub(case_id)
            completion = code

        status, is_error, log_text = run_pytest_in_tmp(code, tests, timeout_sec)
        write_artifacts(case_dir, prompt, completion, code, tests, log_text)

        rows.append({
            "id": case_id,
            "status": status,
            "is_error": is_error,
            "source": source,
        })

    duration_sec = round(time.time() - t0, 2)

    def _rate_pass(rws):
        return (sum(1 for r in rws if r["status"] == "pass") / len(rws)) if rws else 0.0
    def _rate_err(rws):
        return (sum(1 for r in rws if r["is_error"]) / len(rws)) if rws else 0.0

    overall_pass = _rate_pass(rows)
    overall_err = _rate_err(rows)
    gen_rows = [r for r in rows if r.get("source") == "generated"]
    lock_rows = [r for r in rows if r.get("source") == "locked"]
    man_rows  = [r for r in rows if r.get("source") == "manual"]

    summary = {
        "total": len(rows),
        "pass_at_1": overall_pass,
        "error_rate": overall_err,
        "duration_sec": duration_sec,
        "by_source": {
            "counts": {
                "generated": len(gen_rows),
                "locked": len(lock_rows),
                "manual": len(man_rows),
            },
            "generated": {"pass_at_1": _rate_pass(gen_rows), "error_rate": _rate_err(gen_rows)},
            "locked":    {"pass_at_1": _rate_pass(lock_rows), "error_rate": _rate_err(lock_rows)},
            "manual":    {"pass_at_1": _rate_pass(man_rows),  "error_rate": _rate_err(man_rows)},
        },
        "rows": rows,
    }

    SUMMARY_JSON.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"total={summary['total']:d}  pass@1={summary['pass_at_1']:.3f}  error_rate={summary['error_rate']:.3f}  duration={duration_sec:.1f}s")
    print(f"by_source: generated={summary['by_source']['counts']['generated']} (pass@1={summary['by_source']['generated']['pass_at_1']:.3f})  "
          f"locked={summary['by_source']['counts']['locked']} (pass@1={summary['by_source']['locked']['pass_at_1']:.3f})  "
          f"manual={summary['by_source']['counts']['manual']} (pass@1={summary['by_source']['manual']['pass_at_1']:.3f})")
    print(f"summary -> {SUMMARY_JSON}")
    print(f"artifacts -> {artifacts_dir}")


if __name__ == "__main__":
    main()





