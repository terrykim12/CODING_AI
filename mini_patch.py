# mini_patch.py — 간단 파일 패처
import sys, re
from pathlib import Path

def patch(path, pattern, repl):
    p = Path(path)
    s = p.read_text(encoding="utf-8")
    n, out = 0, re.subn(pattern, repl, s, flags=re.S)
    s2, n = out
    if n:
        p.write_text(s2, encoding="utf-8")
    print(f"[{path}] replaced: {n}")

if __name__ == "__main__":
    # 예시: STOP_TOKENS를 빈 리스트로
    # patch(r"C:\Ai\coding_Ai\eval\evaluate_codegen.py", r"STOP_TOKENS\s*=\s*\[.*?\]", "STOP_TOKENS=[]")
    if len(sys.argv) < 4:
        print("usage: python mini_patch.py <file> <regex> <replacement>")
        sys.exit(1)
    patch(sys.argv[1], sys.argv[2], sys.argv[3])
