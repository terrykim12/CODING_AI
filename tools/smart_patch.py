# -*- coding: utf-8 -*-
"""
smart_patch.py
- 주어진 Python 코드 블록(수정본)을 기준으로, 프로젝트에서 대응되는 기존 블록을 찾아 치환
- 전략:
  1) 수정본의 첫 def/class 시그니처를 추출(이름, 파라미터)
  2) 프로젝트 내 .py 파일에서 동일 시그니처 검색 → 들여쓰기 기반으로 블록 범위 파악
  3) 없으면 유사도(SequenceMatcher)로 가장 비슷한 블록 후보 선택
  4) 백업 생성 후 안전 치환(드라이런 지원)
사용법:
  python smart_patch.py --root C:\path\to\repo --snippet C:\path\to\new_code.py --dry-run
  python smart_patch.py --root . --snippet fixed_func.py
"""
from __future__ import annotations
import os, re, argparse, shutil
from difflib import SequenceMatcher

DEF_RE = re.compile(r'^\s*(def|class)\s+([A-Za-z_]\w*)\s*(\([^)]*\))?\s*:\s*$', re.M)

def read(path:str)->str:
    # UTF-8 BOM도 자동 제거
    with open(path, 'r', encoding='utf-8-sig') as f:
        return f.read()

def write(path:str, text:str)->None:
    with open(path,'w',encoding='utf-8',newline='\n') as f: f.write(text)

def find_first_sig(code:str):
    m = DEF_RE.search(code)
    if not m: return None
    kind, name, params = m.group(1), m.group(2), m.group(3) or ""
    start_line = code[:m.start()].count("\n")
    base_indent = len(m.group(0)) - len(m.group(0).lstrip(" "))
    return {"kind":kind,"name":name,"params":params,"line":start_line,"indent":base_indent}

def extract_block(code:str, start_line:int)->tuple[int,int]:
    lines = code.splitlines()
    n = len(lines)
    # 시작 라인의 들여쓰기
    base_indent = len(lines[start_line]) - len(lines[start_line].lstrip(" "))
    end = n
    for i in range(start_line+1, n):
        ln = lines[i]
        if ln.strip()=="":
            continue
        indent = len(ln) - len(ln.lstrip(" "))
        if indent <= base_indent:
            end = i
            break
    return start_line, end

def normalized(s:str)->str:
    # 공백/주석 제거(완전하지 않아도 충분)
    no_comment = re.sub(r'#.*', '', s)
    return "\n".join(ln.rstrip() for ln in no_comment.splitlines() if ln.strip())

def best_match_block(target_code:str, candidate_code:str)->tuple[tuple[int,int], float]:
    # 후보 파일에서 def/class 블록 단위로 순회하며 유사도 최고를 선택
    best = ((0,0), -1.0)
    tnorm = normalized(target_code)
    target_lines = target_code.splitlines()
    # 후보에서 모든 def/class 라인 탐색
    for m in DEF_RE.finditer(candidate_code):
        start_line = candidate_code[:m.start()].count("\n")
        s,e = extract_block(candidate_code, start_line)
        block = "\n".join(candidate_code.splitlines()[s:e])
        sim = SequenceMatcher(None, normalized(block), tnorm).ratio()
        if sim > best[1]:
            best = ((s,e), sim)
    return best

def replace_slice(text:str, s:int, e:int, new_block:str)->str:
    lines = text.splitlines()
    return "\n".join(lines[:s] + new_block.splitlines() + lines[e:]) + ("\n" if text.endswith("\n") else "")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="프로젝트 루트")
    ap.add_argument("--snippet", required=True, help="수정본 코드 파일(.py)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--backup", action="store_true", help="치환 전 .bak 생성")
    args = ap.parse_args()

    new_code = read(args.snippet)
    sig = find_first_sig(new_code)
    if not sig:
        print("[!] 수정본에서 def/class 시그니처를 찾지 못했습니다. 첫 줄에 def 또는 class가 와야 합니다.")
        return

    candidates = []
    for root, _, files in os.walk(args.root):
        for fn in files:
            if fn.endswith(".py"):
                path = os.path.join(root, fn)
                try:
                    code = read(path)
                except Exception:
                    continue
                # 1) 정확 시그니처 일치 우선
                pat = rf'^\s*{sig["kind"]}\s+{re.escape(sig["name"])}\s*\(.*\)\s*:\s*$' if sig["kind"]=="def" else rf'^\s*class\s+{re.escape(sig["name"])}\s*(\([^)]*\))?\s*:\s*$'
                if re.search(pat, code, re.M):
                    candidates.append((path, code, 1.0))  # 최고 우선순위
                else:
                    # 2) 유사도 후보로 스코어링
                    (s,e), sim = best_match_block(new_code, code)
                    if sim >= 0.6:  # 임계값
                        candidates.append((path, code, sim))
    if not candidates:
        print("[!] 교체 대상 후보를 찾지 못했습니다.")
        return

    # 가장 좋은 후보 선택(정확 일치=1.0이 있으면 그 중 첫 번째)
    candidates.sort(key=lambda x: x[2], reverse=True)
    target_path, target_code, score = candidates[0]
    if score < 1.0:
        # 유사도 기반이면 실제 위치 계산
        (s,e), sim = best_match_block(new_code, target_code)
    else:
        # 정확 시그니처 → 정확 위치 다시 추출
        # 첫 일치 라인 위치
        m = re.search(rf'^\s*{sig["kind"]}\s+{re.escape(sig["name"])}\s*(\([^)]*\))?\s*:\s*$', target_code, re.M)
        start_line = target_code[:m.start()].count("\n")
        s,e = extract_block(target_code, start_line)

    new_text = replace_slice(target_code, s, e, new_code.strip()+"\n")
    print(f"[+] Patch target: {target_path} (score={score:.3f})")
    if args.dry_run:
        print("----- DRY RUN (no write) -----")
        print(new_text[:8000])
        return

    if args.backup:
        shutil.copy2(target_path, target_path + ".bak")
    write(target_path, new_text)
    print("[✓] Patched:", target_path)

if __name__ == "__main__":
    main()
