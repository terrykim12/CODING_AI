import json, pathlib

ROOT = pathlib.Path(r"C:\Ai\coding_Ai")
ART = ROOT / "eval" / "artifacts"
SUMMARY = ROOT / "eval" / "summary.json"
OUT = ROOT / "data" / "stage2" / "clean_additions.jsonl"

def main():
    s = json.loads(SUMMARY.read_text(encoding="utf-8"))
    rows = s.get("rows", [])
    added = 0
    OUT.parent.mkdir(parents=True, exist_ok=True)

    for r in rows:
        if r.get("status")=="pass" and r.get("source")=="generated":
            cid = r["id"]
            case_dir = ART / cid
            prompt = (case_dir/"prompt.txt").read_text(encoding="utf-8")
            code   = (case_dir/"solution.py").read_text(encoding="utf-8")
            # prompt.txt는 "### 문제 ... ### 정답 코드" 포맷 → instruction만 추출
            if "### 문제" in prompt:
                inst = prompt.split("### 문제",1)[1].split("### 정답 코드",1)[0].strip()
            else:
                inst = prompt.strip()
            item = {"instruction": inst, "input":"", "output": code}
            with OUT.open("a", encoding="utf-8") as f:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
            added += 1
    print(f"[done] appended {added} examples to {OUT}")

if __name__ == "__main__":
    main()
