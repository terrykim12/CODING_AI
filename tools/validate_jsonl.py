# C:\Ai\coding_Ai\tools\validate_jsonl.py
import glob, json, sys, pathlib

STAGE2 = r"C:\Ai\coding_Ai\data\stage2\*.jsonl"

def main():
    files = glob.glob(STAGE2)
    bad = []
    total = 0
    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            for i, line in enumerate(f, 1):
                s = line.strip()
                if not s:
                    continue  # 빈 줄은 건너뜀
                total += 1
                try:
                    obj = json.loads(s)
                    # 필수 키 존재 & 타입 검사
                    for k in ("instruction", "input", "output"):
                        if k not in obj:
                            raise KeyError(f"missing key: {k}")
                        if not isinstance(obj[k], str):
                            raise TypeError(f"{k} must be str")
                except Exception as e:
                    bad.append((fp, i, s[:160], repr(e)))
    print(f"[scan] files={len(files)} lines={total} bad={len(bad)}")
    for fp, i, preview, err in bad[:50]:
        print(f"- {fp}:{i}  {err}\n  >> {preview}")
    sys.exit(1 if bad else 0)

if __name__ == "__main__":
    main()
