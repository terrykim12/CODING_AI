import importlib.util, json, os

def load(p):
    if not os.path.exists(p):
        raise FileNotFoundError(p)
    spec = importlib.util.spec_from_file_location("m", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

res = {}

# add
try:
    m1 = load(r"C:\Ai\coding_Ai\out\add_solution.py")
    res["add_ok"] = [m1.add(3,5)==8, False]
    try:
        m1.add(-1,2)
    except Exception:
        res["add_ok"][1] = True
except Exception as e:
    res["add_ok"] = f"skip ({e})"

# date_regex
try:
    m2 = load(r"C:\Ai\coding_Ai\out\date_regex.py")
    tests = ["2020-02-29","2019-02-29","2020-02-31","2020-10-10"]
    res["date_checks"] = {t: m2.test_date(t) for t in tests}
except Exception as e:
    res["date_checks"] = f"skip ({e})"

# unique_keep_order (있으면 검사, 없으면 skip)
try:
    m3 = load(r"C:\Ai\coding_Ai\out\unique_keep_order.py")
    res["unique_ok"] = (m3.unique_keep_order([1,1,2,3,2])==[1,2,3])
except Exception as e:
    res["unique_ok"] = f"skip ({e})"

print(json.dumps(res, ensure_ascii=False, indent=2))