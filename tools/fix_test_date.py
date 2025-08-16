# fix_test_date.py — raw 코드에서 test_date 함수만 남기고 import 보정
import sys, ast
from pathlib import Path

def main(p_in, p_out, want_name="test_date"):
    src = Path(p_in).read_text(encoding="utf-8")
    mod = ast.parse(src)

    # 1) import re 없으면 추가
    has_re = any(
        (isinstance(n, ast.Import) and any(a.name=="re" for a in n.names))
        or (isinstance(n, ast.ImportFrom) and n.module=="re")
        for n in mod.body
    )
    if not has_re:
        mod.body.insert(0, ast.Import(names=[ast.alias(name="re")]))

    # monthrange가 쓰일 수도 있으니 있으면 유지(없어도 무방)
    # 여기선 강제 추가 안 함. 필요하면 아래 한 줄 주석 해제:
    # mod.body.insert(0, ast.ImportFrom(module="calendar", names=[ast.alias(name="monthrange")], level=0))

    # 2) 첫 번째 함수(or 지정 이름) 찾기
    target = None
    for n in mod.body:
        if isinstance(n, ast.FunctionDef):
            target = n if (want_name is None or n.name==want_name) else target
            if want_name is None or n.name==want_name:
                break
    if target is None:
        # 이름이 다르면 첫 함수로 대체
        for n in mod.body:
            if isinstance(n, ast.FunctionDef):
                target = n
                break
        if target is None:
            raise SystemExit("no function found")

    # 3) 함수명 강제 고정
    target.name = want_name

    # 4) print/assert/__main__ 블록 제거
    new_body = []
    for n in mod.body:
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            new_body.append(n)
    # 함수 내부에서 print/assert는 간단히 걷어낸다
    class Cleaner(ast.NodeTransformer):
        def visit_Assert(self, node): return None
        def visit_Expr(self, node):
            if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id=="print":
                return None
            return self.generic_visit(node)

    target = Cleaner().visit(target)
    ast.fix_missing_locations(target)

    new_body.append(target)
    new_mod = ast.Module(body=new_body, type_ignores=[])
    ast.fix_missing_locations(new_mod)
    code = ast.unparse(new_mod)
    if not code.endswith("\n"):
        code += "\n"
    Path(p_out).write_text(code, encoding="utf-8")
    print(f"[ok] wrote: {p_out}")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("usage: python fix_test_date.py IN.py OUT.py [func_name]")
        sys.exit(2)
    p_in, p_out = sys.argv[1], sys.argv[2]
    want = sys.argv[3] if len(sys.argv) >= 4 else "test_date"
    main(p_in, p_out, want)
