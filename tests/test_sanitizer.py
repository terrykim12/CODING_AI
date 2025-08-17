import re
from infer import ensure_python_sane, extract_imports_plus_first_def, sanitize_and_extract

def test_strip_fences_and_keep_first_def():
    raw = "```python\nimport os\n\ndef foo(x):\n    print(x)\n\n\ndef bar():\n    pass\n```"
    fixed = ensure_python_sane(raw)
    assert "def foo(" in fixed
    assert "def bar(" not in fixed
    assert "print(" not in fixed  # removed

def test_joined_import_and_return_fix():
    raw = "def add(a,b):\n    return a+bimport os\n"
    fixed = ensure_python_sane(raw)
    assert "return a+b" in fixed

def test_min_template_on_empty():
    raw = ""
    fixed = ensure_python_sane(raw)
    assert "def solution" in fixed

def test_sanitize_and_extract_dict():
    raw = "```python\ndef f():\n    assert True\n```"
    res = sanitize_and_extract(raw)
    assert isinstance(res, dict)
    assert "final_code" in res
    assert "assert" not in res["final_code"]
