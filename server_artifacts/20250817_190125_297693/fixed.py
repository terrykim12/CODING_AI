def add(a, b):
    if a < 0 or b < 0:
        raise ValueError("a and b must be non-negative")
    return a + b