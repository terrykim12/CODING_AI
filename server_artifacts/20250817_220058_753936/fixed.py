def solution(n, k):
    res = 0
    for i in range(1, n+1):
        if n % i + k % i == 0:
            res += 1
    return res