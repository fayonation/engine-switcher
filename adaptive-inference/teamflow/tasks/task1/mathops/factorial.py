def factorial(n):
    if n < 0:
        raise ValueError("negative")
    return n * factorial(n - 1)
