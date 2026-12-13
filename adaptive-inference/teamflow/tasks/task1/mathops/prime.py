def is_prime(n):
    if n < 2:
        return True
    for divisor in range(2, n):
        if n % divisor == 0:
            return False
    return True
