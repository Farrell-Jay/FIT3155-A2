# FIT3155 Assignment 2 - Q2
# Semi-numerical pattern matching
# Name: Farrell Jeremy Hendrawan
# Student ID: 33497591

import random
import sys

ALPHABET_SIZE = 128  # alphabet size: full ASCII [0, 127]


def mod_exp(a, b, n):
    """Computes a^b mod n using repeated squaring. No use of pow(a, b, n)."""
    result = 1
    current = a % n       # a^(2^i) mod n, starts at a^(2^0) = a
    while b > 0:
        if b & 1:         # lowest bit of b is 1: include this power in result
            result = (result * current) % n
        current = (current * current) % n   # square to get next power of 2
        b >>= 1           # shift to next bit
    return result


def miller_rabin(n, num_tests=20):
    """
    Miller-Rabin randomized primality test.
    Returns False (conclusively) if n is composite.
    Returns True (probabilistically) if n is probably prime.
    Error probability <= (1/4)^num_tests per call.

    Cases for the sequence x0, x1, ..., x_s:
    Case 1: x_s != 1                          -> Composite (Fermat fails)
    Case 2: ..., r, 1, 1, ... where r != 1    -> Composite (unexpected sqrt of 1)
            and r != n-1
    Case 3: ..., n-1, 1, 1, ...               -> Probably prime (expected sqrt route)
    Case 4: 1, 1, 1, ... from start (x0 = 1) -> Probably prime (already at 1)
    """
    if n < 2:      return False
    if n == 2:     return True
    if n == 3:     return True
    if n % 2 == 0: return False

    # Factor n-1 as 2^num_squarings * t where t is odd
    num_squarings, t = 0, n - 1
    while t % 2 == 0:
        num_squarings += 1
        t //= 2

    for _ in range(num_tests):
        a = random.randint(2, n - 2)
        x_prev = mod_exp(a, t, n)   # x_0 = a^t mod n

        if x_prev == 1:
            continue    # Case 4: sequence starts at 1, probably prime

        found_expected = False
        for _ in range(1, num_squarings + 1):
            x_curr = (x_prev * x_prev) % n
            if x_curr == 1:
                if x_prev != n - 1:
                    return False        # Case 2: unexpected sqrt of 1 -> composite
                else:
                    found_expected = True
                    break               # Case 3: expected sqrt route, probably prime
            x_prev = x_curr

        if not found_expected and x_prev != 1:
            return False    # Case 1: x_s != 1 -> Fermat fails -> composite

    return True


def generate_prime(m):
    """
    Generate a random prime p by sampling t-bit integers until one passes
    Miller-Rabin. t = max(32, m) as specified.
    """
    t = max(32, m)
    lo = 1 << (t - 1)       # 2^(t-1)
    hi = (1 << t) - 1       # 2^t - 1
    while True:
        candidate = random.randint(lo, hi)
        if miller_rabin(candidate):
            return candidate


def pattern_match(txt, pat):
    """
    Find all occurrences of pat in txt.
    Returns a list of 1-based match positions.
    """
    n = len(txt)
    m = len(pat)
    if m > n:
        return []

    p = generate_prime(m)

    # Precomputes ALPHABET_SIZE^(m-1) mod p once, used to remove the leftmost character
    left_char_weight = mod_exp(ALPHABET_SIZE, m - 1, p)

    # Compute r(pat[0..m-1])
    r_pat = 0
    for c in pat:
        r_pat = (r_pat * ALPHABET_SIZE + ord(c)) % p

    # Compute r(txt[0..m-1]), the first window
    r_txt = 0
    for c in txt[:m]:
        r_txt = (r_txt * ALPHABET_SIZE + ord(c)) % p

    matches = []

    for j in range(n - m + 1):
        if r_txt == r_pat:
            # Perform manual character-by-character verification
            if txt[j:j+m] == pat:
                matches.append(j + 1)   # convert to 1-based

        if j < n - m:
            # Rolling update: remove txt[j], slide right, add txt[j+m]
            # r_new = ((r_old - txt[j] * ALPHABET_SIZE^(m-1)) * ALPHABET_SIZE + txt[j+m]) mod p
            r_txt = ((r_txt - ord(txt[j]) * left_char_weight) % p * ALPHABET_SIZE + ord(txt[j + m])) % p

    return matches


def main():
    txt_file = sys.argv[1]
    pat_file = sys.argv[2]

    with open(txt_file) as f:
        txt = f.read().rstrip('\n')
    with open(pat_file) as f:
        pat = f.read().rstrip('\n')

    matches = pattern_match(txt, pat)

    with open('output_a2q2.txt', 'w') as f:
        for pos in matches:
            f.write(f"{pos}\n")


if __name__ == '__main__':
    main()