"""Reference digests for the shell `hash` command checks (shell_drive.py):
bitwise CRC-16/CCITT-FALSE, CRC-32C, CRC-64/WE, Fletcher-16, MurmurHash3
x86_32 and XXH32 (seed 0), each O(n) over a bytes object."""


def crc16_ccitt_false(d):
    c = 0xFFFF
    for b in d:
        c ^= b << 8
        for _ in range(8):
            c = ((c << 1) ^ 0x1021) & 0xFFFF if c & 0x8000 else (c << 1) & 0xFFFF
    return c


def crc32c(d):
    c = 0xFFFFFFFF
    for b in d:
        c ^= b
        for _ in range(8):
            c = (c >> 1) ^ 0x82F63B78 if c & 1 else c >> 1
    return c ^ 0xFFFFFFFF


def crc64_we(d):
    c = 0xFFFFFFFFFFFFFFFF
    for b in d:
        c ^= b << 56
        for _ in range(8):
            c = ((c << 1) ^ 0x42F0E1EBA9EA3693) & 0xFFFFFFFFFFFFFFFF if c >> 63 else (c << 1) & 0xFFFFFFFFFFFFFFFF
    return c ^ 0xFFFFFFFFFFFFFFFF


def fletcher16(d):
    a = b = 0
    for x in d:
        a = (a + x) % 255
        b = (b + a) % 255
    return b << 8 | a


def murmur3_32(d, seed=0):
    m = 0xFFFFFFFF
    c1, c2 = 0xCC9E2D51, 0x1B873593
    h = seed
    rotl = lambda x, r: ((x << r) | (x >> (32 - r))) & m
    n = len(d) // 4
    for i in range(n):
        k = int.from_bytes(d[4 * i:4 * i + 4], "little")
        k = rotl((k * c1) & m, 15) * c2 & m
        h = (rotl(h ^ k, 13) * 5 + 0xE6546B64) & m
    t = d[4 * n:]
    k = 0
    for i, x in enumerate(t):
        k |= x << (8 * i)
    if t:
        k = rotl((k * c1) & m, 15) * c2 & m
        h ^= k
    h ^= len(d)
    h ^= h >> 16
    h = h * 0x85EBCA6B & m
    h ^= h >> 13
    h = h * 0xC2B2AE35 & m
    h ^= h >> 16
    return h


def xxh32(d, seed=0):
    m = 0xFFFFFFFF
    P1, P2, P3, P4, P5 = 2654435761, 2246822519, 3266489917, 668265263, 374761393
    rotl = lambda x, r: ((x << r) | (x >> (32 - r))) & m
    n = len(d)
    i = 0
    if n >= 16:
        v = [(seed + P1 + P2) & m, (seed + P2) & m, seed & m, (seed - P1) & m]
        while i + 16 <= n:
            for j in range(4):
                x = int.from_bytes(d[i:i + 4], "little")
                v[j] = rotl((v[j] + x * P2) & m, 13) * P1 & m
                i += 4
        h = (rotl(v[0], 1) + rotl(v[1], 7) + rotl(v[2], 12) + rotl(v[3], 18)) & m
    else:
        h = (seed + P5) & m
    h = (h + n) & m
    while i + 4 <= n:
        h = rotl((h + int.from_bytes(d[i:i + 4], "little") * P3) & m, 17) * P4 & m
        i += 4
    while i < n:
        h = rotl((h + d[i] * P5) & m, 11) * P1 & m
        i += 1
    h ^= h >> 15
    h = h * P2 & m
    h ^= h >> 13
    h = h * P3 & m
    h ^= h >> 16
    return h
