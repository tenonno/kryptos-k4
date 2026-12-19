"""Test individually transcribed 1989/1990 clock names as direct repeating keys.

From the dated pictures in notes/berlin_clock_deepdive.md. Evaluate all clock-crib
ties on the direction crib only after selection. Run as a module from the repo.
"""
from k4 import (
    CRIBS, K4_CIPHERTEXT, STD_ALPHABET, KRYPTOS_ALPHABET, beaufort_decrypt,
    variant_beaufort_decrypt, vigenere_decrypt,
)

NAMES = ("CHABAROWSK", "MAGADAN", "SACHALIN", "BAKU", "DELHI", "KARACHI",
         "OMSK", "RANGUN", "DACCA")


def matches(text, start):
    return sum(text[start+i] == c for i, c in enumerate(CRIBS[start]))


def routes(name):
    width = len(name)
    columns = sorted(range(width), key=lambda i: name[i])
    forward = [i for col in columns for i in range(col, len(K4_CIPHERTEXT), width)]
    inverse = [0] * len(forward)
    for i, j in enumerate(forward):
        inverse[j] = i
    return (("forward", forward), ("inverse", inverse))


def decryptions(with_route):
    for name in NAMES:
        if with_route:
            orders = routes(name)
        else:
            orders = (("identity", range(len(K4_CIPHERTEXT))),)
        for direction, route in orders:
            routed = "".join(K4_CIPHERTEXT[i] for i in route)
            for phase in range(len(name)):
                key = name[phase:] + name[:phase]
                for alphabet in (STD_ALPHABET, KRYPTOS_ALPHABET):
                    for decrypt in (vigenere_decrypt, beaufort_decrypt, variant_beaufort_decrypt):
                        label = (name, phase, alphabet, decrypt.__name__, direction)
                        yield label + ("read-first",), decrypt(routed, key, alphabet)
                        if with_route:
                            plain = decrypt(K4_CIPHERTEXT, key, alphabet)
                            yield label + ("sub-first",), "".join(plain[i] for i in route)


def report(with_route):
    best = -1
    tied = []
    count = 0
    for label, plain in decryptions(with_route):
        count += 1
        score = matches(plain, 63)
        if score > best:
            best = score
            tied.clear()
        if score == best:
            tied.append((label, plain))
    print(f"{count} configurations; best BERLINCLOCK {best}/11; {len(tied)} tied")
    for label, plain in tied:
        print(*label, plain[63:74], plain[21:34], matches(plain, 21), "/ 13")


if __name__ == "__main__":
    report(with_route=False)
    report(with_route=True)
