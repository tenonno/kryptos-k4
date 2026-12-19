"""H257 Rustの検査器を一時ディレクトリだけに作る。"""

import ctypes as ct
import os
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

from experiments.width_row_mergers.input import AZ, HERE, STYLES

AZ_TO_BYTE = bytes.maketrans(AZ.encode(), bytes(range(26)))
BYTE_TO_AZ = bytes.maketrans(bytes(range(26)), AZ.encode())
CAP = 200000
STATUS = [
    "yes",
    "parity",
    "duplicate",
    "row",
    "column",
    "pairs",
    "capacity",
    "unsat",
    "limit",
    "incomplete",
]


def pins(text):
    return bytes(AZ.index(text[i]) if i in text else 255 for i in range(97))


@contextmanager
def compiled():
    with tempfile.TemporaryDirectory(prefix="k4_h257_") as folder:
        dst = Path(folder) / ("test.dll" if os.name == "nt" else "test.so")
        subprocess.run(
            [
                "rustc",
                "--edition=2021",
                "--crate-type=cdylib",
                "-C",
                "codegen-units=1",
                "-O",
                str(HERE / "solver.rs"),
                "-o",
                str(dst),
            ],
            check=True,
        )
        library = ct.CDLL(str(dst))
        test = library.solve
        test.argtypes = [
            ct.c_char_p,
            ct.c_size_t,
            ct.c_char_p,
            ct.c_char_p,
            ct.c_size_t,
            ct.c_uint32,
            ct.c_void_p,
        ]
        test.restype = ct.c_uint64
        try:
            yield test
        finally:
            if os.name == "nt":
                import _ctypes

                _ctypes.FreeLibrary(library._handle)


class Checker:
    def __init__(self, test, code, style):
        self.input = code.encode().translate(AZ_TO_BYTE)
        self.test = test
        self.output = ct.create_string_buffer(97 + 16 * 26)
        self.mode = sum(1 << s for s in STYLES[style][1])

    def check(self, key, preset, cap=CAP):
        status = self.test(self.input, len(key), key, preset, self.mode, cap, self.output)
        assert (status & 255) < len(STATUS)
        return status & 255, status >> 8

    def evidence(self, key):
        size = 97 + (max(key) + 1) * 26
        raw = self.output.raw[:size].translate(BYTE_TO_AZ).decode()
        return {"key": key.translate(BYTE_TO_AZ).decode(), "plain": raw[:97], "rows": raw[97:]}


def partitions(key, rows):
    """行名は先に現れた位相の順。最初の空白を含む行だけを次に選ぶ。"""
    n = max(key) + 1
    choices = [[] for _ in range(n)]
    for block in rows:
        low = (block & -block).bit_length() - 1
        ids = tuple(i for i in range(low, n) if block & (1 << i))
        choices[low].append((block, ids))
    labels = bytearray(n)
    phases = bytes(key)

    def visit(mask, index):
        if not mask:
            pattern = bytes(labels)
            full = bytes(pattern[i] for i in phases)
            pure = set(full[::2]).isdisjoint(full[1::2])
            yield index, pure, full
            return
        first = (mask & -mask).bit_length() - 1
        for block, ids in choices[first]:
            if (block & mask) == block:
                for j in ids:
                    labels[j] = index
                yield from visit(mask ^ block, index + 1)

    yield from visit((1 << n) - 1, 0)
