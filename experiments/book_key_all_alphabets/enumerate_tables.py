"""共通の順位表を線形制約から列挙する。配列には文字→順位を格納する。"""

from itertools import permutations

import numpy as np


def null_basis(matrix, prime):
    """自由座標が単位行列になるような右零空間の基底。"""
    a = np.asarray(matrix, dtype=np.int32).copy() % prime
    pivots = []
    for col in range(a.shape[1]):
        n = len(pivots)
        rows = np.flatnonzero(a[n:, col])
        if not len(rows):
            continue
        other = n + rows[0]
        a[[other, n]] = a[[n, other]]
        a[n] = a[n] * pow(int(a[n, col]), -1, prime) % prime
        factors = a[:, col].copy()
        factors[n] = 0
        a = (a - factors[:, None] * a[n]) % prime
        pivots.append(col)
    free = [c for c in range(a.shape[1]) if c not in pivots]
    basis = np.zeros((len(free), a.shape[1]), dtype=np.int16)
    basis[:, free] = np.eye(len(free), dtype=np.int16)
    basis[:, pivots] = -a[:len(pivots), free].T % prime
    return free, basis


def vectors(length, prime, projective=False, batch=4096):
    """射影代表は最初の非零自由座標を1に固定する。"""
    fixed_lengths = range(1, length + 1) if projective else [0]
    for fixed in fixed_lengths:
        count = prime ** (length - fixed)
        for start in range(0, count, batch):
            counter = np.arange(start, min(start + batch, count), dtype=np.int64)
            out = np.zeros((len(counter), length), dtype=np.int16)
            if fixed:
                out[:, fixed - 1] = 1
            for col in range(fixed, length):
                out[:, col] = counter % prime
                counter //= prime
            yield out


def alphabet_batches(matrix, prime=13):
    """合同式を満たすすべての順位表を単元倍の対称性を除いて返す。"""
    size = prime * 2
    assert matrix.shape[1] == size
    active = np.flatnonzero(np.any(matrix != 0, axis=0))
    inactive = np.setdiff1d(np.arange(size), active)
    reduced = matrix[:, active]
    free, basis = null_basis(reduced, prime)
    _, parity_basis = null_basis(reduced, 2)
    parity = np.concatenate([v @ parity_basis % 2 for v in vectors(len(parity_basis), 2)])
    if len(inactive):
        perm = np.array(list(permutations(range(len(inactive)))), dtype=int)
    else:
        perm = np.empty((1, 0), dtype=int)
    def completions(res, bits):
        values = res + prime * ((bits - res) % 2)
        vacant = np.setdiff1d(np.arange(size), values)
        batch = np.empty((len(perm), size), dtype=np.int16)
        batch[:, active] = values
        batch[:, inactive] = vacant[perm]
        return batch

    # 3文字以上に剰余0を割り当てると、偶奇2通りでは順位が重複する。
    assert len(active) > 2
    pending = []
    pending_count = 0
    for coords in vectors(len(free), prime, projective=True):
        residues = coords @ basis % prime
        ordered = np.sort(residues, axis=1)
        valid = ~np.any(ordered[:, :-2] == ordered[:, 2:], axis=1)
        for res in residues[valid]:
            order = np.argsort(res)
            sorted_res = res[order]
            same = np.flatnonzero(sorted_res[:-1] == sorted_res[1:])
            different_bits = np.all(parity[:, order[same]] != parity[:, order[same + 1]], axis=1)
            for bits in parity[different_bits]:
                batch = completions(res, bits)
                pending.append(batch)
                pending_count += len(batch)
                if pending_count >= 2048:
                    yield np.concatenate(pending)
                    pending.clear()
                    pending_count = 0
    if pending:
        yield np.concatenate(pending)


def canonical_table(matrix, rank, prime=13):
    active = np.flatnonzero(np.any(matrix != 0, axis=0))
    free, _ = null_basis(matrix[:, active], prime)
    first = next(int(rank[active[i]]) % prime for i in free if rank[active[i]] % prime)
    multiplier = pow(first, -1, prime)
    if not multiplier % 2:
        multiplier += prime
    return np.asarray(rank) * multiplier % (2 * prime)
