"""Test two paper dial ciphers on Kryptos K4. Run: python -m experiments.world_clock_compass

The 48 ticks are a working grid for 16 compass bearings and 24 hour faces.
None of the trial keys are taken from a proposed plaintext or a city list.
"""

from collections import Counter
from dataclasses import dataclass, field
from itertools import combinations, product
import json

import numpy as np

from k4.data import CRIBS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET


WORDS = tuple(CRIBS.values())
BLOCKS = [list(range(start, start + len(word))) for start, word in CRIBS.items()]
SHUFFLES = 9999


def dial_positions(cipher, phase, direction, drift, feedback, width):
    # Read BEFORE advancing. No tick depends on the as-yet-unknown plaintext.
    ticks = phase
    for i, c in enumerate(cipher, 1):
        yield (ticks % 48) // width
        ticks += 9 * direction + 2 * feedback * (c + 1)
        if i % 24 == 0:
            ticks += 2 * drift


@dataclass
class Fold:
    # Numeric keys: retain every tied training winner; table keys: exact fits only.
    best_train: int = -1
    numeric: set = field(default_factory=set)
    tables: set = field(default_factory=set)
    exact_table_settings: int = 0


@dataclass
class Search:
    folds: list = field(default_factory=lambda: [Fold(), Fold()])
    settings: int = 0
    numeric_joint: int = 0
    table_joint: int = 0
    table_best: int = 0


def test_setting(result, alpha, sectors, cipher, sign):
    result.settings += 1
    base = []
    required = []
    for block, word in zip(BLOCKS, WORDS):
        base.append([sign * cipher[i] for i in block])
        required.append([(alpha.index(ch) - c) % 26 for ch, c in zip(word, base[-1])])

    # The best arbitrary shift for each sector is the mode of its required shifts.
    groups = {}
    for block, values in zip(sectors, required):
        for sector, value in zip(block, values):
            groups.setdefault(sector, Counter())[value] += 1
    score = sum(max(group.values()) for group in groups.values())
    result.table_best = max(result.table_best, score)
    result.table_joint += int(score == sum(map(len, WORDS)))

    for train, fold in enumerate(result.folds):
        test = 1 - train
        table = dict(zip(sectors[train], required[train]))
        if all(table[k] == v for k, v in zip(sectors[train], required[train])):
            fold.exact_table_settings += 1
            pred = ''.join(alpha[(c + table[k]) % 26] if k in table else '?'
                           for c, k in zip(base[test], sectors[test]))
            fold.tables.add(pred)

    for numbering in (1, -1):
        counts = [Counter((v - numbering * k) % 26 for v, k in zip(values, block))
                  for values, block in zip(required, sectors)]
        result.numeric_joint = max(result.numeric_joint, max((counts[0] + counts[1]).values()))
        for train, fold in enumerate(result.folds):
            best = max(counts[train].values())
            if best < fold.best_train:
                continue
            if best > fold.best_train:
                fold.numeric.clear()
                fold.best_train = best
            test = 1 - train
            for offset, matches in counts[train].items():
                if matches == best:
                    fold.numeric.add(''.join(alpha[(c + numbering * k + offset) % 26]
                                             for c, k in zip(base[test], sectors[test])))


def permutation_comparison(predictions, word, null, partial):
    """Apply the same max over deduplicated training predictions to each shuffle."""
    if not predictions:
        return None
    true = np.frombuffer(word.encode(), dtype=np.uint8)
    pool = np.array([list(p.encode()) for p in sorted(predictions)], dtype=np.uint8)
    known = (pool != ord('?')).sum(axis=1)

    def scores(targets):
        matches = (targets[:, None, :] == pool[None, :, :]).sum(axis=2)
        if partial:
            # Score only predictions with zero wrong letters. Unknowns earn nothing.
            matches = np.where(matches == known, matches, 0)
        return matches.max(axis=1)

    observed = int(scores(true[None, :])[0])
    hist = Counter()
    for start in range(0, len(null), 32):
        hist.update(scores(null[start:start + 32]).tolist())
    at_least = sum(count for value, count in hist.items() if value >= observed)
    return {
        'distinct_predictions': len(pool),
        'coverage_range': [int(known.min()), int(known.max())],
        'observed_max': observed,
        'null_at_least': at_least,
        'permutation_p': (1 + at_least) / (1 + len(null)),
    }


def run():
    results = {name: Search() for name in ('fixed_step', 'cipher_feedback')}
    for alpha in (STD_ALPHABET, KRYPTOS_ALPHABET):
        cipher = [alpha.index(ch) for ch in K4_CIPHERTEXT]
        for phase, direction, drift, feedback in product(range(48), (1, -1), (0, 1, -1), (0, 1, -1)):
            result = results['cipher_feedback' if feedback else 'fixed_step']
            for width in (2, 3):
                path = list(dial_positions(cipher, phase, direction, drift, feedback, width))
                sectors = [[path[i] for i in block] for block in BLOCKS]
                for sign in (1, -1):
                    test_setting(result, alpha, sectors, cipher, sign)

    rng = np.random.default_rng(67524)
    nulls = [rng.permuted(np.tile(np.frombuffer(w.encode(), dtype=np.uint8), (SHUFFLES, 1)), axis=1)
             for w in WORDS]
    report = {}
    for name, result in results.items():
        folds = []
        for i, fold in enumerate(result.folds):
            word, null = WORDS[1 - i], nulls[1 - i]
            folds.append({
                'training_block': WORDS[i],
                'numeric_training_best': fold.best_train,
                'numeric_holdout': permutation_comparison(fold.numeric, word, null, False),
                'table_training_exact_settings': fold.exact_table_settings,
                'table_holdout': permutation_comparison(fold.tables, word, null, True),
            })
        report[name] = {
            'table_settings': result.settings,
            'numeric_settings': result.settings * 2 * 26,
            'numeric_joint_best': result.numeric_joint,
            'table_joint_best': result.table_best,
            'table_joint_exact_settings': result.table_joint,
            'folds': folds,
        }
    # Primary test includes both path families and every exactly training-fitting table.
    both = [results[name].folds[0].tables for name in results]
    report['primary_forward_table_holdout'] = permutation_comparison(
        set.union(*both), WORDS[1], nulls[1], True)
    return report


def check_model():
    # Independent closed form for the incremental dial walk, including rollover at 24.
    cipher = [STD_ALPHABET.index(ch) for ch in K4_CIPHERTEXT]
    for f, width in product((-1, 0, 1), (2, 3)):
        direct = [((7 - 9*i + 2*(i//24) + 2*f*sum(c+1 for c in cipher[:i])) % 48) // width
                  for i in range(len(cipher))]
        assert direct == list(dial_positions(cipher, 7, -1, 1, f, width))
    # Positive control with a known answer: generate ciphertext in encryption order
    # under a face-number key, inverting P = -C + face + 4. Both readers must agree.
    plain = list(('Q' * 97))
    for block, word in zip(BLOCKS, WORDS):
        plain[block[0]:block[-1]+1] = word
    cipher = []
    for i, ch in enumerate(plain):
        tick = 7 + 9*i - 2*(i//24) + 2*sum(c+1 for c in cipher)
        cipher.append(((tick % 48)//2 + 4 - STD_ALPHABET.index(ch)) % 26)
    path = list(dial_positions(cipher, 7, 1, -1, 1, 2))
    assert ''.join(STD_ALPHABET[(-c + k + 4) % 26] for c, k in zip(cipher, path)) == ''.join(plain)
    result = Search()
    test_setting(result, STD_ALPHABET, [[path[i] for i in b] for b in BLOCKS], cipher, -1)
    assert result.numeric_joint == 24 and result.table_joint == 1
    assert WORDS[1] in result.folds[0].numeric
    for i, fold in enumerate(result.folds):
        known = {path[j] for j in BLOCKS[i]}
        expected = ''.join(ch if path[j] in known else '?' for j, ch in zip(BLOCKS[1-i], WORDS[1-i]))
        assert fold.tables == {expected}


def schedule_filters(hours, cipher, plain):
    """Three necessary conditions for a fixed alphabet on a rotating 24-slot ring."""
    fixed = cipher == plain
    fixed_ok = (hours[:, fixed] == 0).all(axis=1)
    repeated_ok = fixed_ok.copy()
    for i, j in combinations(range(len(plain)), 2):
        if cipher[i] == cipher[j] and plain[i] == plain[j]:
            repeated_ok &= hours[:, i] == hours[:, j]
    changed_ok = repeated_ok & (hours[:, ~fixed] != 0).all(axis=1)
    return fixed_ok, repeated_ok, changed_ok


def ring_search():
    positions = np.array(BLOCKS[0] + BLOCKS[1])
    plain = np.array(list(''.join(WORDS)))
    text = np.array(list(K4_CIPHERTEXT))
    cipher = text[positions]
    changed = cipher != plain
    eligible = sorted(set(STD_ALPHABET) - set(cipher[changed]) - set(plain[changed]))
    result = {'eligible_bypass_letters': ''.join(eligible)}
    for name, steps in [('ENE', (9, 39)), ('all_tick_steps', range(48))]:
        params = np.array(list(product(steps, (0, 1, -1), range(48))))
        step, drift, phase = params.T[:, :, None]
        counts = np.zeros(4, dtype=int)
        for pair, skip in product(combinations(eligible, 2), (False, True)):
            literal = np.isin(text, pair)
            # Number of preceding letters that moved the dial.
            before = np.cumsum(literal) - literal
            turns = (np.arange(len(text)) - int(skip)*before)[positions]
            active = ~literal[positions]
            hours = ((phase + step*turns + 2*drift*(turns//24)) % 48) // 2
            filters = schedule_filters(hours[:, active], cipher[active], plain[active])
            counts += [len(params), *(mask.sum() for mask in filters)]
        result[name] = dict(zip(('settings_after_literal_check', 'after_fixed_point_check',
                                 'after_repeated_pair_check', 'after_nonzero_check'),
                                counts.tolist()))
    return result


def check_ring():
    alphabet = KRYPTOS_ALPHABET.replace('J', '').replace('X', '')
    for skip in (False, True):
        tick = 17
        turns = 0
        cipher, plain, hours = [], [], []
        for p in STD_ALPHABET * 4:
            if p in 'JX':
                if skip:
                    continue
            else:
                cipher.append(alphabet[(alphabet.index(p) + tick//2) % 24])
                plain.append(p)
                hours.append(((17 + 9*turns + 2*(turns//24)) % 48) // 2)
            turns += 1
            tick = (tick + 9 + (2 if turns % 24 == 0 else 0)) % 48
        assert schedule_filters(np.array([hours]), np.array(cipher), np.array(plain))[-1][0]
    # Four schedules: authentic, wrong fixed point, inconsistent repeat, zero on change.
    hours = np.array([[0, 2, 2], [1, 2, 2], [0, 2, 12], [0, 0, 0]])
    masks = schedule_filters(hours, np.array(list('SPP')), np.array(list('SRR')))
    assert [mask.sum() for mask in masks] == [3, 2, 1]
    assert masks[-1][0]


if __name__ == '__main__':
    check_model()
    check_ring()
    report = run()
    report['24_letter_ring'] = ring_search()
    print(json.dumps(report, indent=2))
