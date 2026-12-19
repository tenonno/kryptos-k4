"""同じ31列順と任意換字表による40字目の検証。列番号は内部では0始まり。"""

from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import sys

from ortools.sat.python import cp_model

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from k4.data import CRIB_CHARS, CRIBS, K4_CIPHERTEXT as K4, STD_ALPHABET as AZ
from k4.sculpture_layout import CIPHER_PANEL_ROWS

WIDTH = len(CIPHER_PANEL_ROWS[-1])
SHORT = len(K4) - sum(map(len, CIPHER_PANEL_ROWS[-3:]))
TARGET = 39
assert SHORT == 4 and all(len(row) == WIDTH for row in CIPHER_PANEL_ROWS[-3:])
assert CIPHER_PANEL_ROWS[-4][-SHORT:] + "".join(CIPHER_PANEL_ROWS[-3:]) == K4


def encrypt(pt, alphabet, write_columns):
    """Write full rows in ciphertext column order, dropping blanks in the short row."""
    text = pt.translate(str.maketrans(AZ, alphabet))
    read_columns = sorted(range(WIDTH), key=write_columns.__getitem__)
    top = "".join(text[j - (WIDTH-SHORT)] for j in read_columns if j >= WIDTH-SHORT)
    return top + "".join(text[start+j] for start in range(SHORT,len(text),WIDTH) for j in read_columns)


def complete(partial, size):
    rest = iter(sorted(set(range(size)) - set(partial.values())))
    return [partial[i] if i in partial else next(rest) for i in range(size)]


def witness(ct, alphabet, cols):
    plain = ct.translate(str.maketrans(alphabet, AZ))
    tail = cols[-SHORT:]
    pt = "".join(plain[sorted(tail).index(c)] for c in tail)
    for start in range(SHORT,len(ct),WIDTH):
        pt += "".join(plain[start+c] for c in cols)
    assert encrypt(pt, alphabet, cols) == ct
    return dict(plaintext=pt, cipher_alphabet=alphabet, plain_col_to_cipher_col_1=[c+1 for c in cols])


def solve(ct, known, b_code=None, reject=None):
    reject = reject or {}
    model = cp_model.CpModel()
    letters = set(known.values()) | set(reject.values())
    if b_code is not None:
        letters.add("B")
    table = {ch:model.new_int_var(0,25,"enc_"+ch) for ch in sorted(letters)}
    model.add_all_different(list(table.values()))
    if b_code is not None:
        model.add(table["B"] == AZ.index(b_code))

    groups = defaultdict(list)
    columns = {}
    for i in sorted(known.keys() | reject.keys()):
        assert i >= SHORT
        row, col = divmod(i-SHORT, WIDTH)
        if col not in columns:
            columns[col] = model.new_int_var(0,WIDTH-1,f"col_{col}")
        if i in known:
            groups[col].append((row, known[i]))
    model.add_all_different(list(columns.values()))
    for col, cells in groups.items():
        chars = sorted({ch for _, ch in cells})
        options = []
        for j in range(WIDTH):
            pairs = [(ch, AZ.index(ct[SHORT+row*WIDTH+j])) for row, ch in cells]
            mapping = dict(pairs)
            if all(mapping[ch] == v for ch, v in pairs) and len(set(mapping.values())) == len(chars):
                options.append((j, *(mapping[ch] for ch in chars)))
        model.add_allowed_assignments([columns[col], *(table[ch] for ch in chars)], options)
    if reject:
        differs = []
        for i, ch in reject.items():
            row, col = divmod(i-SHORT, WIDTH)
            start = SHORT+row*WIDTH
            symbol = model.new_int_var(0,25,f"value_{i}")
            model.add_element(columns[col], [AZ.index(c) for c in ct[start:start+WIDTH]], symbol)
            different = model.new_bool_var(f"different_{i}")
            model.add(symbol != table[ch]).only_enforce_if(different)
            differs.append(different)
        model.add_bool_or(differs)

    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = 135
    for seconds in (2,10):
        solver.parameters.max_time_in_seconds = seconds
        status = solver.solve(model)
        if status == cp_model.INFEASIBLE:
            return "impossible", None
        if status in (cp_model.FEASIBLE, cp_model.OPTIMAL):
            ranks = complete({AZ.index(ch):solver.value(v) for ch,v in table.items()}, len(AZ))
            cols = complete({i:solver.value(v) for i,v in columns.items()}, WIDTH)
            w = witness(ct, "".join(AZ[n] for n in ranks), cols)
            assert all(w["plaintext"][i] == p for i,p in known.items())
            assert not reject or any(w["plaintext"][i] != p for i,p in reject.items())
            assert b_code is None or w["cipher_alphabet"][AZ.index("B")] == b_code
            return "possible", w
        assert status == cp_model.UNKNOWN
    return "unknown", None


def scan(ct, store_witnesses):
    base, _ = solve(ct, CRIB_CHARS)
    out = dict(public_status=base)
    examples = {}
    for question in ("position40", "B_encoding_public", "B_encoding_with_40B"):
        states = defaultdict(str)
        for letter in AZ:
            known = dict(CRIB_CHARS)
            if question == "position40":
                known[TARGET] = letter
            elif question == "B_encoding_with_40B":
                known[TARGET] = "B"
            state, w = solve(ct, known, None if question == "position40" else letter)
            states[state] += letter
            if store_witnesses and state == "possible" and question == "position40":
                examples[letter] = w
        out[question] = dict(states)
    start = max(CRIBS)
    training = {i:p for i,p in CRIB_CHARS.items() if i < start}
    held = {i:p for i,p in CRIB_CHARS.items() if i >= start}
    different, w = solve(ct, training, reject=held)
    out["holdout"] = dict(all_match_possible=base, different_possible=different,
                          alternative=w["plaintext"][start:start+len(held)] if w else None)
    if store_witnesses:
        out["examples"] = examples
    return out


def main():
    rng = random.Random(135)
    actual = scan(K4, True)
    row_start = SHORT + ((TARGET-SHORT)//WIDTH)*WIDTH
    actual["target_row_counts"] = dict(sorted(Counter(K4[row_start:row_start+WIDTH]).items()))
    controls = []
    for ch in "BT":
        pt = [rng.choice(AZ) for _ in K4]
        for i,p in CRIB_CHARS.items():
            pt[i] = p
        pt[TARGET] = ch
        alphabet = "".join(rng.sample(AZ,len(AZ)))
        ct = encrypt("".join(pt), alphabet, rng.sample(range(WIDTH),WIDTH))
        case = scan(ct, False)
        assert ch in case["position40"].get("possible","")
        assert alphabet[AZ.index("B")] in case["B_encoding_public"]["possible"]
        if ch == "B":
            assert alphabet[AZ.index("B")] in case["B_encoding_with_40B"]["possible"]
        controls.append(dict(kind="synthetic", planted=ch, ciphertext=ct, **case))
        shuffled = "".join(rng.sample(K4,len(K4)))
        controls.append(dict(kind="shuffle", ciphertext=shuffled, **scan(shuffled, False)))
    (HERE/"results.json").write_text(json.dumps(dict(K4=actual, controls=controls, seed=135),
                                                indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
