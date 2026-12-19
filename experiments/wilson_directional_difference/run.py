"""北東の等字対を差0の目印とする暗号の必要条件。"""

import json
import random
from pathlib import Path

from k4.data import CRIB_MASK, K4_CIPHERTEXT, STD_ALPHABET
from k4.sculpture_layout import CIPHER_PANEL_ROWS, build_sculpture_layout_payload


HERE = Path(__file__).resolve().parent
CELLS = [(cell["row"] - 1, cell["col"] - 1)
         for row in build_sculpture_layout_payload()["rows"] for cell in row["cells"]
         if cell["section"] == "K4"]
assert "".join(CIPHER_PANEL_ROWS[r][c] for r, c in CELLS) == K4_CIPHERTEXT
ANCHOR = 25
UNKNOWN = 40
ZERO = CRIB_MASK[ANCHOR - 1]
DIRECTIONS = {"N": (-1, 0), "NE": (-1, 1), "E": (0, 1)}


def neighbors(rows, cell):
    r, c = cell
    result = {}
    for name, (dr, dc) in DIRECTIONS.items():
        y, x = r + dr, c + dc
        ch = rows[y][x] if 0 <= y < len(rows) and 0 <= x < len(rows[y]) else None
        result[name] = ch if ch and ch in STD_ALPHABET else None
    return result


def check(cipher):
    rows = [list(row) for row in CIPHER_PANEL_ROWS]
    for (r, c), ch in zip(CELLS, cipher, strict=True):
        rows[r][c] = ch
    details = {}
    for i, ((r, c), ch) in enumerate(zip(CELLS, cipher, strict=True), 1):
        if i != UNKNOWN and CRIB_MASK[i - 1] != ZERO:
            continue
        adj = neighbors(rows, (r, c))
        options = set(adj.values())
        details[i] = {"cipher": ch, "neighbors": adj,
                      "ne_zero": None if adj["NE"] is None else ch == adj["NE"],
                      "any_zero_possible": ch in options or None in options}
    return {
        "positions": details,
        "anchor_matches": details[ANCHOR]["ne_zero"] is True,
        "fixed_NE_fails": [p for p, d in details.items()
                           if p != UNKNOWN and d["ne_zero"] is False],
        "free_direction_fails": [p for p, d in details.items()
                                 if p != UNKNOWN and not d["any_zero_possible"]],
    }


def synthetic(rng):
    input_order = rng.sample(STD_ALPHABET, 26)
    plain_order = [ZERO] + rng.sample(STD_ALPHABET.replace(ZERO, ""), 25)
    plain = [rng.choice(STD_ALPHABET) if p == "?" else p for p in CRIB_MASK]
    rows = [list(row) for row in CIPHER_PANEL_ROWS]
    for (r, c), p in zip(CELLS, plain, strict=True):
        source = neighbors(rows, (r, c))["NE"]
        base = input_order.index(source) if source else 0
        rows[r][c] = input_order[(base + plain_order.index(p)) % 26]
    return "".join(rows[r][c] for r, c in CELLS)


def motifs(rows, anchors):
    result = {}
    for letter, direction, (r, c) in zip("RVQ", DIRECTIONS, anchors, strict=True):
        assert rows[r][c] == letter
        result[direction] = letter + neighbors(rows, (r, c))[direction]
    return result


def copy_comparison():
    ref = HERE.parent / "antipodes_comparison" / "comparison_results.json"
    archive = json.loads(ref.read_text(encoding="utf-8"))
    result = {"Kryptos": motifs(CIPHER_PANEL_ROWS, CELLS[23:26])}
    for name, rows in archive["antipodes_full_rows_read"].items():
        layout = archive["layouts"][f"Antipodes_Copy{name[-1]}_1997"]
        assert "".join(layout["k4_segments"]) == K4_CIPHERTEXT
        start = layout["row_lens"][0]
        anchors = [(1, i - start) for i in range(23, 26)]
        result[name] = motifs(rows, anchors)
    return result


def repeated_step(cipher, mask):
    pairs = []
    for i in range(1, len(cipher)):
        if CELLS[i][0] != CELLS[i - 1][0] or cipher[i] != cipher[i - 1]:
            continue
        plain = mask[i - 1:i + 1]
        if "?" in plain:
            continue
        step = (STD_ALPHABET.index(plain[1]) - STD_ALPHABET.index(plain[0])) % 26
        pairs.append({"positions": [i, i + 1], "cipher": cipher[i - 1:i + 1],
                      "plain": plain, "step": step})
    anchor = next((p for p in pairs if p["positions"] == [26, 27]), None)
    held = [p for p in pairs if 64 <= p["positions"][0] < 74]
    return {"pairs": pairs, "testable": bool(anchor and held),
            "passes": bool(anchor and held and all(p["step"] == anchor["step"] for p in held))}


def step_control(rng):
    shift = rng.randrange(26)
    tokens = dict(zip(STD_ALPHABET, rng.sample(STD_ALPHABET, 26)))
    cipher = "".join(tokens[c] for c in K4_CIPHERTEXT)
    plain = rng.choices(STD_ALPHABET, k=len(cipher))
    for i in range(1, len(cipher)):
        if CELLS[i][0] == CELLS[i - 1][0] and cipher[i - 1] == cipher[i]:
            plain[i] = STD_ALPHABET[(STD_ALPHABET.index(plain[i - 1]) + shift) % 26]
    mask = "".join(ch if crib != "?" else "?" for ch, crib in zip(plain, CRIB_MASK))
    planted = repeated_step(cipher, mask)
    shuffled = repeated_step("".join(rng.sample(cipher, len(cipher))), mask)
    known = [ch for ch in mask if ch != "?"]
    rng.shuffle(known)
    rearranged = "".join(known.pop() if ch != "?" else "?" for ch in mask)
    fixed_pairs = repeated_step(cipher, rearranged)
    assert planted["passes"]
    assert fixed_pairs["testable"]
    return {"planted_passes": planted["passes"], "shuffle_testable": shuffled["testable"],
            "shuffle_passes": shuffled["passes"], "fixed_pairs_shuffle_passes": fixed_pairs["passes"]}


if __name__ == "__main__":
    rng = random.Random(139)
    controls = []
    for _ in range(20):
        cipher = synthetic(rng)
        positive = check(cipher)
        assert positive["anchor_matches"] and not positive["fixed_NE_fails"]
        assert not positive["free_direction_fails"]
        shuffled = check("".join(rng.sample(cipher, len(cipher))))
        controls.append({label: item["anchor_matches"] and not item["free_direction_fails"]
                         for label, item in [("planted", positive), ("shuffled", shuffled)]})
    result = {"zero_plain": ZERO, "k4": check(K4_CIPHERTEXT), "motifs": copy_comparison(),
              "controls": {k: sum(row[k] for row in controls) for k in controls[0]},
              "controls_each": len(controls)}
    checks = [step_control(rng) for _ in range(20)]
    result["repeat_step"] = repeated_step(K4_CIPHERTEXT, CRIB_MASK)
    result["repeat_step_controls"] = {k: sum(case[k] for case in checks) for k in checks[0]}
    (HERE / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
