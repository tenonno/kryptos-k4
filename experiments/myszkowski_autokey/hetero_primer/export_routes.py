"""Export all 150,314 tied Myszkowski weak orders (w=4..7 all arbitrary + w=8..16 all dict/sculpture)
into a compact binary file `mysz_routes.bin` (each record = 97 u8 perm bytes) and index `mysz_routes_meta.tsv`.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.gromark_structured_recovery.run_gromark_structured import DICT_PATH, SCULPTURE_WORDS
from experiments.myszkowski_recovery.run_myszkowski import (
    enumerate_tied_weak_orders,
    keyword_to_weak_order,
    myszkowski_perm,
)

HERE = Path(__file__).resolve().parent
N = 97


def main() -> None:
    routes: list[tuple[str, tuple[int, ...]]] = []
    seen_wo: set[tuple[int, ...]] = set()

    # 1. w = 4..7 all arbitrary tied weak orders
    for w in range(4, 8):
        wos = enumerate_tied_weak_orders(w)
        for wo in wos:
            if wo not in seen_wo:
                seen_wo.add(wo)
                routes.append((f"arb_w{w}_{''.join(map(str, wo))}", wo))
        print(f"w={w} arbitrary tied weak orders: {len(wos)}")

    # 2. w = 8..16 all dictionary + sculpture tied weak orders
    words: set[str] = set()
    if DICT_PATH.exists():
        for line in DICT_PATH.read_text(encoding="utf-8").splitlines():
            w_str = line.strip().upper()
            if 8 <= len(w_str) <= 16 and w_str.isalpha():
                words.add(w_str)
    for w_str in SCULPTURE_WORDS:
        w_str = w_str.strip().upper()
        if 8 <= len(w_str) <= 16 and w_str.isalpha():
            words.add(w_str)

    dict_added = 0
    for w_str in sorted(words):
        wo = keyword_to_weak_order(w_str)
        # Must have at least one tie and at least 2 distinct ranks
        if len(set(wo)) < len(wo) and len(set(wo)) >= 2:
            if wo not in seen_wo:
                seen_wo.add(wo)
                routes.append((f"dict_w{len(wo)}_{w_str}", wo))
                dict_added += 1

    print(f"w=8..16 unique tied dict/sculpture weak orders: {dict_added}")
    print(f"Total unique tied Myszkowski routes: {len(routes)}")

    bin_path = HERE / "mysz_routes.bin"
    meta_path = HERE / "mysz_routes_meta.tsv"
    with bin_path.open("wb") as fb, meta_path.open("w", encoding="utf-8") as fm:
        for idx, (label, wo) in enumerate(routes):
            perm = myszkowski_perm(wo, N)
            fb.write(bytes(perm))
            fm.write(f"{idx}\t{len(wo)}\t{label}\t{','.join(map(str, wo))}\n")
    print(f"[OK] Wrote {bin_path} ({bin_path.stat().st_size:,} bytes) and {meta_path}")


if __name__ == "__main__":
    main()
