"""Verified K1, K2, and K3 ciphertexts and step-by-step decryption helpers."""

from __future__ import annotations

from typing import Any

from .ciphers import quagmire3_decrypt
from .data import KRYPTOS_ALPHABET

K1_CIPHERTEXT = (
    "EMUFPHZLRFAXYUSDJKZLDKRNSHGNFIVJ"
    "YQTQUXQBQVYUVLLTREVJYQTMKYRDMFD"
)
K1_KEY = "PALIMPSEST"

K2_CIPHERTEXT_RAW = (
    "VFPJUDEEHZWETZYVGWHKKQETGFQJNCE"
    "GGWHKK?DQMCPFQZDQMMIAGPFXHQRLG"
    "TIMVMZJANQLVKQEDAGDVFRPJUNGEUNA"
    "QZGZLECGYUXUEENJTBJLBQCRTBJDFHRR"
    "YIZETKZEMVDUFKSJHKFWHKUWQLSZFTI"
    "HHDDDUVH?DWKBFUFPWNTDFIYCUQZERE"
    "EVLDKFEZMOQQJLTTUGSYQPFEUNLAVIDX"
    "FLGGTEZ?FKZBSFDQVGOGIPUFXHHDRKF"
    "FHQNTGPUAECNUVPDJMQCLQUMUNEDFQ"
    "ELZZVRRGKFFVOEEXBDMVPNFQXEZLGRE"
    "DNQFMPNZGLFLPMRJQYALMGNUVPDXVKP"
    "DQUMEBEDMHDAFMJGZNUPLGEWJLLAETG"
)
K2_KEY = "ABSCISSA"

K3_CIPHERTEXT_RAW = (
    "ENDYAHROHNLSRHEOCPTEOIBIDYSHNAIA"
    "CHTNREYULDSLLSLLNOHSNOSMRWXMNE"
    "TPRNGATIHNRARPESLNNELEBLPIIACAE"
    "WMTWNDITEENRAHCTENEUDRETNHAEOE"
    "TFOLSEDTIWENHAEIOYTEYQHEENCTAYCR"
    "EIFTBRSPAMHHEWENATAMATEGYEERLB"
    "TEEFOASFIOTUETUAEOTOARMAEERTNRTI"
    "BSEDDNIAAHTTMSTEWPIEROAGRIEWFEB"
    "AECTDDHILCEIHSITEGOEAOSDDRYDLORIT"
    "RKLMLEHAGTDHARDPNEOHMGFMFEUHE"
    "ECDMRIPFEIMEHNLSSTTRTVDOHW?"
)


def decrypt_k1() -> str:
    return quagmire3_decrypt(K1_CIPHERTEXT, K1_KEY, KRYPTOS_ALPHABET)


def decrypt_k2() -> str:
    # '?' marks on the sculpture are non-alphabetic separators; decrypt A-Z only.
    ct_alpha = K2_CIPHERTEXT_RAW.replace("?", "")
    return quagmire3_decrypt(ct_alpha, K2_KEY, KRYPTOS_ALPHABET)


def _to_grid(items: list[Any], rows: int, cols: int) -> list[list[Any]]:
    return [items[r * cols : (r + 1) * cols] for r in range(rows)]


def _rotate_cw(grid: list[list[Any]]) -> list[list[Any]]:
    rows = len(grid)
    cols = len(grid[0])
    return [[grid[rows - 1 - r][c] for r in range(rows)] for c in range(cols)]


def _flatten(grid: list[list[Any]]) -> list[Any]:
    return [cell for row in grid for cell in row]


def decrypt_k3_steps() -> dict[str, Any]:
    """Decrypt K3 (336 letters) via two 90-degree clockwise matrix rotations.

    Each cell tracks its original 0-based ciphertext index `orig` so the UI
    can trace any character across all four transformation steps.
    """
    ct = K3_CIPHERTEXT_RAW.replace("?", "")
    assert len(ct) == 336

    items = [{"orig": i, "ch": ch} for i, ch in enumerate(ct)]
    grid0 = _to_grid(items, 14, 24)
    grid1 = _rotate_cw(grid0)  # 24 x 14
    mid = _flatten(grid1)
    grid2 = _to_grid(mid, 42, 8)
    grid3 = _rotate_cw(grid2)  # 8 x 42
    final_items = _flatten(grid3)
    plaintext = "".join(item["ch"] for item in final_items)

    return {
        "ciphertext": ct,
        "plaintext": plaintext,
        "steps": [
            {
                "id": "step0",
                "title": "Step 1: 暗号文を 14行 × 24列 に配置",
                "description": "末尾の「?」を除いた336文字の暗号文を、左上から横書きで 14×24 の行列に並べます。",
                "rows": 14,
                "cols": 24,
                "grid": grid0,
            },
            {
                "id": "step1",
                "title": "Step 2: 時計回りに90°回転（24行 × 14列）",
                "description": "14×24 の行列を時計回りに90°回転させると、24×14 の行列になります。",
                "rows": 24,
                "cols": 14,
                "grid": grid1,
            },
            {
                "id": "step2",
                "title": "Step 3: 横に読み出し → 42行 × 8列 に再配置",
                "description": "回転後の行列を左から右へ1行ずつ読み出して336文字の列に戻し、今度は 42×8 の細長い行列に詰め直します。",
                "rows": 42,
                "cols": 8,
                "grid": grid2,
            },
            {
                "id": "step3",
                "title": "Step 4: もう一度時計回りに90°回転（8行 × 42列）→ 平文完成",
                "description": "42×8 の行列を再び時計回りに90°回転させると 8×42 になり、左から右へ読むとハワード・カーター（ツタンカーメン発掘）の文章が現れます。",
                "rows": 8,
                "cols": 42,
                "grid": grid3,
            },
        ],
    }


def build_k123_payload() -> dict[str, Any]:
    """Return structured educational data for K1, K2, and K3."""
    k1_pt = decrypt_k1()
    k2_ct = K2_CIPHERTEXT_RAW.replace("?", "")
    k2_pt = decrypt_k2()
    k3_data = decrypt_k3_steps()

    return {
        "alphabet": KRYPTOS_ALPHABET,
        "k1": {
            "id": "K1",
            "title": "K1 — Quagmire III（KRYPTOS表ヴィジュネル暗号）",
            "method": "多表式換字（Quagmire III）",
            "key": K1_KEY,
            "length": len(K1_CIPHERTEXT),
            "ciphertext": K1_CIPHERTEXT,
            "plaintext": k1_pt,
            "readable_plaintext": "BETWEEN SUBTLE SHADING AND THE ABSENCE OF LIGHT LIES THE NUANCE OF IQLUSION",
            "notes": [
                "通常の A–Z ではなく、キーワード「KRYPTOS」を先頭に置いた26文字表（KRYPTOSABCDEFGHIJLMNQUVWXZ）を平文・暗号文の両方に使用。",
                "鍵ワード「PALIMPSEST（10文字）」を繰り返し、各文字のシフト量で換字する。",
                "最後の「IQLUSION（本来は ILLUSION）」は意図的な誤字（または暗号的仕掛け）として有名。",
            ],
        },
        "k2": {
            "id": "K2",
            "title": "K2 — Quagmire III（K1と同じ仕組み・別の鍵）",
            "method": "多表式換字（Quagmire III）",
            "key": K2_KEY,
            "length": len(k2_ct),
            "ciphertext": k2_ct,
            "plaintext": k2_pt,
            "readable_plaintext": (
                "IT WAS TOTALLY INVISIBLE HOWS THAT POSSIBLE ? THEY USED THE EARTHS MAGNETIC FIELD X "
                "THE INFORMATION WAS GATHERED AND TRANSMITTED UNDERGRUUND TO AN UNKNOWN LOCATION X "
                "DOES LANGLEY KNOW ABOUT THIS ? THEY SHOULD ITS BURIED OUT THERE SOMEWHERE X "
                "WHO KNOWS THE EXACT LOCATION ? ONLY WW THIS WAS HIS LAST MESSAGE X "
                "THIRTY EIGHT DEGREES FIFTY SEVEN MINUTES SIX POINT FIVE SECONDS NORTH "
                "SEVENTY SEVEN DEGREES EIGHT MINUTES FORTY FOUR SECONDS WEST ID BY ROWS"
            ),
            "notes": [
                "K1と全く同じ KRYPTOS アルファベット表を使い、鍵ワードだけを「ABSCISSA（8文字）」に変更した暗号。",
                "文中の「X」はピリオド（文の区切り）、彫刻上の3つの「?」はそのまま疑問符として残されている。",
                "末尾の「ID BY ROWS」は本来「LAYER TWO」の予定だったが彫刻時に1文字抜けた結果と後にサンボーンが訂正。「UNDERGRUUND」などの揺れもある。",
            ],
        },
        "k3": {
            "id": "K3",
            "title": "K3 — 2段階行列回転転置暗号（文字は一切変えず並び替えのみ）",
            "method": "2段階転置暗号（14×24 → 90°回転 → 42×8 → 90°回転）",
            "key": "行列サイズ 14×24 および 42×8",
            "length": len(k3_data["ciphertext"]),
            "ciphertext": k3_data["ciphertext"],
            "plaintext": k3_data["plaintext"],
            "readable_plaintext": (
                "SLOWLY, DESPARATLY SLOWLY, THE REMAINS OF PASSAGE DEBRIS THAT ENCUMBERED THE LOWER PART OF THE DOORWAY "
                "WAS REMOVED. WITH TREMBLING HANDS I MADE A TINY BREACH IN THE UPPER LEFTHAND CORNER. "
                "AND THEN, WIDENING THE HOLE A LITTLE, I INSERTED THE CANDLE AND PEERED IN. "
                "THE HOT AIR ESCAPING FROM THE CHAMBER CAUSED THE FLAME TO FLICKER, "
                "BUT PRESENTLY DETAILS OF THE ROOM WITHIN EMERGED FROM THE MIST. X CAN YOU SEE ANYTHING? (Q)"
            ),
            "steps": k3_data["steps"],
            "notes": [
                "K1・K2とは一転して、文字の置換（換字）は一切行わず「並べ替え（転置）」だけで作られている（そのため暗号文の文字頻度が英語そのまま）。",
                "336文字（= 14×24 = 42×8）を長方形に並べて90°回転させる操作を2回繰り返すだけで、文章が完全に復元される。",
                "内容は考古学者ハワード・カーターが1922年にツタンカーメン王墓を開封した際の手記からの引用。",
            ],
        },
    }
