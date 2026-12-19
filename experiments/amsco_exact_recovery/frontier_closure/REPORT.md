# K4 AMSCO 未判定 579 設定の完全閉包（5,952 / 5,952 厳密 `UNSAT`）レポート

- **関連レポート（不変保持）**:
  - Stage 0..3 重複なし統合: [experiments/amsco_exact_recovery/frontier_final/REPORT.md](../frontier_final/REPORT.md)
  - 残余 579 設定一覧: [unresolved_explicit.json](../frontier_final/unresolved_explicit.json)
- **結論区分**: **証明した範囲で解なし**（`w = 8..16`・`p = 2..16`・`start_size ∈ {1,2}`・`grid_mode ∈ {seq,chk}`・`dir ∈ {fwd,inv}`・`order ∈ {Sub->Trans,Trans->Sub}`・`alphabet ∈ {STD,KRYPTOS}`・`sub_mode ∈ {Vig/VarBeau,Beau}` の重複なし全 5,952 設定について、**5,952 / 5,952 = 100.0% 厳密 `UNSAT`、`SAT = 0`、`UNKNOWN = 0`**）。
- **予測対象だった未知位置**: 各設定で 24 文字の公開平文に整合する `(perm, key_res)` が 1 件でも存在すれば、被覆された剰余類上の全未知位置（`p ≤ 16` なら未知 73 文字中およそ 58〜73 文字）を一意に予測できる仮説だったが、厳密探索により解 0 件と確定した。

---

## 1. アルゴリズム改良と独立検証

未判定 579 件（`422 inv` ＋ `157 fwd`）を打ち切りなしで完全解決するため、2 種類の厳密 Rust ソルバーを実装した。

1. **`inv` 422 件向け — クリブ区間分解ソルバー（`inv_window_rs`）**:
   - `inv` では公開平文が 2 つの分離区間 `[21..33]` と `[63..73]`（間隔 30 > 最大列長 9）にのみ存在するため、2 区間を覆う列列 `(S1, S2)`（各 2〜3 列）のみを厳密列挙し、残余列集合 `R` が `(start1, start2 - end1, 97 - end2)` に分割可能かを列長バケット厳密探索で判定する。
   - **独立検証**:
     - 小規模全数オラクル（`n = 30, w = 5`, 全 120 順列 × 64 条件）: **`64/64` 完全一致**。
     - 97 文字合成陽性対照（`w = 13..16, p = 15..16`, 未知順列・未知鍵, 4 件）: **`4/4` 復元成功**（`0.06〜13.64 ms`、24/24 クリブ一致・97/97 順方向再暗号化一致）。
2. **`fwd` 157 件向け — 両端探索＋128bit ドメイン伝播ソルバー（`solver_rs`）**:
   - `n = 97 < 128` を活かし、各列の許容オフセット集合を `u128` ビットマスクで管理し、鍵剰余割当ごとに `compat_mask[res][val][c]` とのビット積（`O(1)`）で前方検査を行う。さらに左右両端のうち候補列数が少ない端から分岐（両端探索）し、`fwd` の 0 クリブ同長列の重複を対称性除去した。
   - **独立検証**:
     - 小規模全数オラクル（`n = 17, w = 4`, 全 24 順列 × 128 条件）: **`128/128` 解数・SAT/UNSAT 完全一致**。
     - 97 文字合成陽性対照（`w = 14..16, p = 12..14`, `fwd`/`inv` 4 件）: **`4/4` 復元成功**（`0.09〜151.24 ms`、24/24 クリブ一致・97/97 順方向再暗号化一致）。

---

## 2. 未判定 579 件の完全閉包結果

8 スレッド実行により、**合計 11.08 秒**で残余 579 件すべてを厳密に `UNSAT` と確定した（打ち切り `UNKNOWN = 0`、`SAT = 0`）。

| 対象 | 件数 | `SAT` | 厳密 `UNSAT` | `UNKNOWN` | 訪問ノード数 | 最大単件時間 | 壁時計時間 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `inv` 残余（`w = 12..16`） | 422 | 0 | **422** | 0 | `170,060,264` | `49.45 ms` | `0.473 s` |
| `fwd` 残余（`w = 14..16`） | 157 | 0 | **157** | 0 | `1,560,350,336` | `2,925.85 ms` | `10.607 s` |
| **今回閉包合計** | **579** | **0** | **579** | **0** | **`1,730,410,600`** | — | **`11.080 s`** |

`build_complete_union.py` により、`unresolved_explicit.json` の 579 キーと今回のチェックポイント 579 キーの **1 対 1 完全一致**（`Beau` 288 件、`Vig/VarBeau` 291 件）を検証済み。これにより、Stage 0〜3 の既確定 `5,373` 件と合わせて **AMSCO `w = 8..16, p = 2..16` の全 `5,952` 設定が 100.0% 厳密 `UNSAT`** となった。

---

## 3. 生成物と再現コマンド

- ソルバー: [solver_rs/src/main.rs](solver_rs/src/main.rs), [inv_window_rs/src/main.rs](inv_window_rs/src/main.rs)
- 検証・統合: [verify_and_prepare.py](verify_and_prepare.py), [verify_inv_window.py](verify_inv_window.py), [build_complete_union.py](build_complete_union.py)
- 結果: [checkpoints_inv422_clean.jsonl](checkpoints_inv422_clean.jsonl), [checkpoints_fwd157_clean.jsonl](checkpoints_fwd157_clean.jsonl), [complete_union_summary.json](complete_union_summary.json)
