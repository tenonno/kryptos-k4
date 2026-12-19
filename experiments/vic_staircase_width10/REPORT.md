# 文字単位階段状転置（H17 `vic_disrupted_src`, 幅 10 全列順）× 周期換字 厳密全探索レポート（`vic_staircase_width10`）

- **新たに裏付けられた未知文字数**: **`0` 文字**
- **全探索を完了した範囲**: H17 の文字単位階段状転置 `vic_disrupted_src` について、前実験（[vic_staircase_exact](../vic_staircase_exact/REPORT.md)）と完全に同一の規約のまま **幅 `w = 10` の全列順（実測葉数 `counted_col_orders = 3,628,800`）× 階段境界 2 種（含む / 含まない）× 順置換・逆置換 2 種（実測生写像数 `counted_raw_maps = 14,515,200`；ユニーク写像数は大規模ハッシュ集合を省略したため `uniqueness_unmeasured = true`）× 同一 88 周期モデル（`Sub->Trans`/`Trans->Sub` × `{STD, KRYPTOS}` × `{Vig, Beau}` × 周期 `p = 2..12` 全任意鍵；実測評価数 `counted_raw_evals = 1,277,337,600`）** を未完了 **`0` 件**で完全探索し、**実 K4 解あり `0` 件**を証明した（`2.953 s`）。
- **次に検算できる候補**: **なし（解 `0` 件につき幅 10 で停止、幅 11 以上へは拡張しない）**。

---

## 1. 固定長バッファ監査と規約の固定

[vic10_rs/src/main.rs](vic10_rs/src/main.rs) の固定長配列を幅 `w = 10, N = 97` に対して事前監査した：
- 格子配列 `grid`: 行数 $\lceil 97/10 \rceil = 10$、必要セル数 $10 \times 10 = 100 \le \text{GRID\_CAP} = 256$（安全）。
- 書き込み座標配列 `tri_r / tri_c / rem_r / rem_c`: 各長さ `97`（`n_tri + n_rem == 97` を `debug_assert_eq!` で確認）。
- 鍵スロット配列 `slot_val`: 長さ `12`（周期 `p = 2..=12` に完全一致）。
- 列挙網羅性の確認: 階乗値 `10!` の仮定に頼らず、全スレッドで実際に通過した葉を計数し、`counted_col_orders = 3,628,800`・`counted_raw_maps = 14,515,200`・`counted_raw_evals = 1,277,337,600` を `assert_eq!` で検証した。

---

## 2. 独立暗号化による幅 10 盲検 97 文字合成陽性（2 件）

別実装（Python `indep_vic_encrypt`）で秘密の幅 10 列順・秘密鍵を用いて暗号化した 2 件（両演算順・両境界・両方向・両文字表・両モード・末尾余り `97 % 10 = 7` を網羅）に対し、`vic10_rs` を盲検実行した。

| 合成陽性 | 境界 / 向き | 演算順 / 文字表 / モード / 周期 | 実測列順数 | 総生存数 | 真の鍵残存 | 未知 73 文字復元 | 97/97 再暗号化 | 実行時間 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `pos1` | `inc` / `fwd` | `Sub->Trans` / `KRYPTOS` / `Vig` / `p=7` (`COMPASS`) | `3,628,800` | `1` | **○** | **`73/73`** | **○** | `2.901 s` |
| `pos2` | `exc` / `inv` | `Trans->Sub` / `STD` / `Beau` / `p=9` (`LABYRINTH`) | `3,628,800` | `12` | **○** | **`73/73`** | **○** | `2.857 s` |

---

## 3. 実 K4 幅 10 厳密全探索の結果

| 幅 `w` | 実測列順数 (`counted_col_orders`) | 実測生写像数 (`counted_raw_maps`) | ユニーク写像数 | 実測厳密評価数 (`counted_raw_evals`) | 解あり | 解なし | 未完了 | 実行時間 |
|---:|---:|---:|---|---:|---:|---:|---:|---:|
| **`10`** | **`3,628,800`** | **`14,515,200`** | 未計測 (`uniqueness_unmeasured`) | **`1,277,337,600`** | **`0`** | **`1,277,337,600`** | **`0`** | **`2.953 s`** |

実 K4 で解 `0` 件が確定したため、`BERLINCLOCK` 単独再選抜は不要であり、幅 11 以上への拡張は行わず本実験を終了する。

---

## 4. 再現コマンドと保存ファイル

- Rust 幅 10 厳密ソルバー: [vic10_rs/src/main.rs](vic10_rs/src/main.rs)
- 実行・合成検証スクリプト: [run_vic_width10.py](run_vic_width10.py)
- 結果 JSON（SHA-256 先頭 `b57ae27bd26ae12c`）: [vic_width10_results.json](vic_width10_results.json)

```powershell
cargo build --release --manifest-path experiments/vic_staircase_width10/vic10_rs/Cargo.toml
python experiments/vic_staircase_width10/run_vic_width10.py
```
