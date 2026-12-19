# 平文トリガー不規則鍵歩進＋最終銅板列順転置（`Sub -> Trans`）検証レポート

- **新しく裏付けられた未知文字数**: **0 文字**
- **結論**: K4 銅板の刻字配置（4・31・31・31 文字）に基づく対象 6 列順（`col_tb_lr`, `col_bt_lr`, `col_snake_lr` の各順方向・逆写像）× 全 2,268 換字設定（`{STD, KRYPTOS}` × `{Vigenère/Variant Beaufort, Beaufort}` × 周期 `p = 2..8` × `{Reset, Hold, DoubleStep}` × 27 トリガー集合 `{A..Z, AEIOU}`）＝ **全 13,608 設定**（全 $26^p$ 任意鍵・全初期状態 $s_0$）において、実 K4 は **`BERLINCLOCK` 単独整合すら 0 件（保留語の予測は棄権、未判定 0 件・時間切れ 0 件）** であった。対照と区別できる読みは得られなかったため、本列順セットで終了する。

---

## 成果物と参照ファイル

- 事前固定仕様書: [SPEC.md](SPEC.md)
- 対象 6 列順（各 97 添字・重複除去済）＋検算用恒等写像: [panel_routes.json](panel_routes.json)
- 向き検算・恒等写像検算スクリプト: [build_routes_and_verify.py](build_routes_and_verify.py)
- 盲検合成 24 件・シャッフル 100 件生成スクリプト: [generate_benchmarks.py](generate_benchmarks.py)
- 厳密ソルバー・保留採点スクリプト: [solve_pt_step_routes.py](solve_pt_step_routes.py)
- 実 K4 採点前予測保存ファイル: [k4_berlinclock_predictions.json](k4_berlinclock_predictions.json)
- 全結果 JSON: [pt_step_panel_routes_results.json](pt_step_panel_routes_results.json)

---

## 1. 列順カタログの整理・重複確認・向き検算

- **列順の重複確認**: `ragged_4_31x3/col_tb_lr`, `col_bt_lr`, `col_snake_lr` の順写像 (`fwd`)・逆写像 (`inv`) 計 6 件を 97 添字配列として抽出し、同一写像を除いたところ **6 件すべて相異なる非対合置換**（`perm != inv(perm)`）であった（重複 `0` 件）。恒等写像 `ragged_4_31x3/identity/fwd` は検算のみに使用し、候補選択からは除外した。
- **既存実験との重複確認**: 転置なしの `pt_triggered_key_step`、暗号文トリガーのみの `interrupted_trans_wave_e3`、ランニングキーの `carter_rk_routes`、語彙表限定・転置なしの `h89_irregular_step_keys.py` とは重複しないため、全 13,608 設定を新規範囲として検証した。
- **独立暗号化コードによる向き検算**:
  - `encrypt_sub_then_trans()`（平文順換字 → 最後に `C[perm[i]] = Mid[i]`）と逆転置 `Mid[i] = C[perm[i]]` → 既存復号器（公開語は元の平文座標 `[21:34]`, `[63:74]`）の 97 文字往復一致を、恒等写像＋非対合 6 列順の計 7 列順 × 3 テスト設定＝**21 通りのすべてで厳密確認**した。
  - 非対合 6 列順 × 3 設定＝**18 通り**について、誤った向き（`inv(perm)`）で逆転置すると復号が不一致になる負例検算も確認した。
  - 恒等写像で実 K4 を復号器に通し、前回 `pt_triggered_key_step` の結果（`bc_slot_consistent = 0`, `joint24_slot_consistent = 0`）を完全再現することを確認した。

---

## 2. 事前ゲート：盲検合成 24 件の復元成績（モード A）

鍵・列順・設定を伏せた新規 97 文字英文 24 件（6 列順各 4 件、3 歩進則各 8 件、周期 `2..8`、2 文字表、2 モード、非ゼロ $s_0$ を網羅）に対し、`BERLINCLOCK` のみで全 6 列順から首位候補を選択し、未知 73 文字の復元率と保留語 `EASTNORTHEAST` を採点した（実行時間 `12.21 s`）。

| 評価項目 | 結果 |
|---|---|
| 実 K4 進出基準（首位候補が未知 73 文字中 60 文字以上復元） | **24 / 24 件（基準 12/24 以上 → 通過）** |
| 首位候補による未知 73 文字の完全復元（`73/73`） | **20 / 24 件**（平均 `72.46 / 73`、最小 `65 / 73`） |
| 首位候補による保留語 `EASTNORTHEAST` の完全一致（`13/13`） | **24 / 24 件（100%）** |
| 首位候補による真の列順の特定 | **24 / 24 件（100%）** |
| 棄権数 | **0 / 24 件** |

※ 残り 4 件（`SYN_03`: `72/73`, `SYN_16`: `71/73`, `SYN_17`: `65/73`, `SYN_22`: `71/73`）はいずれも真の列順と `EASTNORTHEAST`（`13/13`）を正確に復元したうえで、`BERLINCLOCK` 内で未訪問または初回トリガー前にしか現れない少数の自由スロットが単一文字頻度スコアで別値に選ばれたケースであった。

---

## 3. 実 K4 および文字度数保存シャッフル 100 件の結果

### 3.1 モード A（`BERLINCLOCK` 単独選択 → `EASTNORTHEAST` 保留採点）

全 6 列順から首位候補を選び [k4_berlinclock_predictions.json](k4_berlinclock_predictions.json) に保存した後、`EASTNORTHEAST`（13 文字）と照合した。100 件のシャッフル対照にも同一の 6 列順探索・順位付け・棄権規則・計算上限を適用した（総実行時間 `13.38 s`）。

| 対象 | 保留語 `EASTNORTHEAST` 予測（首位候補） | 棄権数 | 自由スロット未展開（`nf >= 3`） | 時間切れ |
|---|---|---|---|---|
| **実 K4** | **棄権（候補 0 件のため予測なし）** | **1 / 1** | **0 件** | **0 件** |
| **シャッフル対照（100 件）** | 非棄権 2 件の一致数: `0/13`（1件）, `1/13`（1件） | **98 / 100** | **0 件** | **0 件** |

- **シャッフル対照との比較（分母付き）**:
  - 実 K4 のモード A は **棄権（0 候補）**。
  - 同じ成績以上（棄権以上）のシャッフル件数: **`100 / 100`**（うち棄権 `98 / 100`、非棄権で実 K4 を上回ったシャッフルは **`2 / 100`**）。
- **未判定件数**: 自由スロット未展開（`bc_free_ge3_unexpanded`）= **0 件**、時間切れ = **0 件**。

### 3.2 モード B（両公開語 24 文字の厳密整合検査・別集計）

保留予測（モード A）とは独立に、両公開語 24 文字（`EASTNORTHEAST`＋`BERLINCLOCK`）の同時整合と全文 0..96 到達性を全 13,608 設定で厳密検査した。

| 対象 | 24 文字スロット整合 | 全文厳密生存解 | 自由スロット未展開（`nf >= 4`） | 時間切れ |
|---|---:|---:|---:|---:|
| **実 K4** | **0** | **0** | **0** | **0** |
| **シャッフル対照（100 件合計）** | **0** | **0** | **0** | **0** |

---

## 4. 実 K4 が全 6 列順で `BERLINCLOCK` 単独整合 0 件となる根拠

各列順で逆転置した中間暗号文 `mid[63:74]` が `BERLINCLOCK` に要求する 11 個の鍵値のうち、**相異なる鍵値の数**は以下の通りである。

| 列順（`ragged_4_31x3/...`） | `mid[63:74]` | `STD/Vig` | `STD/Beau` | `KRYPTOS/Vig` | `KRYPTOS/Beau` |
|---|---|---:|---:|---:|---:|
| `col_tb_lr/fwd` | `QIUQAHPWURI` | 10 | 9 | 9 | 9 |
| `col_tb_lr/inv` | `UUAKOGLOFWR` | 9 | 8 | 10 | 8 |
| `col_bt_lr/fwd` | `UIQHAQUWPAI` | 9 | 8 | 10 | 11 |
| `col_bt_lr/inv` | `KACORXHBLBF` | 10 | 9 | 8 | 9 |
| `col_snake_lr/fwd` | `UIQQAHUWPRI` | 10 | 10 | 10 | 11 |
| `col_snake_lr/inv` | `UAAKRGHOLWF` | 9 | 8 | 8 | 9 |

- 全 24 組（6 列順 × 2 文字表 × 2 モード）のうち **18 組**は 9〜11 種の相異なる鍵値を要求するため、鳩の巣原理により **いかなる鍵ポインタ歩進則であっても $p \le 8$ では厳密に不成立**である。
- 残る **6 組**も 8 種の相異なる鍵値を要求するため $p \le 7$ は任意の歩進則で不成立であり、$p = 8$ においても全 3 歩進則 × 27 トリガー集合 × 全 $u_2 \in \{0..7\}$ で厳密に矛盾した。

---

## 5. 再現コマンド

```powershell
python experiments/pt_step_panel_routes/build_routes_and_verify.py
python experiments/pt_step_panel_routes/generate_benchmarks.py
python experiments/pt_step_panel_routes/solve_pt_step_routes.py
```
