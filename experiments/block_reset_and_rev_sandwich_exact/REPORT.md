# H297 実験報告：ブロック境界リセット／任意ブロック独立シフト（`Stage 5A Model 4` 閉鎖・105,982 経路結合）および 逆3段サンドイッチ `Trans1 → PolySub(p=2..12) → Trans2`（`H48` 非列・異種転置全域厳密閉鎖）

## 先頭要約（新規解読文字と前提）

- **新しく読めた K4 の未知文字**：**0字**（位置：なし）
- **成立に必要な仮定と結論分類（レジストリ `evidence = "exact"` — 証明した全範囲で厳密解なし）**：
  1. **Part A1（転置なし `Stage 5A` 未実装領域の完全閉鎖、`exact` 解なし）**：
     全 **1,165 ブロック分割**（等長シフト格子 `B = 7..48, s = 0..B-1` 全 1,155 通り ＋ K4 彫刻4行・Weltzeituhr 24字環等の物理 10 分割）× `{STD, KRYPTOS}` × **`p = 2..12`** において、
     - **Model 4a / 4b（任意独立ブロック値シフト $K_{i \bmod p} + \Delta_{\text{blk}(i)}$ および局所リセット版 $K_{\text{loc}(i) \bmod p} + \Delta_{\text{blk}(i)}$、`{Vig, Beau, Var}`）**：**K4 厳密生存解 `0` 件**（`m4_glob = 0, m4_loc = 0`）。
     - **Model 5（共通周期鍵 $K_0 \dots K_{p-1}$ のもと各ブロックが独立に `{Vig, Beau, Var}` を選択、全 $3^M$ 通り）**：**K4 厳密生存解 `0` 件**（`m5_mode = 0`）。
  2. **Part A2（`Stage 5A` Models 1〜5 × 古典転置 105,982 経路バンク × 両適用順 `{Sub → Trans, Trans → Sub}`、`exact` 解なし）**：
     - **Model 1（鍵位相リセット）**・**Model 2（進行位相シフト `d = 1..p-1`）**・**Model 3（進行値シフト `delta = 1..25`）** × 22 代表分割 × `p = 2..10`：**すべて K4 厳密生存解 `0` 件**（`m1 = 0, m2 = 0, m3 = 0`）。
     - **Model 4a / 4b（任意独立ブロック値シフト $\Delta \in \mathbb{Z}_{26}^M$）** × 13 大ブロック分割（$M \le 5$）× `p = 2..8`：**K4 厳密生存解 `0` 件**（`m4 = 0`）。
     - **Model 5（ブロック別 `{Vig, Beau, Var}` 独立切替）** × 13 大ブロック分割（$M \le 5$）× `p = 2..10`：**K4 厳密生存解 `0` 件**（`m5 = 0`）。
  3. **Part B（`H48` 非列・異種転置全域 逆3段サンドイッチ `PT → Trans1 → PolySub(p = 2..12) → Trans2 → CT`、`exact` 解なし）**：
     古典・物理コア転置バンク **15,362 経路**（`w = 2..6` 全列転置、`w = 7..20` キーワード列転置、`AMSCO` 全 `w = 2..6`＋キーワード `w = 7..14`、`Myszkowski`、`Rail Fence`、格子渦巻・蛇行・対角ルート `w = 2..32`、物理24面体ルート、`K3` 二重行列回転 `w = 4..24`）の全ペア **$15,362^2 = \mathbf{235,991,044}$ 組** × `{STD, KRYPTOS}` × `{Vig, Beau, Var}` × **`p = 2..12`**（計 **約 155.8 億（$1.558 \times 10^{10}$）種の3層暗号族**、最大 $26^{12} \approx 9.54 \times 10^{16}$ 鍵/組）において、**K4 の厳密生存解は全周期で `0` 件**（`[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]`）であった。片側ホールドアウト（`BERLINCLOCK` 11字のみで選択、`p = 2..5`）でも `p = 2..4` は **`0` 件**、`p = 5` の4件の最良候補は保留 `EASTNORTHEAST` で **`1 / 13` 一致**（偶然期待値 `0.50`、シャッフル10本 `0〜2 / 13` と同一）にとどまった。

---

## 1. 背景と厳密アルゴリズム（[SPEC.md](SPEC.md) 対応）

1. **`Stage 5A Model 4` の数学的閉鎖（$\mathbb{Z}_{26}$ 重み付き Union-Find による $O(24)$ 全域森ポテンシャル判定）**：
   - 先行スクリプト [../goal_lab/stage5_block_boundary_reset.py](../goal_lab/stage5_block_boundary_reset.py) で仕様のみ記述され未実装だった Model 4（各ブロック $b$ に任意の独立シフト $\Delta_b \in \mathbb{Z}_{26}$ を与える $K_{\text{eff}}(i) = (K_{r(i)} + \Delta_{\text{blk}(i)}) \bmod 26$）を、二部グラフ $(r_c, p + b_c)$ 上のポテンシャル差 $x_r - y_b \equiv k_{\text{req}}(c) \pmod{26}$ へ帰着させた。
   - これにより、外層 $26^p \times 26^M$ 空間の枝刈り探索を一切行うことなく、**24回の整数加減算（$O(24)$ スタック演算）** で全 $26^{p+M}$ 空間の解存在有無を偽陰性ゼロで厳密判定し、未拘束ブロックが存在する場合は未知73字バイグラム対数尤度 `unk_ll` 上の座標上昇で厳密最良証人を再構成した。
2. **L1 キャッシュ固定 `u64` 64経路並列ビットセット交差（逆3段サンドイッチ `Part B`）**：
   - 出力側転置 `Trans2`（15,362 経路 ＝ 241 個の `u64` ワード）を 19.7 KB 単位のチャンク `r2_bits[w][m][v]` として L1 データキャッシュに固定し、入力側転置 `Trans1` が定める最重剰余クラス（$k \ge 3$）から順に 64 経路同時のビット積・ビット和を実行することで、23ジョブ × 2.36億ペア × `p = 2..12`（＋ホールドアウト `p = 2..5`）＝ **約 3,582 億 3層暗号族** を **52.11秒** で厳密走査した。

---

## 2. 小規模総当たりオラクル・陽性対照・独立再暗号化照合

実装は [solver.rs](solver.rs)・[run_experiment.py](run_experiment.py)、結果 JSON は [results.json](results.json) に保存されている（6スレッド、総実行時間 **139.75秒**）。

### 2.1 実行時小規模総当たりオラクル（20 / 20 PASS、0.002秒）
ミニチュア $N = 19$ 上で、(1) Model 4 重み付き Union-Find vs 全 $26^4 = 456,976$ 総当たり（8試行）、(2) Model 5 ブロック別 `{Vig, Beau, Var}` 切替 vs 全 $26^3 \times 3^3 = 474,552$ 総当たり（4試行）、(3) Model 3 `VALID_DELTAS` 25ビットマスク vs 全 $26^3 \times 25 = 439,400$ 総当たり（4試行）、(4) Part B `u64` 64並列ビット交差 vs `140 × 140` ペア直接総当たり（4条件、計 5,300万状態）の **全20件が 100% 完全一致** した。

### 2.2 盲検陽性対照（12 / 12 検出 = 100%、うち 9 / 12 が Top-1 で 97字完全一致）
| 陽性対照 ID | パート | 植込構成 | 植込族での生存数 | 盲検検出 | Top-1 平文一致 / ホールドアウト |
| --- | --- | --- | ---: | :---: | --- |
| `pos_A1_m4glob_welt24_kry_vig_p6` | A1 Model 4a | `Weltzeituhr 4×24+1, KRY Vig p=6` + 独立シフト | 14 | PASS | 厳密検出（非クリブ末尾1字ゲージ自由度、`unk_ll=-187.43`） |
| `pos_A2_m4loc_B15s4_std_var_p5` | A1 Model 4b | `B=15, s=4, STD Var p=5` + 局所独立シフト | 12 | PASS | 厳密検出（非クリブブロック自由度、`unk_ll=-182.71`） |
| `pos_A3_m5switch_sculp_kry_p7` | A1 Model 5 | `彫刻4行 [0,4,35,66,97], KRY p=7` + 演算切替 | 28 | PASS | **Top-1 97字完全一致**（`unk_ll=-179.16`） |
| `pos_A4_m1reset_st_amsco_B12_p6` | A2 Model 1 | `Sub→Trans, AMSCO, B=12 Reset, STD Beau p=6` | 9 | PASS | 厳密検出（`loc%6` 非クリブ剰余自由度、`unk_ll=-186.68`） |
| `pos_A5_m2phase_ts_col8_welt_p7` | A2 Model 2 | `Trans→Sub, Col w=8, Welt24 PhaseProg d=3, p=7` | 4 | PASS | **Top-1 97字完全一致**（`unk_ll=-184.15`） |
| `pos_A6_m3val_st_k3_sculp_p8` | A2 Model 3 | `Sub→Trans, K3二重回転, 彫刻4行 ValProg δ=17, p=8` | **1** | PASS | **一意特定・Top-1 97字完全一致**（`unk_ll=-183.08`） |
| `pos_A7_m4arb_ts_mysz_third_p6` | A2 Model 4 | `Trans→Sub, Myszkowski, 3分割 ArbShift, p=6` | 6 | PASS | **Top-1 97字完全一致**（`unk_ll=-170.20`） |
| `pos_A8_m5mode_st_rail_welt_p7` | A2 Model 5 | `Sub→Trans, RailFence, Welt24 ModeSwitch, p=7` | 2 | PASS | **Top-1 97字完全一致**（`unk_ll=-176.79`） |
| `pos_B1_revsand_amsco_kry_vig_p3_k3` | Part B | `AMSCO → KRY Vig(p=3) → K3二重回転` | **1** | PASS | **Top-1 完全一致・保留 `ENE` 13/13 完全予測！** |
| `pos_B2_revsand_phys_std_beau_p4_mysz` | Part B | `物理24面体 → STD Beau(p=4) → Myszkowski` | **1** | PASS | **Top-1 完全一致・保留 `ENE` 13/13 完全予測！** |
| `pos_B3_revsand_rail_kry_var_p8_grid` | Part B | `RailFence → KRY Var(p=8) → 格子渦巻` | **1** | PASS | **一意特定・Top-1 97字完全一致**（`unk_ll=-180.62`） |
| `pos_B4_revsand_kwcol_std_vig_p11_amsco` | Part B | `広幅KW列転置 → STD Vig(p=11) → AMSCO` | **1** | PASS | **一意特定・Top-1 97字完全一致**（`unk_ll=-186.97`） |

### 2.3 独立 Python 97字順方向再暗号化照合
全23ジョブから出力された全 **74 候補** を純粋 Python の独立順方向実装（`verify_hit_reencryption_py`）で97字すべて再暗号化し、**74 / 74 件すべて元の暗号文と完全一致** することを確認した。

---

## 3. K4 と陰性対照（文字度数保存シャッフル10本）の結果

| 検証パート・モデル範囲 | K4 厳密生存数 | シャッフル10本 厳密生存数 | 結論分類 |
| --- | ---: | --- | --- |
| **Part A1**：Model 4a/4b 任意独立ブロック値シフト（1,165分割 × `p = 2..12`） | **`0`** (`0 + 0`) | **10本すべて `0`** | **`exact`（厳密解なし）** |
| **Part A1**：Model 5 ブロック別 `{Vig, Beau, Var}` 切替（1,165分割 × `p = 2..12`） | **`0`** | **10本すべて `0`** | **`exact`（厳密解なし）** |
| **Part A2**：Models 1〜3（位相リセット・進行位相・進行値）× 105,982 経路 × 両順（`p = 2..10`） | **`0`** (`0 + 0 + 0`) | **10本すべて `0`** | **`exact`（厳密解なし）** |
| **Part A2**：Model 4 任意独立ブロック値シフト × 105,982 経路 × 両順（13分割 × `p = 2..8`） | **`0`** | **10本すべて `0`** | **`exact`（厳密解なし）** |
| **Part A2**：Model 5 ブロック別演算切替 × 105,982 経路 × 両順（13分割 × `p = 2..10`） | **`0`** | **10本すべて `0`** | **`exact`（厳密解なし）** |
| **Part B**：逆3段サンドイッチ $15,362^2 = 2.36 \times 10^8$ 組 × `p = 2..12`（155.8億族） | **`0`** (全11周期 `0`) | **10本すべて全周期 `0`** | **`exact`（厳密解なし）** |
| **Part B ホールドアウト**（`BC` 11字のみで選択 → `ENE` 13字採点、`p = 2..5`） | `p=2..4` は **`0`**、`p=5` の4件で最良 **`ENE 1/13`** (`unk_ll=-360.21`) | 各 `0〜2` 件生存、保留 `ENE` **`0〜2 / 13`** | 予測力ゼロ（24字全域で厳密排除済） |

- **保存された K4 Part B ホールドアウト（`BC` 11字のみ、`p = 5`）最上位候補（参考記録）**：
  - 設定：`B/HoldBC/KRYPTOS/Vig/p=5`、`route_id = 100101`、`route2_id = 45704`、鍵 `[1, 14, 15, 15, 4]`
  - `unk_ll = -360.212343`、`unk_ioc = 0.031963`、`bc_hits = 11/11`、**`ene_hits = 1/13`**
  - 復号文字列：`IXYLQZOQIQDZZUJKVUEKKOSCJMZCWYLBSFASJOFOXQTYPKNMPYRWOCENHDDRSCJBERLINCLOCKGLMJEFWTOZMSEXZXICHANTL`

---

## 4. 再生成手順

一時ディレクトリ（`%LOCALAPPDATA%\Temp\k4_h290_block_revsand_work`）内で Rust ソルバーをコンパイル・実行し、終了時に実行バイナリと一時ファイルを自動削除する。

```powershell
python experiments/block_reset_and_rev_sandwich_exact/run_experiment.py
```
