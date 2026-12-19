# K4 転置先行ランニングキー（`trans_then_rk`）非局所2言語制約の厳密 VE・SMC 検証レポート（`sparse_routes`）

- **実施日時**: 2026-12-07 09:05–09:30 JST（実測計算時間: グラフ幅監査 `0.59 s` + VE検証 `0.41 s` + SMC検証 `1.18 s` + Stage 1 厳密 VE `134.74 s` + Stage 2 広幅 SMC `955.57 s` = 計 `1,092.49 s`（約18分12秒）、スレッド上限 `<= 2`、ピーク RAM `< 50 MB`）
- **ディレクトリ範囲**: `experiments/running_key_followup/sparse_routes/` のみ（既存ディレクトリ・レジストリ無変更、外部公開なし）
- **結論（Executive Verdict）**:
  1. **全44 `trans_then_rk` マップの誘導幅上界を完全分類**: 物理/K3 カタログの全44マップ（22無向トポロジー × 正逆鍵）のうち、**8マップ（64モデル）は `no_crib` / `bc_clamped` / `joint_clamped` すべてで誘導幅上界 $w \le 2$（最大クリーク `0.13 MB`）** であり厳密変数消去（VE）で完全に解ける一方、残り **36マップ（288モデル）は `bc_clamped` で $w \in [4, 16]$**（`w=4`: 14, `w=5`: 12, `w=6..8`: 6, `w=14..16`: 4）であった。
  2. **非局所2言語構造は疎ルート検出力を鍵単独モデルから有意に倍増させる**:
     - **厳密 VE 層（`w <= 2`, 64モデル, `N=160` バランス陽性）**: 2テキスト厳密 VE（Order-1）は連言検出力 **`78.1% (125/160)`** で同次数鍵単独 `55.0% (88/160)` を **`+23.1%`（McNemar `p = 1.0e-06`）** 上回った（モデル正答率 `93.1%`）。
     - **広幅 SMC 層（`w = 4..16`, 288モデル, `N=72` 全36マップ各2件バランス陽性）**: 2テキスト SMC（Order-1）は `q99` 連言検出力 **`41.7% (30/72)`**（モデル正答率 `56.9%`、ランク `AUC = 0.834`）となり、同条件の鍵単独 Order-1 **`16.7% (12/72)`（`p = 4.0e-05`）** および鍵単独 Order-2 **`20.8% (15/72)`（`p = 0.0041`、ランク `AUC = 0.762`）** を大きく上回った。特に `w = 6..8` 層では鍵単独 Order-2 が `0/12 (0.0%)` だったのに対し、2テキスト SMC は `4/12 (33.3%)`（モデル正答率 `50.0%`）を達成した。
     - 一方、最広幅 **`w = 14..16`（`k3_plain_window/*/fwd` 4マップ）では SMC・鍵単独とも `0/8 (0.0%)`** であり、11+13文字では識別不能領域として明示し、K4 スコアを除外根拠として扱わない。
  3. **実 K4 評価（統計的非検出であり数学的除外ではない）**:
     - **厳密 VE `w <= 2`（64モデル, `N=320` シャッフル）**: 最上位 `ragged_4_31x3/row_snake_tb/fwd|trans_then_rk|rev STD/beau`、`log2 P(C, BC) = -500.78`（`p_rank = 0.5171`）、`log2 P(ENE | C, BC) = -66.59`（`p_holdout = 0.2243`）、厳密周辺平文予測 `0/13`（`4.642 b/c`）。同一入力への独立 SMC 検算（`Np=1024, R=6`）は **`-500.79`（差 `0.01 bits`, `MCSE = 0.137`）** で完全整合。
     - **広幅 SMC `w = 4..16`（288モデル, `Np=1024, R=6`, `N=80` シャッフル）**: **263/288 が数値的解決済み**（`MCSE <= 1.5` かつ `min_ESS >= 25`）、**25/288 を `numerically_unresolved` と明記**。最上位 `k3_plain_window/last97/inv|trans_then_rk|fwd STD/var`（`w <= 8`, 解決済み）は `BC = -492.19`（`p_rank = 0.2346`）、`ENE | C, BC = -95.55`（`p_holdout = 0.9630`）で非検出。独立高粒子再検算（`Np=2048, R=8`）は `BC = -493.30`（`MCSE = 0.594`, `min_ESS = 140`）で整合。

---

## 1. グラフ誘導幅上界の監査と検証（Step 1–3）

[graph_complexity.py](graph_complexity.py) / [graph_complexity.json](graph_complexity.json) により、全44 `trans_then_rk` マップ（22無向トポロジー）の誘導幅上界（min-fill / min-degree による構成的上界；最小木幅の証明ではない）を3レジーム別個に計測した：

| 誘導幅上界（`bc_clamped`） | マップ数 (/44) | モデル数 (/352) | 代表ルート群 | 最大クリーク (`f64`) | 推論手法 |
|---|---:|---:|---|---:|---|
| **`w <= 2`** | **8** | **64** | `ragged_4_31x3/{row_lr_bt/fwd, row_lr_bt/inv, row_rl_tb/fwd, row_snake_tb/fwd}` | `0.13 MB` | **厳密 VE (`exact_ve.py`)** |
| `w <= 4` | 14 | 112 | `ragged_4_31x3/col_* /fwd` + `col_snake_lr/inv` | `90.65 MB` | 局所近傍 SMC (`smc_estimator.py`) |
| `w <= 5` | 12 | 96 | `ragged_4_31x3/col_* /inv` + `k3_cipher_window/first97/inv` | `2.36 GB` | 局所近傍 SMC |
| `w <= 6..8` | 6 | 48 | `k3_cipher_window/first97/fwd`, `k3_plain_window/{first,last}97/inv` | `61 GB–41 TB` | 局所近傍 SMC |
| `w <= 14..16` | 4 | 32 | `k3_plain_window/{first,last}97/fwd` | `> 10^{16} MB` | SMC（識別不能域として明記） |

- **厳密 VE 検証**（[exact_ve_verification.json](exact_ve_verification.json)）: トイ閉路置換（$A=3, N=6$, `w=2` & `w=3`, 729状態全探索）で `log2 Z` 最大誤差 `3.55e-15`・周辺確率最大誤差 `2.22e-16`；直接 $N=97$ 全8モデル×正逆鍵で `two_text_dp` と最大誤差 `2.27e-13`（非対称反転差 `3.991 bits`）。
- **SMC 強制近似検証**（[smc_validation.json](smc_validation.json)）: 厳密 `w <= 2` 全8マップへ SMC（`Np=512, R=4`）を適用し、厳密 VE との中央値誤差 **`0.27 bits`**（最大 `1.22 bits`、`MCSE 0.19–0.75`、`min_ESS 50–93`、`8/8` 解決）を確認。ゼロ重み粒子は提案分布の正値性により構造的に発生しない。

---

## 2. Stage 1 & Stage 2: バランス検出力・鍵単独対比較・幅別最悪性能

`TRAIN_EN`（6冊）で Order-1 定常連鎖を訓練し、`POWER_EVAL`（3冊、完全非重複）から異著者 `(PT, Key)` ペアを生成して独立較正シャッフルと LOO FPR で評価した（[stage1_exact_w2_results.json](stage1_exact_w2_results.json) / [stage2_wide_smc_results.json](stage2_wide_smc_results.json)）。

### 2.1 2テキスト推論 vs 鍵単独 `gap_model`（同一暗号文対比較、`q99` 連言ゲート）

| 層（モデル数） | 陽性分母 / 較正・評価シャッフル | 2テキスト推論 TPR (正答率, `AUC_rank`) | 鍵単独 Order-1 TPR (McNemar $p$) | 鍵単独 Order-2 TPR (McNemar $p$) | 独立評価シャッフル連言通過 |
|---|---|---|---|---|---|
| 厳密 VE `w <= 2` (64) | `160` (20/map) / `160` + `160` | **`78.1% (125/160)`** (`93.1%`, `0.988`) | `55.0% (88/160)` (`p=1.0e-06`) | `88.1% (141/160)` (`p=0.0139`) | `0/160` (LOO `0/160`) |
| 広幅 SMC `w = 4..16` (288) | `72` (2/map) / `40` + `40` | **`41.7% (30/72)`** (`56.9%`, `0.834`) | `16.7% (12/72)` (`p=4.0e-05`) | `20.8% (15/72)` (`p=0.0041`) | `0/40` (LOO `0/40`) |

### 2.2 広幅 SMC 層の誘導幅別性能（最悪ケース分析）

| 誘導幅バケット | 陽性数 (`n`) | 2テキスト SMC `q99` 連言 TPR (正答率) | 鍵単独 Order-2 `q99` 連言 TPR | SMC 平均 `MCSE` [bits] | 識別可否 |
|---|---:|---:|---:|---:|---|
| `w = 4` (14マップ) | 28 | **`50.0% (14/28)`** (`64.3%`) | `35.7% (10/28)` | `0.59` | 中程度検出力あり |
| `w = 5` (12マップ) | 24 | **`50.0% (12/24)`** (`66.7%`) | `20.8% (5/24)` | `0.64` | 中程度検出力あり（鍵単独の2.4倍） |
| `w = 6..8` (6マップ) | 12 | **`33.3% (4/12)`** (`50.0%`) | `0.0% (0/12)` | `1.57` | 低〜中検出力（鍵単独は0%） |
| **`w = 14..16` (4マップ)** | **8** | **`0.0% (0/8)`** (`12.5%`) | **`0.0% (0/8)`** | **`1.50`** | **識別不能（除外主張不可）** |

---

## 3. 実 K4 評価（事前凍結後・同一入力独立検算付き）

- **厳密 VE `w <= 2`（64モデル、`N=320` シャッフル）**:
  - 最上位: `ragged_4_31x3/row_snake_tb/fwd|trans_then_rk|rev STD/beau`、`log2 P(C) = -455.44`, `log2 P(C, BC) = -500.78`（`p_rank = 0.5171`）、`log2 P(ENE | C, BC) = -66.59`（`p_holdout = 0.2243`）、厳密周辺 `ENE` `Top-1 = 0/13`（`4.642 b/c`）→ **統計的非検出**。
  - 独立 SMC 検算（`Np=1024, R=6`）: `-500.79`（差 `0.01 bits`, `MCSE = 0.137`）。
- **広幅 SMC `w = 4..16`（288モデル、`Np=1024, R=6`、`N=80` シャッフル）**:
  - 解決状況: **263/288 が数値的解決済み**、**25/288 が `numerically_unresolved`**。上位5モデルはいずれも解決済み（`MCSE 0.195–0.825`, `min_ESS 85.4–148.2`）。
  - 最上位: `k3_plain_window/last97/inv|trans_then_rk|fwd STD/var`（`w <= 8`）、`BC = -492.19`（`p_rank = 0.2346`）、`ENE | C, BC = -95.55`（`p_holdout = 0.9630`）→ **統計的非検出**。
  - 独立高粒子再検算（`Np=2048, R=8`, 別シード）: `BC = -493.30`（`MCSE = 0.594`, `min_ESS = 140`, 解決済み）。

---

## 4. 再現コマンドと限界

```powershell
python experiments/running_key_followup/sparse_routes/graph_complexity.py
python experiments/running_key_followup/sparse_routes/test_exact_ve.py
python experiments/running_key_followup/sparse_routes/smc_estimator.py
python experiments/running_key_followup/sparse_routes/stage1_exact_ttr_benchmark.py
python experiments/running_key_followup/sparse_routes/stage2_wide_smc_benchmark.py
```

- **限界と統計的非検出 vs 数学的除外の区別**: (1) 厳密 VE（`w <= 2`）および広幅 SMC（`w = 4..8`）の結果はいずれも当該検出力（`78.1%` / `33.3%–50.0%`）のもとでの **統計的非検出** であり、数学的除外ではない。(2) `w = 14..16`（4マップ）および実 K4 で `numerically_unresolved` となった 25/288 モデルについては検出力・精度ともに不十分であり、除外根拠として用いてはならない。(3) 本実装は Order-1 非局所2言語連鎖を対象としており、高次 Order-2 非局所モデル（状態空間 $676$）の広幅ルートへの拡張は計算量制約から未実施である。
