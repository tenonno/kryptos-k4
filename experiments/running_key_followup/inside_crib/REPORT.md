# クリブ内部リスタート許容・完全無条件マルチリスタート共有鍵モデル検証および K1 反実仮想レポート

- **作成日時（検証済み JST）**: `2026-12-07 09:57:48 +09:00`
- **実計算時間（壁時計と分離記載）**:
  - 盲検ベンチマーク 168 試行（`max_workers=2`, `OMP_NUM_THREADS=1`）: `50.0 s`
  - 事前凍結 Real-K4 単一リプレイ + 30 件一致シャッフル（全 3 暗号モード）: `0.9 s`
- **作業ディレクトリ**: `experiments/running_key_followup/inside_crib/`
- **厳密オラクル検証**: `all_checks_passed = true`（総当たり最大誤差 `3.553e-15`、全 729 暗号文確率和 `1.000000000000`）

---

## 1. エグゼクティブサマリー

本タスクでは、(A) 前回レポート（`interrupted_key/REPORT.md`）に残っていた K1 の文字位置・解釈・条件付けの明記をペア反実仮想実験で解決し、(B) 訓練クリブ `BERLINCLOCK`（`63..73`）の**内部ギャップ（`64..73` の 10 箇所）でのリスタートを禁止しない完全無条件マルチリスタート共有鍵モデル（`H_UNCOND`）**を新規設計・厳密オラクル検証・事前凍結ベンチマーク・単一 Real-K4 リプレイまで完了した。

主要な結論は以下の 4 点である。

1. **K1 ペア反実仮想による `'Q'` 彫刻表記の因果的確認**:
   - K1 の文字 `'Q'` の実位置は **0-based `56` / 1-based `57`**（文脈 `EOFIQLUSION`）であり、`restart_pos_post[55] = 0.98985` は遷移 `54 -> 55` の直後の文字 `'I'`（0-based `55`）に付与されていた。
   - `IQLUSION -> ILLUSION` へ置換し実鍵 `PALIMPSEST` で再暗号化したペア反実仮想では、**`P(R=0)` が `0.00006 -> 0.94244` へ急上昇し、`pos 55` ピークは完全消失（`< 0.017`）**した。前回レポートの記述も「彫刻表記（inscribed spelling）」へ統一し、位置表記と `H_MULTIRESET` の 0-内部リスタート条件付けを明記した（[interrupted_key/REPORT.md](../interrupted_key/REPORT.md)）。
2. **完全無条件モデル `H_UNCOND` は「クリブ無傷時の検出力損失ほぼゼロ」と「クリブ内部リスタートの完全救済」を両立**:
   - `BC` 内部にリスタートが実際には起きない完全無条件試行（`uncond_eng_key__0_in_bc`, `n=18`）において、`H_UNCOND_anch_eng` と従来モデル `H_CLEAN_BC_MRA` の対数周辺尤度差（オッカムコスト）の中央値は **`-0.325 nats`** に過ぎず（理論値 `10 * ln(1 - 0.04) = -0.408 nats` に整合）、3 クラス分類精度（`17/18 = 94.4%`）の劣化はゼロであった。
   - 一方、`BC` 内部にリスタートが自然発生した試行（`uncond_eng_key__ge1_in_bc`, `n=6`）では、従来モデル `H_CLEAN_BC_MRA` が **`0/6 (0%)`（`ENE Top-1 = 10.26%`）**へ崩壊したのに対し、`H_UNCOND_free_eng` は **`6/6 (100%)`（`ENE Top-1 = 100.0%`）**へ完全救済した。故意に 1 回・2 回の内部リスタートを挿入した感度検証群でも `H_CLEAN_BC_MRA` の `0/24`・`0/24` に対し、`H_UNCOND_free_eng` は **`23/24 (95.8%)`**・**`23/24 (95.8%)`**、`ENE Top-1` **`98.72%`**・**`99.68%`**、内部リスタート厳密位置特定再現率 **`100.0%`** を達成した。
3. **1 文字暗号文置換（`per_1ct_sub_in_bc`）との識別境界という重要な限界を発見**:
   - 外部ランニングキー（`external_rk`）および一致シャッフル（`null_shuffle`）への偽陽性は **`0/24`・`0/24`（0%）**であった。
   - しかし、リスタート 0 回の周期暗号の `BC` 内部 1 文字のみをランダム置換した対照群 `per_1ct_sub_in_bc` では、**`18/24` が代数的に実行可能となり、`8/24 (33.3%)` が `H_PER` と誤判定**された（`ENE Top-1 = 60.26%`, `ECE = 0.3661`）。単一のクリブ内誤記・置換が「偽の内部リスタート」で吸収され得る点は、内部リスタート許容モデルの明確な識別境界である。
4. **事前凍結後の単一 Real-K4 リプレイ結果（試験族 `p ∈ {5, 6, 7, 8}, r_in_max ≤ 2` に厳密限定）**:
   - Vigenere / Variant Beaufort / Beaufort の全 3 モードにおいて、`BERLINCLOCK` 内部に最大 2 回のリスタートを許容しても、**衝突なしの内部軌跡は `0` 件（`feasible_trajectories = 0`, `skipped_high_u_trajectories = 0`）**であり、100% 厳密な代数的実行不能（`ln BF = -∞`）であった。30 件の一致 K4 シャッフルでも全 3 モード `0/30` 実行可能であった。
   - **厳密なスコープ限定**: 本結果は `p ∈ {5, 6, 7, 8}` かつ `BC` 内部リスタート `≤ 2` 回の共有鍵周期リスタート族に厳密に限定される。`p ≥ 9`、内部リスタート `≥ 3` 回、鍵切替（別鍵への遷移）、転置・ホモフォニック・非周期暗号を否定するものではない。

---

## 2. Part 1: K1 歴史的対照ペア反実仮想と前回レポート改訂

スクリプト: [k1_counterfactual.py](k1_counterfactual.py)、結果: [k1_counterfactual.json](results/k1_counterfactual.json)。

- K1 平文（Kryptos 彫刻表記）における `'Q'` の実インデックスを検証したところ、**0-based `56` / 1-based `57`**（前後文脈 `EOFIQLUSION`）であった。
- `restart_pos_post[i]` は「遷移 `i-1 -> i` でリスタートが起きた事後確率」を位置 `i`（遷移後の文字）に付与する定義であり、K1 彫刻表記の `pos 55` ピーク（`0.98985`）は `'Q'` の直前の文字 `'I'`（0-based `55`）に位置していた。

| K1 対照条件（実鍵 `PALIMPSEST`, `p=10`） | `ln BF vs H_NULL [nats]` | `P(R=0 \| C, BC)` | `P(R=1)` | `P(R=2)` | 最大リスタート位置と事後確率 |
|---|---:|---:|---:|---:|---|
| 彫刻表記（`IQLUSION`, `'Q'` @ 0-idx `56`） | `+116.298` | `0.00006` | `0.94816` | `0.05079` | `pos 55 ('I')`: `0.98985` |
| **ペア反実仮想（`ILLUSION`, `'L'` @ 0-idx `56`）** | **`+122.404`** | **`0.94244`** | `0.05633` | `0.00122` | 最大 `0.017`（`pos 55` ピーク完全消失） |
| 低頻度対照 A（`ILLUSION` + `'Q'` @ 0-idx `15`） | `+117.163` | `0.00039` | `0.33875` | `0.65011` | `pos 9`: `0.656`, `pos 20`: `0.656`（挟み込み） |
| 低頻度対照 B（`ILLUSION` + `'Z'` @ 0-idx `45`） | `+121.622` | `0.94244` | `0.05633` | `0.00122` | 最大 `0.017`（リスタート誘発なし） |

この結果により、K1 の `pos 55` ピークが「彫刻表記 `IQLUSION` の `'Q'` に伴う低確率バイグラム遷移」をモデルが擬似リスタートで回避した現象であることが因果的に確定した。

---

## 3. Part 2: 完全無条件モデル `H_UNCOND` の定式化と厳密オラクル検証

実装: [inside_crib_models.py](inside_crib_models.py)

### 3.1 数学的定式化

長さ `N`、周期 `p`、最大総リスタート回数 `R_max`、クリブ `BC`（開始位置 `bc_start = 63`, 長さ `L = 11`）内部での最大リスタート回数 `r_in_max ≤ R_max`、ハザード率 `λ = 0.04` に対し、以下を厳密に周辺化する。

1. **内部軌跡の全列挙と無損失衝突枝刈り**:
   - `BC` 内の開始位相 `s ∈ {0..p-1}` と内部リスタート位置集合 `B ⊆ {bc_start+1 .. bc_end-1}`（`|B| ≤ r_in_max`）のうち、位相 `φ = p - 1` からの非可観測（縮退）リスタートを厳密に除外した全有効軌跡 `(s, B, φ_{0..L-1})` を列挙する。
   - 各位置 `j` の暗号文・平文ペアから一意に定まる鍵文字 `k̂_j` が、同一位相スロット `φ_j` 上で矛盾する軌跡を**無損失で枝刈り**する。
2. **未観測鍵スロットの厳密周辺化**:
   - 生き残った軌跡で `BC` がカバーした鍵位相集合を `S_cov`、未観測スロット数を `u = p - |S_cov|` とする。
   - `u ≤ u_max_exact`（本実験では `u_max_exact = 2`、すなわち最大 `26^2 = 676` 通り）の全鍵補完 `k ∈ Σ^u` を厳密に列挙し、バッチベクトル化 `(p · (R_max + 1))` 状態 HMM（前方・後方アルゴリズム）で全スケジュール `1..N-1` を厳密周辺化する。
   - 鍵事前分布は英語バイグラム事前（`english`）と一様事前（`uniform`）の両方を実装。開始位相は固定（`anchored_start=True`, `φ_0 = 0`）と一様自由（`anchored_start=False`, `φ_0 ~ Uniform(0..p-1)`）の両方を実装。
   - `u > u_max_exact` により省略された軌跡数は `skipped_high_u_trajectories` として全試行で厳密記録し、厳密解（`skipped == 0`）と厳密下界（`skipped > 0`）を常時区別する。
3. **無条件ハザード重みと正規化**:
   - `BC` 内部を含む全ステップ `1..N-1` で同一の未条件化ハザード重み（リスタート可能状態 `φ ≠ p - 1` かつ `r < R_max` では継続 `1 - λ` / リスタート `λ`、不能状態では継続 `1`）を適用する。これにより、任意の鍵・開始位相・スケジュール分布に対して `∑_{C ∈ Σ^N} P(C | BC) = 1` が厳密に成り立つ。

### 3.2 小アルファベット厳密オラクル検証

スクリプト: [verify_inside_crib_oracle.py](verify_inside_crib_oracle.py)、結果: [inside_crib_oracle_verification.json](results/inside_crib_oracle_verification.json)。

- **テスト 1（総当たり照合）**: `A = 4, N = 8, bc_start = 4, bc_len = 3, p = 3, R_max = 2, r_in_max = 2, u_max_exact = 3` の 12 条件（3 暗号モード × `anchored ∈ {True, False}` × `key_prior ∈ {english, uniform}`）で、全鍵・全スケジュール・全平文の総当たりと照合。
  - `max_log_p_err = 3.553e-15`
  - `max_restart_count_post_err = 4.580e-16`
  - `max_restart_pos_post_err_including_inside_BC = 1.443e-15`
  - `max_marginal_err = 6.661e-16`
- **テスト 2（全暗号文確率正規化）**: `A = 3, N = 6` の全 `3^6 = 729` 暗号文上で `∑_C P(C | BC)` を厳密合算。
  - `anchored = True`: **`1.000000000000`**
  - `anchored = False`: **`1.000000000000`**

---

## 4. 事前凍結ベンチマーク設計

生成・凍結スクリプト: [generate_and_freeze.py](generate_and_freeze.py)、凍結プロトコル: [protocol_frozen.json](protocol_frozen.json)。

- **コーパス独立性**: `audit/corpus_manifest.json` の未知平文著者 24 名 × 未知鍵著者 24 名（訓練 LM 8 著者と完全非重複）から、既存の全実験オフセットと非重複の新鮮位置（`0.53`）を抽出。
- **事前凍結 SHA-256**:
  - `dataset/public_bc_only.tsv`: `b2c93f9f8f992895148e285000df202827e083195f8f9b9aa4090042afd87180`（推論ランナーは本ファイルのみ参照し、`truth.json` および `ENE` には一切アクセスしない）
  - `dataset/truth.json`: `4abfce8ad2d9f686b072c786bc35909232cddc8c8334a7fd3a18a1e38d3d3a24`（評価時にハッシュ一致を自動検証済み: `hashes_verified = true`）
- **7 実験群 × 24 独立クラスタ = 168 試行**（周期 `p ∈ {5, 6, 7, 8}` 各 6 クラスタ、半数 `anchored_true = True` / 半数 `False`）：
  1. `uncond_eng_key` (24): 完全無条件生成（`λ=0.04, R_max=4`、クリブ除外なし、英語鍵）。自然発生により 6/24 が `BC` 内部リスタートを含む。
  2. `uncond_rand_key` (24): 同上の完全無条件生成、ただし一様ランダム鍵（非英語鍵感度）。自然発生により 6/24 が `BC` 内部リスタートを含む。
  3. `inside_bc_1reset_eng` (24): `BC` 内部（`64..73`）に厳密に 1 回の可観測リスタートを保証 + 外部は自然発生（英語鍵）。
  4. `inside_bc_2reset_eng` (24): `BC` 内部に厳密に 2 回の可観測リスタートを保証 + 外部は自然発生（英語鍵、`u = p - |S_cov|` 増加時の識別性検証）。
  5. `per_1ct_sub_in_bc` (24): リスタート 0 回、ただし `BC` 内部（`63..73`）の 1 文字のみ暗号文をランダム置換（1 文字誤り vs 内部リスタート対照）。
  6. `external_rk` (24): 未知著者による外部英語ランニングキー。
  7. `null_shuffle` (24): `external_rk` 暗号文の文字組成一致シャッフル。

---

## 5. ベンチマーク評価結果

評価スクリプト: [evaluate_inside_crib_benchmark.py](evaluate_inside_crib_benchmark.py)、全集計 JSON: [evaluation_summary.json](results/evaluation_summary.json)。

### 5.1 7 群全体比較：`H_CLEAN_BC_MRA`（従来） vs `H_UNCOND`（今回）

| 実験群 (`n=24`) | 実行可能 (`CLEAN` / `UNCOND`) | 厳密試行 (`skip_u=0`) | 平均 `ln BF vs NULL [nats]` (`UNCOND_fe` / `UNCOND_au` / `RK`) | 3 値分類 `H_PER` (`CLEAN` / `UNCOND_ae` / `UNCOND_au` / `UNCOND_fe`) | メニュー選択 `ENE Top-1` (`CLEAN` -> `UNCOND_fe`) | `UNCOND_fe` `ENE` NLL / ECE |
|---|---:|---:|---:|---:|---:|---:|
| `uncond_eng_key` | 19 / **24** | 18/24 (skip 23) | `+33.11` / `+26.53` / `-26.40` | 17 / **23** / 22 / **23** | 72.1% -> **96.2%** | `0.0109` / `0.0097` |
| `uncond_rand_key` | 20 / **24** | 19/24 (skip 21) | `+18.33` / **`+27.16`** / `-60.46` | 17 / 21 / 22 / **23** | 73.1% -> **96.2%** | `0.0041` / `0.0039` |
| `inside_bc_1reset_eng` | 5 / **24** | 22/24 (skip 2) | `+31.69` / `+19.87` / `-25.94` | 0 / 21 / 19 / **23** | 9.3% -> **94.6%** | `0.0185` / `0.0093` |
| `inside_bc_2reset_eng` | 0 / **24** | 20/24 (skip 5) | `+30.97` / `+20.96` / `-26.57` | 0 / 22 / 22 / **23** | 9.3% -> **95.8%** | `0.0051` / `0.0034` |
| `per_1ct_sub_in_bc` | 4 / 18 | 24/24 (skip 0) | `-34.43` / `-44.07` / `-27.90` | 4 / **8** / 7 / **8** | 22.1% -> 37.8% | `6.8846` / `0.3661` |
| `external_rk` | 0 / 1 | 24/24 (skip 0) | `-114.48` / `-122.86` / `-25.53` | **0 / 0 / 0 / 0** | 9.3% -> 9.3% | `26.568` / `0.7692` |
| `null_shuffle` | 0 / 0 | 24/24 (skip 0) | `N/A` / `N/A` / `-59.13` | **0 / 0 / 0 / 0** | N/A | N/A |

- **鍵事前分布の効果**: `uncond_eng_key` では英語鍵事前（`+30.92`）が一様鍵事前（`+26.53`）を `+4.38 nats` 上回り、逆に `uncond_rand_key` では一様鍵事前（`+27.16`）が英語鍵事前（`+15.84`）を **`+11.32 nats`** 上回った。
- **開始位相の自由度**: 半数が `anchored_true = False` である本ベンチマークでは、`H_UNCOND_free_eng` が全 4 周期群で `23/24 (95.8%)` を達成し、固定開始の `H_UNCOND_anch_eng`（21–23/24）より一貫して高精度かつ低誤警報であった。

### 5.2 完全無条件群の層別：クリブ無傷 (`0_in_bc`) vs 自然発生 (`ge1_in_bc`)

| 層別サブセット | `n` | 実行可能 (`CLEAN` / `UNCOND_fe`) | オッカム差中央値 (`UNCOND - CLEAN`) | 3 値分類 `H_PER` (`CLEAN` -> `UNCOND_fe`) | メニュー `ENE Top-1` (`CLEAN` -> `UNCOND_fe`) |
|---|---:|---:|---:|---:|---:|
| `uncond_eng_key` (`0_in_bc`) | 18 | 18 / 18 | **`-0.325 nats`** | 17/18 -> **17/18** | 92.74% -> **94.87%** |
| `uncond_eng_key` (`ge1_in_bc`) | 6 | 1 / **6** | `+69.000 nats` | **0/6 -> 6/6 (100%)** | **10.26% -> 100.0%** |
| `uncond_rand_key` (`0_in_bc`) | 18 | 18 / 18 | **`-0.304 nats`** | 17/18 -> **17/18** | 94.87% -> **94.87%** |
| `uncond_rand_key` (`ge1_in_bc`) | 6 | 2 / **6** | `+81.193 nats` | **0/6 -> 6/6 (100%)** | **7.69% -> 100.0%** |

`BC` 内部にリスタートが存在しない場合はオッカムコストわずか `~0.3 nats` で検出力を一切損なわず、内部リスタートが自然発生した全 12 試行（英語鍵 6 + ランダム鍵 6）を **`0/12 -> 12/12 (100%)`** 救済した。

### 5.3 カバー位相数 `|S_cov|` および未観測鍵スロット数 `u = p - |S_cov|` による層別

`inside_bc_1reset_eng` + `inside_bc_2reset_eng`（計 48 試行、`H_UNCOND_free_eng`）：

| 層別キー | `n` | 実行可能 | `H_PER` 正分類 | 平均 `ln BF vs NULL [nats]` | `ENE Top-1` | `ENE Top-5` | `ENE NLL [nats]` | `ENE ECE` | 内部リスタート厳密再現率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `u = 0` (`|S_cov| = p`) | 35 | 35 | 33/35 (94.3%) | `+31.241` | `99.12%` | `100.0%` | `0.0134` | `0.0070` | **`100.0%`** |
| `u = 1` (`|S_cov| = p - 1`) | 9 | 9 | **9/9 (100%)** | `+33.689` | `99.15%` | `100.0%` | `0.0111` | `0.0065` | **`100.0%`** |
| `u = 2` (`|S_cov| = p - 2`) | 4 | 4 | **4/4 (100%)** | `+26.796` | **`100.0%`** | `100.0%` | `0.0001` | `0.0001` | **`100.0%`** |
| `S_cov = 5` | 16 | 16 | 16/16 (100%) | `+36.797` | `98.56%` | `100.0%` | `0.0189` | `0.0106` | `100.0%` |
| `S_cov = 6` | 15 | 15 | 15/15 (100%) | `+28.034` | `100.0%` | `100.0%` | `0.0016` | `0.0015` | `100.0%` |
| `S_cov = 7` | 11 | 11 | 9/11 (81.8%) | `+26.064` | `98.60%` | `100.0%` | `0.0220` | `0.0103` | `100.0%` |
| `S_cov = 8` | 6 | 6 | 6/6 (100%) | `+34.645` | `100.0%` | `100.0%` | `0.0000` | `0.0000` | `100.0%` |

`u = 2`（2 つの鍵文字が `BC` 内で完全に未観測）であっても、残り 86 文字の暗号文に対する厳密周辺化（`26^2 = 676` 通り全積算）により、未観測鍵文字が英語バイグラム構造からほぼ一意に逆推定され、`ENE Top-1 = 100.0%`・`NLL = 0.0001` を達成した。

### 5.4 変化点位置特定（`exact` vs `±1`、クリブ内 vs クリブ外）

`H_UNCOND_free_eng` における真のリスタート位置の検出再現率（事後確率 `≥ 0.5`）：

| 実験群 | クリブ内 (`64..73`) `exact` / `±1` | クリブ外 (`1..63, 74..96`) `exact` / `±1` | 誤警報（真位置から `>1` 離れて `≥ 0.5`） |
|---|---:|---:|---:|
| `uncond_eng_key` | **100.0% / 100.0%** (`7/7`) | `90.6%` / `93.8%` (`64` 箇所) | **`0`** |
| `uncond_rand_key` | **100.0% / 100.0%** (`7/7`) | `83.9%` / `94.6%` (`56` 箇所) | `2` |
| `inside_bc_1reset_eng` | **100.0% / 100.0%** (`24/24`) | `94.0%` / `96.0%` (`50` 箇所) | `1` |
| `inside_bc_2reset_eng` | **100.0% / 100.0%** (`48/48`) | `73.0%` / `75.7%` (`37` 箇所) | **`0`** |
| `per_1ct_sub_in_bc`（対照） | N/A（真リスタート 0） | N/A（真リスタート 0） | **`58`（偽リスタート吸収）** |

- 真のリスタート群ではクリブ内部の厳密位置特定が **86/86 = 100.0%**、クリブ外でも `±1` で 75.7%–96.0% と極めて高い。
- 一方、`per_1ct_sub_in_bc` では 1 文字の暗号文誤記を吸収するために平均 3.2 箇所の偽リスタート（計 58 誤警報、`mean P(R_in ≥ 1) = 0.778`）が発生した。これは「クリブ内の単一誤記・転記ミス」と「クリブ内部リスタート」が部分的に競合することを示す重要な知見である。

---

## 6. 事前凍結後の単一 Real-K4 リプレイ vs 30 件一致シャッフル

結果ファイル: [k4_frozen_replay.json](results/k4_frozen_replay.json)。
`protocol_frozen.json` の事前凍結完了後、同一の厳密パイプラインを Real-K4（1 回限り）および文字組成一致 K4 シャッフル 30 件へ適用した。

| 暗号モード | Real-K4 `H_CLEAN_BC_MRA` | Real-K4 `H_UNCOND` (`p=5..8, r_in≤2`) 実行可能軌跡 / `skip_u` | Real-K4 `H_UNCOND` `ln BF vs NULL` | 一致シャッフル 30 件 `H_UNCOND` 実行可能数 | Real-K4 `H_RK` `ln BF vs NULL [nats]` | シャッフル 30 件 `H_RK` 中央値 / 最大値（K4 勝数） |
|---|---:|---:|---:|---:|---:|---:|
| `vigenere` | 実行不能 | **`0` / `0`（完全厳密）** | `-∞`（実行不能） | `0/30` | `-45.642` | `-60.487` / `-46.279` (`30/30`) |
| `variant` | 実行不能 | **`0` / `0`（完全厳密）** | `-∞`（実行不能） | `0/30` | `-72.947` | `-59.552` / `-38.188` (`4/30`) |
| `beaufort` | 実行不能 | **`0` / `0`（完全厳密）** | `-∞`（実行不能） | `0/30` | `-49.238` | `-58.466` / `-46.855` (`28/30`) |

- **Real-K4 に関する厳密な解釈**:
  1. `p ∈ {5, 6, 7, 8}` かつ `BERLINCLOCK` 内部リスタート最大 2 回（`r_in_max = 2`）の共有鍵周期リスタート族では、Vigenere / Variant Beaufort / Beaufort の全 3 モード・`anchored / free` 両条件・`english / uniform` 両鍵事前において、**衝突なしの内部軌跡が 0 件かつ未観測省略軌跡も 0 件**であった。すなわち近似誤差ゼロで代数的に実行不能である。
  2. Real-K4 の `H_RK` 対数ベイズ因子は全モードで依然として強い負値（`-45.64` 〜 `-72.95 nats`）であり、`H_NULL` に大きく劣る（Vigenere でシャッフル 30/30 を上回るのは、K4 が完全ランダムではなく未知の構造を持つ可能性と整合するが、命名済みメニュー上の事後確率を絶対確率と解釈してはならない）。
  3. **スコープ外（本結果で否定されない仮説）**: 周期 `p ≥ 9`、クリブ内部 3 回以上のリスタート、リスタート時の別鍵への切替、転置層との複合、および非周期暗号全般。

---

## 7. 再現手順および生成物一覧

```powershell
$env:OMP_NUM_THREADS='1'
python experiments/running_key_followup/inside_crib/k1_counterfactual.py
python experiments/running_key_followup/inside_crib/verify_inside_crib_oracle.py
python experiments/running_key_followup/inside_crib/generate_and_freeze.py
python experiments/running_key_followup/inside_crib/run_inside_crib_benchmark.py
python experiments/running_key_followup/inside_crib/evaluate_inside_crib_benchmark.py
```

- モデル実装: [inside_crib_models.py](inside_crib_models.py)
- K1 反実仮想: [k1_counterfactual.py](k1_counterfactual.py) / [k1_counterfactual.json](results/k1_counterfactual.json)
- 厳密オラクル検証: [verify_inside_crib_oracle.py](verify_inside_crib_oracle.py) / [inside_crib_oracle_verification.json](results/inside_crib_oracle_verification.json)
- 事前凍結プロトコル: [protocol_frozen.json](protocol_frozen.json)
- 盲検データセット: [public_bc_only.tsv](dataset/public_bc_only.tsv) / [truth.json](dataset/truth.json)
- 推論・評価結果: [blinded_predictions.jsonl](results/blinded_predictions.jsonl) / [k4_frozen_replay.json](results/k4_frozen_replay.json) / [evaluation_summary.json](results/evaluation_summary.json)
- 改訂済み前回レポート: [interrupted_key/REPORT.md](../interrupted_key/REPORT.md)
