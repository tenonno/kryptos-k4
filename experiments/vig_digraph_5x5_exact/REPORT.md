# H296 実験報告：短周期外層多表換字 `p = 2..7` × 全 $25!$ 任意 `5×5` Playfair / Four-Square 盤面（`H61` 厳密閉鎖）および キーワード `5×5` 複字換字 3種 × 105,982 経路転置バンク 厳密検証

## 先頭要約（新規解読文字と前提）

- **新しく読めた K4 の未知文字**：**0字**（位置：なし）
- **成立に必要な仮定と結論分類**：
  1. **Part A1（`exact` — 証明した範囲で解なし、`H61` Playfair 完全厳密閉鎖）**：
     内層任意 `5×5` Playfair（全 $25! \approx 1.551 \times 10^{25}$ 盤面、焼きなまし・上位件数切り捨て一切なし）→ 外層周期多表換字（`{STD, KRYPTOS}` × `{Vig, Beau, Var}` × `offset ∈ {0, 1}`）において、
     - 非クリブ除外文字 **全13種** `{D, F, G, J, M, P, Q, U, V, W, X, Y, Z}` × **`p = 2..7`**（最大 $26^7 \times 25! \approx 1.246 \times 10^{35}$ 状態/構成）で **K4 の厳密生存解 `0` 件**（`[0, 0, 0, 0, 0, 0]`）。
     - クリブ内文字除外 **全13種** `{A, B, C, E, H, I, K, L, N, O, R, S, T}`（＝全26除外文字 `A..Z` 網羅）× **`p = 2..5`** でも **K4 の厳密生存解 `0` 件**（`[0, 0, 0, 0]`）。
  2. **Part A2（`p = 2, 3, 5` は `exact` 解なし、`p = 4` は `statistical` — 対照と区別不能）**：
     内層任意 `5×5` Four-Square（`TL = BR ∈ {STD, KRYPTOS}`、右上 `TR`・左下 `BL` 全 $(25!)^2 \approx 2.406 \times 10^{50}$ 盤面対）→ 外層周期 `p = 2..5`（非クリブ除外文字13種 × `offset ∈ {0, 1}` × 6演算）において、
     - `p = 2, 3, 5` は K4 で **厳密解 `0` 件**。
     - `p = 4` は2盤面の過剰自由度により K4 で `144` 外層鍵がセル単射を充足したが、全生存解（切り捨てゼロ）の未知73字最良バイグラム対数尤度 `unk_ll = -315.051` は度数保存シャッフル10本（平均 `249.0` 件生存、生存7本中5本が `-290.079`〜`-310.553` で K4 を上回る）の雑音分布内に完全に埋没した。
  3. **Part B（`exact` — 証明した範囲で解なし）**：
     作品関連キーワード `5×5` 複字換字（`J → I` 統合：B1 Playfair 96種、B2 水平・垂直 Two-Square 2,048種、B3 `STD`/`KRY` Four-Square 2,048種 ＝ 計 **4,192 複字換字器**）× 古典転置 **105,982 経路バンク** × 両適用順（`Digraph → Trans`, `Trans → Digraph`）× `offset ∈ {0, 1}`（1ジョブあたり **1,777,106,176 構成**）は、B1・B2・B3 すべてで **K4 の厳密生存解 `0` 件**、さらに B1 片側ホールドアウト（`BERLINCLOCK` 11字のみで選択）でも **生存解 `0` 件**であった。
  4. **レジストリ `evidence` 分類**：**`mixed`**（Part A1 全域 `p = 2..7`・Part A2 `p = 2, 3, 5`・Part B 全17.77億構成＋ホールドアウトが厳密解なし `exact`、Part A2 `p = 4` 過剰自由度生存解がシャッフル対照と統計的区別不能 `statistical`）。

---

## 1. 背景と検証アルゴリズム（[SPEC.md](SPEC.md) 対応）

先行実験 `H61`（[../h61_rust_vig_playfair/src/main.rs](../h61_rust_vig_playfair/src/main.rs)）は `Inner 5×5 Playfair / Four-Square → Outer PolySub (p = 2..7)` を対象としたが、`p = 2..4` でも必要条件フィルタ通過後に 3,000 ステップの焼きなまし（`fast_playfair_crib_sa`）と上位 256 件切り捨てを用いており、`p = 5..7` は完全に焼きなまし（8再試行 × 30万ステップ、`heuristic_search`）のみであった。

本実験（`H296`、[solver.rs](solver.rs)・[run_experiment.py](run_experiment.py)）では、以下の偽陰性ゼロ厳密ソルバーを構築した：

1. **スタック専用・対称性破壊付き厳密 `M×M` Playfair 盤面CSPソルバー（`solve_playfair_board_csp`）**：
   - 25通りの巡回平行移動 `(dr, dc)` 対称性を最大 Rook 次数記号のセル `(0, 0)` 固定により無損失で破壊する。
   - Rook グラフ $K_5 \square K_5$ の次数上限（$\le 8$）・共通近傍上限（$\le 3$）・完全複字単射・反転定理（`(a, b) = (d, c) ⇒ Enc(a, b) = rev(Enc(c, d))`）に加え、交差対角 `(p0, c1)` および `(p1, c0)` が同一行に置かれた際に Rectangle と Same-Col が同時に不可能となり **Same-Row の単一セルへ一意確定する交差対角同行定理** を含む6規則の単位伝播＋MRV探索を100%スタック配列上で実行する。
2. **外層周期鍵ビットマスク探索＋予算付き単調部分木枝刈り（`solve_outer_period_exact`）**：
   - 97文字全域（48ペア＋未ペア1字）の除外文字非出現制約・クリブ不動点禁止・隣接剰余列間の無重複複字マスク `pf_adj`（隣接2列上の複数クリブペアに対する2ペア盤面CSP事前検査を含む）を構築する。
   - `p >= 6` の内部深さ `r`（確定クリブペア数 $\ge 6$）では、探索木を100%網羅して `Ok(None)` を証明した場合のみ枝刈りし、予算到達 `Err(())` では決して枝刈りしない **偽陰性ゼロ予算付き部分木CSP** を適用し、葉 `r == p` では全13クリブペア（完全11＋境界半複字2）に対して無制限の厳密盤面CSPを実行する。
3. **増分 Four-Square 単射・行/列ドメイン探索（Part A2）および 二重ハッシュ結合（Part B）**：
   - Part A2 は各深さ `r` で `TR` / `BL` のセル単射と境界半複字の行/列ビットマスク制約を増分伝播し、生存した全解を切り捨てゼロで未知73字採点する。
   - Part B は `Digraph → Trans` を4文字暗号複字バケット（$26^4 = 456,976$ バケット）、`Trans → Digraph` を `(route[21..24])` 逆転置インデックス（ホールドアウトは `(route[63..66])`）で結合し、23ジョブ × 17.77億構成（計約408.7億構成）を **0.05秒** で厳密走査した。

---

## 2. 小規模総当たりオラクル・陽性対照・陰性対照・独立再暗号化照合

実行結果の詳細は [results.json](results.json) に保存されている（6スレッド、総実行時間 **406.89秒**）。

### 2.1 実行時小規模総当たりオラクル（36 / 36 PASS、0.069秒）
- ミニチュア **`3×3` Playfair（9文字 `A..I`、全 $9! = 362,880$ 盤面）** 上で、同行折り返し（`c0 == p1`, `c1 == p0`）・同列・長方形・境界半複字・充足不能摂動を含む **32試行** について、`solve_playfair_board_csp` の判定結果および部分集合単調性・予算付き `solve_playfair_board_csp_inner(..., max_nodes=4)` の偽陰性ゼロ性が、全 362,880 盤面の直接総当たりと **100% 一致** することを確認した。
- ミニチュア $N = 17$（10文字 `A..J`、`J` 除外、外層 `p = 2` 全 $10^2 = 100$ 外層鍵 × 全 $9! = 362,880$ `3×3` 盤面 ＝ **36,288,000 状態/条件** × `offset ∈ {0, 1}` × `{Vig, Beau}` ＝ **4条件**）でも直接総当たりと完全一致を確認した。

### 2.2 盲検陽性対照（12 / 12 検出 = 100%）
| 陽性対照 ID | パート | 設定 | 植込設定での厳密生存数 | 盲検検出 | Top-1 完全一致（またはホールドアウト） |
| --- | --- | --- | ---: | :---: | --- |
| `pos_A1_pf_std_vig_p4_off0_omitJ` | Part A1 | `p=4, off=0, omit=J, STD Vig` + ランダム $25!$ 盤面 | 3 | PASS | Top-1 97字完全一致（`unk_ll = -195.69`） |
| `pos_A2_pf_kry_beau_p5_off1_omitQ` | Part A1 | `p=5, off=1, omit=Q, KRY Beau` + ランダム $25!$ 盤面 | 4 | PASS | 厳密外層鍵検出（自由セル未拘束により `unk_ll = -217.00`） |
| `pos_A3_pf_std_var_p6_off0_omitZ` | Part A1 | `p=6, off=0, omit=Z, STD Var` + ランダム $25!$ 盤面 | 2 | PASS | Top-1 97字完全一致（`unk_ll = -191.68`） |
| `pos_A4_pf_kry_vig_p7_off1_omitJ` | Part A1 | `p=7, off=1, omit=J, KRY Vig` + ランダム $25!$ 盤面 | **1** | PASS | $8.03 \times 10^9$ 外層鍵から植込外層鍵を一意特定 |
| `pos_A5_fs_std_beau_p4_off0_omitJ` | Part A2 | `p=4, off=0, omit=J, STD Beau` + Four-Square | 2,610 | PASS | 検出（`unk_ll = -236.57`） |
| `pos_A6_fs_kry_var_p5_off1_omitX` | Part A2 | `p=5, off=1, omit=X, KRY Var` + Four-Square | 666 | PASS | 検出（`unk_ll = -264.65`） |
| `pos_B1_pf_dt_off0_PALIMPSEST` | Part B1 | `Playfair(PALIMPSEST) → AMSCO` | 3 | PASS | Top-1 97字完全一致（`unk_ll = -188.26`） |
| `pos_B2_pf_td_off1_WELTZEITUHR` | Part B1 | `K3二重回転転置 → Playfair(WELTZEITUHR)` | 1 | PASS | Top-1 完全一致・**保留 `ENE` 13/13 完全予測！** |
| `pos_B3_twosqH_dt_off0_KRYPTOS_BERLINCLOCK` | Part B2 | `TwoSqHoriz → Myszkowski` | 1 | PASS | Top-1 97字完全一致（`unk_ll = -190.12`） |
| `pos_B4_twosqV_td_off1_ABSCISSA_SHADOW` | Part B2 | `物理24転置 → TwoSqVert` | 1 | PASS | Top-1 97字完全一致（`unk_ll = -184.78`） |
| `pos_B5_foursqSTD_dt_off1_SANBORN_SCHEIDT` | Part B3 | `FourSqSTD → RailFence` | 1 | PASS | Top-1 97字完全一致（`unk_ll = -180.62`） |
| `pos_B6_foursqKRY_td_off0_CARTER_TUTANKHAMUN` | Part B3 | `列転置 w=8 → FourSqKRY` | 12 | PASS | Top-8 内97字完全一致（列順序同値解、`unk_ll = -184.02`） |

### 2.3 独立 Python 97字順方向再暗号化照合
- 全23ジョブから返却された全 **128 候補** について、純粋 Python の独立順方向実装（`verify_hit_reencryption_py`）で97文字すべてを再暗号化し、**128 / 128 件すべて元の暗号文と完全一致** することを確認した。

---

## 3. K4 と陰性対照（文字度数保存シャッフル10本）の比較結果

| 検証パート・範囲 | K4 厳密生存数 | シャッフル10本 厳密生存数 | 判定・分類 |
| --- | ---: | --- | --- |
| **Part A1**：全 $25!$ Playfair × 外層 `p = 2..7`（非クリブ除外13文字） | **`0`** (`[0,0,0,0,0,0]`) | **10本すべて `0`** | **`exact`（厳密解なし）** |
| **Part A1**：全 $25!$ Playfair × 外層 `p = 2..5`（クリブ内除外13文字＝全26文字網羅） | **`0`** (`[0,0,0,0]`) | **10本すべて `0`** | **`exact`（厳密解なし）** |
| **Part A2**：全 $(25!)^2$ Four-Square × 外層 `p = 2, 3, 5`（非クリブ除外13文字） | **`0`** (`p=2:0, p=3:0, p=5:0`) | `p=2,3` は全 `0`、`p=5` は `0`〜`702` | **`exact`（K4 で厳密解なし）** |
| **Part A2**：全 $(25!)^2$ Four-Square × 外層 `p = 4`（非クリブ除外13文字） | `144`（最良 `unk_ll = -315.051`） | 全体平均 `249.0` 件、生存7本中5本が `-290.08`〜`-310.55` で K4 を上回る | **`statistical`（対照と区別不能）** |
| **Part B1**：キーワード Playfair 96種 × 105,982 経路（4,070万構成） | **`0`** | **10本すべて `0`** | **`exact`（厳密解なし）** |
| **Part B1 ホールドアウト**（`BC` 11字のみで選択 → `ENE` 13字採点） | **`0`** | **10本すべて `0`** | **`exact`（`BC` 単独でも解なし）** |
| **Part B2**：キーワード Two-Square 2,048種 × 105,982 経路（8.68億構成） | **`0`** | **10本すべて `0`** | **`exact`（厳密解なし）** |
| **Part B3**：キーワード Four-Square 2,048種 × 105,982 経路（8.68億構成） | **`0`** | **10本すべて `0`** | **`exact`（厳密解なし）** |

- **保存された K4 Part A2（`p = 4`）最上位候補（過剰自由度雑音解の記録）**：
  - 設定：`A2_FS/STD/Beau/p=4/off=0/omit=G/merge=A`、外層鍵 `[8, 5, 10, 1]`
  - `TR` 盤面：`EKZATBJCDMFUPLHIRNQOSVWXY`、`BL` 盤面：`AOTBRICVSDWEFPHKJNMQLUXYZ`
  - `unk_ll = -315.051353`、`unk_ioc = 0.039193`
  - 復号文字列：`MMATUESSJXUTNUZSADFBFEASTNORTHEASTVIJUMRDNWQCFMJIPTHWZTYCOSEVBHBERLINCLOCKSKNFMOLNTVEYEOFVEMCFTAR`（シャッフル対照の最良群 `-290.08`〜`-310.55` を下回る一様雑音）。

---

## 4. 再生成手順

一時ディレクトリ（`%LOCALAPPDATA%\Temp\k4_h289_digraph_exact_work`）内で Rust ソルバーを自動コンパイル・実行し、終了後にバイナリと一時ファイルを自動削除する。

```powershell
python experiments/vig_digraph_5x5_exact/run_experiment.py
```
