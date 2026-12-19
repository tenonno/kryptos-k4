# 3×3 アフィン可逆 Hill（任意共有秘密番号付け）の厳密パリティ網羅・`EAST` 寄与アブレーション・制約付き $\mathbb{Z}_{26}$ 検証および 2×2 独立監査レポート

- **作成日時（検証済み JST）**: `2026-12-07 10:20:46 +09:00`
- **実計算時間（壁時計と分離記載、`max_workers <= 2`, `OMP_NUM_THREADS=1`）**:
  - 2×2 独立パリティ証明書検証（48 クラス）＋完全盲検 26,208 行列陽性対照 2 件: `33.0 s`
  - 3×3 厳密オラクル（`A=6` 2,856 クラス）＋盲検 97 文字陽性対照 5 件＋事前凍結: `< 2 s`
  - 3×3 Real-K4 網羅（4,032 アフィン + 504 線形）＋全アブレーション＋20 件一致シャッフル（60 網羅走査）: `3.57 s`
  - 3×3 制約付き $\mathbb{Z}_{26}$ 検証（既知 20 アルファベット + 単項行列 31,104 件網羅 + ランダム 15,000 件プローブ）: `26.65 s`
- **作業ディレクトリ**: `experiments/published_matrix_followup/triples/`

---

## 1. エグゼクティブサマリー

本タスクでは、(1) 先行 2×2 結果の独立監査（群位数算術・ソース帰属確認・依存ゼロ独立パリティ証明書 48 件・真の完全盲検陽性対照）、および (2) Bauer–Link–Molle (2016) 系統の次段階である**「任意共有秘密番号付け $\pi: \Sigma \to \mathbb{Z}_{26}$（13/13 均等バランス）の下での直接 3×3 線形・アフィン可逆 Hill（全 3 オフセット `align ∈ {0, 1, 2}`）」**の事前凍結・厳密オラクル検証・`GL_3(F_2) × F_2^3` 完全網羅・`EAST1/EAST2` および 3 文字ブロック単位の直接アブレーション・一致シャッフル比較・制約付き $\mathbb{Z}_{26}$ 求解（および誠実な有界 `BOUNDED_UNKNOWN` 区分）を完了した。

主要な結論は以下の 5 点である。

1. **2×2 独立監査（算術・独立証明書・完全盲検陽性）の全項目合格**:
   - 群位数算術を公式および総当たりで再確認：$6! = 720$, $|\mathrm{GL}_2(\mathbb{Z}_2)| = 6$, $|\mathrm{GL}_2(\mathbb{Z}_3)| = 48$, $|\mathrm{GL}_2(\mathbb{Z}_6)| = 288$, $|\mathrm{GL}_2(\mathbb{Z}_{13})| = 26,208$, $|\mathrm{GL}_2(\mathbb{Z}_{26})| = 157,248$, $|\mathrm{GL}_3(\mathbb{Z}_2)| = 168$, $|\mathrm{GL}_3(\mathbb{Z}_{13})| = 2196 \times 2184 \times 2028 = 9,726,417,792$, $|\mathrm{GL}_3(\mathbb{Z}_{26})| = 1,634,038,189,056$。
   - 先行コードに一切依存しない独立検証器 [verify_2x2_audit_and_blind_positives.py](verify_2x2_audit_and_blind_positives.py) により、Real-K4 の Direct 2×2 アフィン全 48 クラス（`UNSAT_LINEAR` 28 件の `0 == 1` XOR 証明書 + `UNSAT_BALANCE` 20 件の厳密到達可能重み集合）を独立再現・検証済み。
   - **完全盲検陽性対照**（植込み行列 $A_{\text{true}}$ も秘密文字表 $\pi_{\text{true}}$ もソルバーへ一切渡さず全 26,208 行列を走査）にて、`linear_align0`・`affine_align1` の両方で未解決行列 `0`、真の $A_{\text{true}} \bmod 26$ を一意に完全復元（条件付け：K4 クリブ位置 `21..33, 63..73`、末端恒等規約、$\pi$ はアフィン/スケーリングゲージ同値類まで）。
2. **3×3 厳密パリティ網羅（`GL_3(F_2) × F_2^3` 全 `4,032` アフィン / `504` 線形クラス）の結果**:
   - Real-K4 ではアフィン全 `4,032` クラスのうち **`3,693/4,032 (91.59%)` をパリティのみで厳密排除（EXACT UNSAT）**（`align=0`: `1,264/1,344 (94.0%)` 排除・`80` 残存、`align=1`: `1,213/1,344 (90.3%)` 排除・`131` 残存、`align=2`: `1,216/1,344 (90.5%)` 排除・`128` 残存）。線形全 `504` クラスでは **`450/504 (89.29%)` を厳密排除**（残存 `8 / 21 / 25`）。
   - **パリティ残存は必須条件に過ぎず、証拠ではない**: 20 件の一致 K4 シャッフル（全 60 網羅走査）でも、中央値 `80.0 / 110.0 / 89.5` クラスが生存し（`0/20` シャッフルが 0 残存）、K4 の残存数（`80 / 131 / 128`）はランダム文字組成シャッフルのベースラインと完全に一致する。
3. **直接 Leave-One-Block-Out パリティアブレーション（両 `EAST` の寄与検証と後続特異性検証による撤回注記）**:
   - 本スクリプト単体では、`EAST1 (21..24)` や `EAST2 (30..33)` を除くと残存クラス数が増加した（例：`align=0` で `80 -> 732` / `80 -> 596`、両方除外で `80 -> 990`）。
   - **重要訂正（後続コンパニオン検証による撤回）**: 後続の事前凍結特異性検証（[companion/REPORT.md](companion/REPORT.md)）において、K4 クリブ内の全 18 連続 4 文字削除窓・全 21 非重複 4+4 ペア・50 件の組成保存シャッフル・反復平文対照と比較した結果、`EAST1`（6 位/18）・`EAST2`（4 位/18）・ペア（11 位/21＝中央値、多重検定制御済み $p = 0.471$ / $0.608$）は**全く特異ではない**ことが実証された。したがって、本節の単体アブレーションから `EAST` の統計的独立性・特異性・劇的寄与を推論する解釈を明示的に撤回する。
4. **制約付き $\mathbb{Z}_{26}$ 求解と誠実な有界 `BOUNDED_UNKNOWN` 区分**:
   - **厳密ゼロ（EXACT ZERO）**:
     - (A) Kryptos 関連 20 既知/キーワード文字表 × 全 3 オフセット（60 条件）: **`0/60`**（mod 2, mod 13, mod 26 すべて 0）。
     - (B) 単項（置換＋非零スケーリング）部分群 $A_{13} \in \mathrm{Mon}_3(\mathbb{F}_{13})$ 全 $6 \times 12^3 = 10,368$ 行列 × 任意秘密全単射 $\pi$ × 全 3 オフセット（計 `31,104` 行列、`unres = 0`）: **`0/31,104`**（厳密ゼロ）。
   - **誠実な有界 `BOUNDED_UNKNOWN`**:
     - $|\mathrm{GL}_3(\mathbb{F}_{13})| = 9,726,417,792 \approx 9.73 \times 10^9$ であるため、全 $\mathrm{GL}_3(\mathbb{F}_{13})$ の網羅証明は主張しない。ランダムプローブ 15,000 行列（各オフセット 5,000 件、全体の $1.54 \times 10^{-6}$）では `76.5%–90.2%` が $d_{\text{eff}} = 0$（自明定数のみ）であり `0/15,000` SAT であったが、パリティ残存 `339/4,032` クラス上の非単項・任意 $\pi_{13}$ 結合解の完全不存在は **`BOUNDED_UNKNOWN`** として誠実に留保する。

---

## 2. ソース帰属監査（一次資料で確認できた事項と二次出典の明確な分離）

- **Bauer, Link & Molle (2016)**, *James Sanborn’s Kryptos and the matrix encryption conjecture*, *Cryptologia* 40(6), 541–552, `doi:10.1080/01611194.2016.1141556`:
  - **一次アクセスで確認できた事項**: 書誌情報および出版社抄録（標準・`KRYPTOS` 等キーワード文字表および Lester Hill 1929 歴史的文字番号表を用いた 2×2 / 3×3 行列探索の報告、彫刻タブローの縦「HILL」への言及）。有料本編 PDF の細部（具体的全試行表・コード）は未取得であるため、本編未確認事項を断定しない。
- **Teseleanu (2020)**, IACR ePrint `2020/339` (*Cracking Matrix Modes of Operation with Goodness-of-Fit Statistics*):
  - **一次アクセスで確認できた事項**: ePrint 抄録（アフィン Hill および複数行列暗号利用モードに対する適合度統計を用いた暗号文単独攻撃の一般枠組み）。K4 への言及は動機付けとしての引用であり、Sanborn が CBC 等を用いたという主張ではない。
- **Alexis Rondeau Exp 116** (`alexisrondeau.me`):
  - 公開索引で F8 Hill 系統の存在を確認したが、固有 URL `0116-hill-matrix-then-the-table` 自体は現在アクセス不能であったため、タスク記載の「400 open vs 536 dead」等の数値は外部未検証のまま独自主張には転用せず、本レポートの主張はすべて当方リポジトリ内の再現可能コードと出力 JSON のみに基づく。
- **Richard Bean (2018)** ノート（2018/02/21）および HistoCrypt *Cryptodiagnosis of Kryptos K4*:
  - 公開抄録・要約により、2018 年 2 月に Hill 関連仮説を検討したのち、統計的置換検定に基づき 1 対 1 文字対応を重視して Gromark 等へ移行した経緯を確認。

---

## 3. 先行 2×2 結果の独立監査・証明書・完全盲検陽性対照

スクリプト: [verify_2x2_audit_and_blind_positives.py](verify_2x2_audit_and_blind_positives.py)、集計: [audit_2x2_summary.json](results/audit_2x2_summary.json)、全 48 証明書: [k4_2x2_independent_parity_certificates.json](results/k4_2x2_independent_parity_certificates.json)。

- **独立パリティ証明書（全 48 クラス = `align ∈ {0,1} × 6 × 4`）**:
  - `UNSAT_LINEAR` 28 件：元のクリブ方程式の XOR 和が全文字変数 $x_A \dots x_Z$ を消去し $0 \equiv 1 \pmod 2$ となることを独立検証（例：`align=0, A_2=[[0,1],[1,0]], b_2=(0,1)` は単一位置 `[63]` のみで矛盾；`b_2=(1,0)` は `[32]` のみで矛盾）。
  - `UNSAT_BALANCE` 20 件：$\mathbb{F}_2$ アフィン部分空間の直接全列挙により到達可能ハミング重み集合を算出し、全件で `13 ∉ achievable_weights` を確認（例：`align=0, A_2=[[0,1],[1,0]], b_2=(0,0)` の到達可能重みは `{0..5, 21..26}` のみ、`A_2=[[0,1],[1,1]], b_2=(0,0)` は `{0..5}` のみ）。
- **完全盲検 2×2 陽性対照（植込み $A_{\text{true}}$・$\pi_{\text{true}}$ 一切非供給）**:
  - `blind_pos_linear_align0`（`16.16 s`, 全 26,208 行列走査, `unres=0`）: 検証済み結合証人 1 件、復元 $A \bmod 26$ は 1 種類で **$A_{\text{true}}$ と完全一致**。
  - `blind_pos_affine_align1`（`15.97 s`, 全 26,208 行列走査, `unres=0`）: 検証済み結合証人 2 件（同一 $A_{\text{true}}$ のゲージ同値）、復元 $A \bmod 26$ は 1 種類で **$A_{\text{true}}$ と完全一致**。

---

## 4. 3×3 厳密オラクル・盲検植込み検証・事前凍結

コア実装: [hill3_parity_and_crt.py](hill3_parity_and_crt.py)、検証・凍結: [verify_3x3_oracle_and_freeze.py](verify_3x3_oracle_and_freeze.py)、結果: [oracle_3x3_verification.json](results/oracle_3x3_verification.json)、凍結プロトコル: [protocol_frozen.json](protocol_frozen.json)。

- **小アルファベット総当たりオラクル（`A = 6`, 均等 $\binom{6}{3}=20$ ビット列 × 全 168 $\mathrm{GL}_3(\mathbb{F}_2)$）**: `align=0`（線形 168 クラス）、`align=1`（アフィン 1,344 クラス）、`align=2`（アフィン 1,344 クラス）の全 2,856 クラスで均等解数が総当たりと **100% 完全一致**。
- **97 文字 $\mathbb{Z}_{26}$ 盲検植込み陽性（既知 `STD` 2 件 + 未知ランダム秘密番号付け 3 件、全 3 オフセット）**: 植込み行列・文字表を一切渡さず全 168 / 1,344 クラスを走査し、全 5/5 件で真の $(A_{2,\text{true}}, b_{2,\text{true}})$ が SAT 集合に含まれることおよび 97 文字往復一致を確認。

---

## 5. Real-K4 3×3 パリティ網羅・一致シャッフル比較・`EAST` アブレーション

実行スクリプト: [run_3x3_parity_and_ablation.py](run_3x3_parity_and_ablation.py)、統合結果: [k4_3x3_parity_and_controls_summary.json](results/k4_3x3_parity_and_controls_summary.json)、アブレーション詳細: [k4_3x3_parity_ablation.json](results/k4_3x3_parity_ablation.json)。

### 5.1 Real-K4 `GL_3(F_2) × F_2^3` 網羅 vs 20 件一致シャッフル

| オフセット | Real-K4 アフィン SAT / 1,344 (`LIN_UNSAT` / `BAL_UNSAT`, 均等解総数) | アフィン厳密排除率 | Real-K4 線形 SAT / 168 | 一致シャッフル 20 件 アフィン SAT 中央値 [最小..最大]（0 件数） |
|---|---:|---:|---:|---:|
| `align = 0` | **`80` / 1,344** (`909` / `355`, `tot_bal = 376`) | **94.05%** | `8` / 168 (`95.2%` 排除) | `80.0` [`27`..`263`] (`0/20`) |
| `align = 1` | **`131` / 1,344** (`913` / `300`, `tot_bal = 836`) | **90.25%** | `21` / 168 (`87.5%` 排除) | `110.0` [`21`..`175`] (`0/20`) |
| `align = 2` | **`128` / 1,344** (`934` / `282`, `tot_bal = 938`) | **90.48%** | `25` / 168 (`85.1%` 排除) | `89.5` [`20`..`194`] (`0/20`) |
| **合計** | **`339` / 4,032** (`2,756` / `937`, `tot_bal = 2,150`) | **91.59%** | `54` / 504 (`89.3%` 排除) | K4 はシャッフル分布中央付近（統計的異常なし） |

### 5.2 直接 Leave-One-Block-Out パリティアブレーション（`EAST1` / `EAST2` の寄与）

| アブレーション条件 | 残存クリブ数 | `align=0` アフィン SAT (均等解数) | `align=1` アフィン SAT (均等解数) | `align=2` アフィン SAT (均等解数) |
|---|---:|---:|---:|---:|
| **`full_24`（基準）** | 24 | **`80` (`376`)** | **`131` (`836`)** | **`128` (`938`)** |
| `leave_out_EAST1_21_24` | 20 | `732` (`9,968`) | `629` (`11,066`) | `428` (`11,272`) |
| `leave_out_EAST2_30_33` | 20 | `596` (`10,630`) | `714` (`12,886`) | `552` (`13,332`) |
| `leave_out_BOTH_EAST` | 16 | `990` (`175,998`) | `1,009` (`217,696`) | `866` (`208,150`) |
| `leave_out_NORTH_25_29` | 19 | `842` (`19,860`) | `586` (`22,834`) | `736` (`21,634`) |
| `leave_out_BC_63_73` (`ENE` のみ) | 13 | `1,004` (`1,590,952`) | `1,056` (`1,414,680`) | `823` (`1,496,238`) |
| `leave_out_ENE_21_33` (`BC` のみ) | 11 | `1,248` (`6,717,368`) | `1,138` (`6,595,144`) | `1,144` (`6,680,040`) |

3 文字ブロック単位の leave-one-block-out（全オフセット計 28 ブロック）でも、`align=0` では `EAS [21..23]`（`80 -> 514`, 1 位）および `EAS [30..32]`（`80 -> 376`）、`align=1` では `AST [31..33]`（`131 -> 546`, 1 位）および `AST [22..24]`（`131 -> 528`, 2 位）が上位となったが、後続の事前凍結特異性検証（[companion/REPORT.md](companion/REPORT.md)）により、これは 4 式削除および反復平文による一般的代数効果の範囲内であり、`EAST` 固有の特異性・独立性ではないことが確認されている。

---

## 6. 制約付き $\mathbb{Z}_{26}$ 求解および誠実な有界 `BOUNDED_UNKNOWN` 区分

実行スクリプト: [run_3x3_constrained_z26.py](run_3x3_constrained_z26.py)、結果: [k4_3x3_constrained_z26.json](results/k4_3x3_constrained_z26.json)。

| 検証サブファミリー（Real-K4 3×3 アフィン Hill） | 検証規模 | 未解決 (`unres`) | SAT 件数 | 判定ステータス |
|---|---|---:|---:|---|
| **(A) 既知・Kryptos 関連 20 文字表 × 全 3 オフセット** | `60` 条件（厳密 CRT） | `0` | **`0`** | **EXACT ZERO** |
| **(B) 単項行列部分群 $\mathrm{Mon}_3(\mathbb{F}_{13})$ × 任意秘密 $\pi$ × 全 3 オフセット** | `31,104` 行列（`10,368 × 3`） | `0` | **`0`** | **EXACT ZERO** |
| **(C) 一般 $\mathrm{GL}_3(\mathbb{F}_{13})$ ランダムプローブ（5,000 × 3 オフセット）** | `15,000` / `9,726,417,792` ($1.54 \times 10^{-6}$) | `0` | `0` (`d_eff=0`: `76.5%–90.2%`) | **BOUNDED_UNKNOWN**（網羅証明ではない） |

**最強のスコープ付き結論**:
- Direct 3×3 アフィン可逆 Hill × 任意共有秘密全単射 $\pi$ に対し、全 `4,032` パリティクラスのうち **`3,693` クラス（91.59%）は厳密排除済み**、さらに全 20 既知文字表および全 `31,104` 単項行列部分群は **$\mathbb{Z}_{26}$ 厳密ゼロ**である。
- 残存する **`339` パリティクラス（8.41%）**は一致シャッフルの中央値（`~80–110`/オフセット）と完全に同水準であり、ランダム $\mathrm{GL}_3(\mathbb{F}_{13})$ プローブでも `76.5%–90.2%` が自明定数のみ（$d_{\text{eff}}=0$）で `0/15,000` SAT であるが、$|\mathrm{GL}_3(\mathbb{F}_{13})| \approx 9.73 \times 10^9$ の全数走査は未実施であるため、これら 339 パリティクラス上の非単項・任意 $\pi_{13}$ 結合解の不存在は **`BOUNDED_UNKNOWN`** として誠実に報告する。

---

## 7. 再現コマンドおよび生成物一覧

```powershell
$env:OMP_NUM_THREADS='1'
python experiments/published_matrix_followup/triples/verify_2x2_audit_and_blind_positives.py
python experiments/published_matrix_followup/triples/verify_3x3_oracle_and_freeze.py
python experiments/published_matrix_followup/triples/run_3x3_parity_and_ablation.py
python experiments/published_matrix_followup/triples/run_3x3_constrained_z26.py
```

- 2×2 独立監査: [verify_2x2_audit_and_blind_positives.py](verify_2x2_audit_and_blind_positives.py) / [audit_2x2_summary.json](results/audit_2x2_summary.json) / [k4_2x2_independent_parity_certificates.json](results/k4_2x2_independent_parity_certificates.json)
- 3×3 コア・オラクル・事前凍結: [hill3_parity_and_crt.py](hill3_parity_and_crt.py) / [verify_3x3_oracle_and_freeze.py](verify_3x3_oracle_and_freeze.py) / [oracle_3x3_verification.json](results/oracle_3x3_verification.json) / [protocol_frozen.json](protocol_frozen.json)
- 3×3 パリティ網羅・アブレーション・シャッフル: [run_3x3_parity_and_ablation.py](run_3x3_parity_and_ablation.py) / [k4_3x3_parity_and_controls_summary.json](results/k4_3x3_parity_and_controls_summary.json) / [k4_3x3_parity_ablation.json](results/k4_3x3_parity_ablation.json)
- 3×3 制約付き $\mathbb{Z}_{26}$ 解析: [run_3x3_constrained_z26.py](run_3x3_constrained_z26.py) / [k4_3x3_constrained_z26.json](results/k4_3x3_constrained_z26.json)
