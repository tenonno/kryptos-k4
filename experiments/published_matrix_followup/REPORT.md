# 公開行列暗号仮説（秘密文字番号付け・2×2 アフィン Hill および Teseleanu 行列 CBC）の厳密代数検証レポート

- **作成日時（検証済み JST）**: `2026-12-07 10:12:54 +09:00`
- **実計算時間（壁時計と分離記載）**:
  - 既知アルファベット対照 24 条件 + Real-K4 8 条件（Direct 4 + Hill-CBC 4）+ 一致 K4 シャッフル 10 件 × 2 アライメント = 計 28 網羅 `GL_2(Z_13)` 走査（`max_workers=2`, `OMP_NUM_THREADS=1`）: **`242.7 s`**
- **作業ディレクトリ**: `experiments/published_matrix_followup/`
- **厳密オラクル検証**: `all_checks_passed = true`（小合成法 `Z_6 = Z_2 × Z_3` 全 `720` 全単射 × 全 `288` 可逆行列総当たりと 100% 完全一致、周辺整合・結合不能例を総当たり検証済み、未知特殊文字表による 97 文字 `Z_26` 合成陽性 6 件（Direct 3 + CBC 3）を完全復元・往復検証済み）

---

## 1. エグゼクティブサマリー

本実験は、公開先行研究（Bauer–Link–Molle 2016、Teseleanu 2020、Rondeau Exp 116、Bean 2018）および本リポジトリ内の既存 Hill 検証（`H04/H23/H45/H54/H73/goal_lab`）に残されていた未検証の盲点——**「平文・暗号文で同一の任意秘密文字番号付け全単射 $\pi: \Sigma \to \mathbb{Z}_{26}$（全 $26! \approx 4.03 \times 10^{26}$ 通り）の下での直接 2×2 線形・アフィン Hill 暗号」**および二次検証としての**「Teseleanu (2020) 行列モードに基づく 2×2 線形・アフィン Hill-CBC（任意秘密全単射 $\pi$ および任意 $\mathrm{IV} \in \mathbb{Z}_{26}^2$）」**——に対し、近似や確率探索を一切用いず **100% 厳密かつ網羅的な代数求解・排除**を実施したものである。

※ 本レポートは公開仮説の厳密検証プロトコル（**我々の実験プロトコル**）の報告であり、K4 が実際に Hill 暗号または現代的ブロック暗号モード（CBC 等）を用いていることを示唆するものではない。

主要な結論は以下の 4 点である。

1. **主要対象（Direct 2×2 線形・アフィン Hill × 任意秘密全単射 $\pi: \Sigma \to \mathbb{Z}_{26}$）は Real-K4 上で二重に厳密排除（厳密解 0 件、未解決行列 0 件）**:
   - 両ペアアライメント（`align ∈ {0, 1}`）、線形（$b=0$）および任意定数シフトのアフィン（$b \in \mathbb{Z}_{26}^2$）の**全 4 条件**において：
     - **mod 2 必要条件（パリティ均等 13/13・$\mathrm{GL}_2(\mathbb{Z}_2)$ 全 6 行列 × シフト全 4 通り = 24 クラス）のみで全滅（`0/24` SAT）**：アフィン `align=0`・`align=1` ともに線形矛盾 `14` クラス（最小 1 式 XOR 衝突証明書付き）＋パリティ均等不能 `10` クラス。線形は全 `6/6` が線形整合しつつパリティ均等不能（`UNSAT_BALANCE`）であり、厳密な 13/13 均等条件の不可欠性を実証した。
     - **mod 13（$\mathrm{GL}_2(\mathbb{Z}_{13})$ 全 `26,208` 可逆行列、多重度 2 制約）でも独立に全滅（`0/26,208` SAT、`unres = 0`、100.00% ランク網羅）**。
     - 結果として、全 $26! \times 157,248 \times 676 \approx 4.29 \times 10^{34}$ 通りの鍵空間（両アライメント合計 $8.58 \times 10^{34}$ 通り）に解は**厳密に 0 件**である。
2. **二次対象（Teseleanu 2020 行列連鎖: 2×2 線形・アフィン Hill-CBC × 任意秘密全単射 $\pi$ × 任意 $\mathrm{IV}$）も Real-K4 上で厳密排除（厳密解 0 件、未解決行列 0 件）**:
   - 復号方向 $P_t \equiv A C_t - C_{t-1} + b \pmod{26}$ を用いることで、全 24 クリブ位置（ブロック番号 $t \ge 10$）において $\mathrm{IV}$ が厳密消去され、$\pi$ に関する線形系が成立する。
   - `cbc_linear_align1`（`1/6` SAT mod 2）および `cbc_affine_align1`（`2/24` SAT mod 2）では **mod 2 フィルタ単体では排除不能**であったが、$\mathrm{GL}_2(\mathbb{Z}_{13})$ 全 `26,208` 行列の厳密走査により **`0/26,208` SAT（`unres = 0`, 100.00% 網羅）**が証明され、結合 $\mathbb{Z}_{26}$ 解は全 4 条件で**厳密に 0 件**となった。
3. **既知アルファベット対照（`STD`, `KRYPTOS`, `HILL` × Direct / Hill-CBC × 線形 / アフィン × `align 0,1` = 24 条件）**:
   - 全 24 条件すべてで mod 2・mod 13・mod 26 いずれも**厳密に 0 件**（既存 `H04` の Direct 結果と完全整合し、Hill-CBC へ厳密拡張）。
4. **一致 K4 シャッフル 10 件 × 2 アライメント（計 20 網羅走査）による較正と「周辺整合・結合不能」の実規模実証**:
   - 一致シャッフルでは `align=0` の 6/10、`align=1` の 8/10 が mod 2 を通過し、さらに `shuf01 (align=1)`（mod 2: 4 クラス SAT, mod 13: 1 行列 SAT）および `shuf08 (align=1)`（mod 2: 5 クラス SAT, mod 13: 2 行列 SAT）は **mod 2 と mod 13 が独立に同時充足しつつ、CRT 結合全単射は 0 件**となった。全 20 走査で結合 $\mathbb{Z}_{26}$ 証人は **0 件（`unres = 0`）**であり、24 クリブは任意秘密文字表に対しても過決定であることを実証した。

---

## 2. ソース・根拠マトリクス（先行研究・既存実装・我々のプロトコルの区別）

| 出典 / 実装 | アクセス状況・種別 | 歴史的位置づけ・主張区分 | 検証対象スコープ | 本実験との差分（盲点の解消） |
|---|---|---|---|---|
| **Bauer, Link & Molle (2016)**, *Cryptologia* 40(6), 541–552, `doi:10.1080/01611194.2016.1141556` | 書誌・抄録・引用確認済み（有料本編は未取得） | **原仮説（Original Conjecture）**: 彫刻タブロー縦読み「HILL」や構造観察に基づく K4 行列暗号仮説の提起 | 標準・キーワード（`KRYPTOS` 等）・Lester Hill 1929 歴史的番号表での 2×2 / 3×3 Hill 総当たり | 固定・既知文字番号表に限定。任意秘密全単射 $\pi$ の網羅排除は未実施 |
| **Teseleanu (2020)**, IACR ePrint `2020/339` (*Cracking Matrix Modes of Operation with Goodness-of-Fit Statistics*) | ePrint 抄録・関連書誌確認済み（暗号文単独攻撃論文） | **今後の方向性・一般暗号解析（Stated Future Direction / General Analysis）**: アフィン Hill および行列暗号利用モード（CBC 等）への拡張 | 統計的適合度による暗号文単独攻撃の一般枠組み（K4 仮説を動機として引用） | **我々の二次テスト**として 2×2 行列 Hill-CBC を厳密代数化（Sanborn が現代的連鎖モードを用いた証拠ではない） |
| **Alexis Rondeau Exp 116** (`alexisrondeau.me/k4/...`, F8 Hill lineage) | サイト索引・F8 系統確認済み（`0116-hill-matrix-then-the-table` 固有 URL は現在非解決） | **公開実験記録**: 2×2 / 3×3 Hill 行列とテーブル・周期鍵の組合せ探索（タスク記載の 400 open / 536 dead 等の分岐探索） | 公開自動探索ループにおける行列・テーブル探索 | 本実験は確率探索・部分枝刈りに頼らず、$\mathrm{GL}_2(\mathbb{Z}_2)$ と $\mathrm{GL}_2(\mathbb{Z}_{13})$ 全 `26,208` 行列の厳密ランク網羅（100%）を達成 |
| **Richard Bean (2018)** ノート（2018/02/21 *looking at Hill Cipher related ideas*）および HistoCrypt *Cryptodiagnosis of Kryptos K4* | 公開ノート抄録・HistoCrypt 論文要約確認済み | **統計的診断**: 置換検定・モンテカルロ検定により 1 対 1 文字対応を示唆し、純粋多文字置換（古典 Hill）から Gromark 等へ移行 | 統計的棄却（純粋多文字置換の不整合性） | 統計的証拠と独立に、任意秘密全単射 $\pi$ 下での**厳密代数的不可能性証明**を提供 |
| **本リポジトリ `H04 / H23 / H54 / goal_lab`** | ローカル実コード読込確認済み（`h04_hill_polygraphic.py` 等） | 既存ローカル厳密検証 | 固定アルファベット（`STD, KRYPTOS, HILL` 等）上の 2×2 / 3×3 / 4×4 Hill・アフィン Hill・転置/多表合成 | 任意秘密全単射 $\pi$ は未対象 |
| **本リポジトリ `H45 / H73`** | ローカル実コード読込確認済み（`h45_rust_hill_alpha`, `h73_rust_dict_hill`） | 既存ローカル辞書・確率最適化 | `H45`: 75 キーワード＋任意 26 文字表上の **SA（確率最適化）**、`H73`: 169,426 辞書語 × 固定 3 アルファベット | 確率最適化（SA）や辞書限定であり、全 $26!$ 空間の厳密排除ではない |
| **本リポジトリ `H31 / H60`（CBC 監査）** | ローカル実コード読込確認済み（`h31_quagmire_autokey_cbc.py`, `h60_trans_cbc_feedback.py`） | 既存ローカルフィードバック検証 | **スカラー前文字フィードバック多表暗号** $C_i = P_i + K_{i\bmod p} + s C_{i-L}$ のみ（2×2 行列 CBC は未実施） | 本実験で厳密 2×2 行列 Hill-CBC（更新則・$\mathrm{IV}$ 消去・末端未ペア文字規約明示）を初実装 |
| **本実験（OUR Protocol）** | [hill_secret_alphabet.py](hill_secret_alphabet.py) | **我々の厳密検証プロトコル**: 事前凍結・小合成法総当たり検証・二重法厳密求解 | Direct 2×2 線形/アフィン Hill および 2×2 行列 Hill-CBC × 任意秘密全単射 $\pi$（全 $26!$）× 両アライメント | **全 8 K4 条件・全 20 シャッフル走査で 100.00% 厳密網羅（`unres = 0`）** |

---

## 3. 数学的定式化と事前検証（オラクル・合成陽性・事前凍結）

### 3.1 復号方向定式化と端数ブロック安全規約

長さ 97 の暗号文上でペアアライメント `align ∈ {0, 1}` を固定する（`align=0` は `(0,1),...,(94,95)` と未ペア文字 `96`、`align=1` は未ペア文字 `0` と `(1,2),...,(95,96)`）。未ペア境界文字は恒等写像規約（`identity`）とし、クリブ真値として未知平文を一切供給しない。

各既知クリブ位置 $i$（全 24 文字：`EASTNORTHEAST` `21..33`, `BERLINCLOCK` `63..73`）が属する完全 2 文字暗号文ブロック $(C_{i_0}, C_{i_1})$ は両文字とも既知であるため、復号方向 $A = M^{-1} \in \mathrm{GL}_2(\mathbb{Z}_{26})$, $b = -Av \in \mathbb{Z}_{26}^2$ により、混合境界ブロックであっても 1 文字から厳密な線形方程式が得られる（行 $r = (i - \mathrm{align}) \bmod 2$）：

- **Direct 2×2 アフィン Hill**:
  $$\pi(P_i) \equiv A_{r,0}\,\pi(C_{i_0}) + A_{r,1}\,\pi(C_{i_1}) + b_r \pmod{26}$$
- **Teseleanu 2×2 アフィン Hill-CBC**（暗号化 $C_t \equiv M(P_t + C_{t-1}) + v$, $C_{-1} = \mathrm{IV}$）：
  $$\pi(P_i) + \pi(C_{i-2}) \equiv A_{r,0}\,\pi(C_{i_0}) + A_{r,1}\,\pi(C_{i_1}) + b_r \pmod{26} \quad (t \ge 1)$$
  K4 の全 24 クリブは $t \ge 10$ に位置するため、**$\mathrm{IV} \in \mathbb{Z}_{26}^2$ に一切依存せず全 24 式が成立**する。

### 3.2 三段階厳密結合アルゴリズム（独立周辺では不十分）

1. **Stage 1（mod 2 厳密フィルタ + 証明書 + 予測領域）**:
   - 各 $A_2 \in \mathrm{GL}_2(\mathbb{Z}_2)$（6 通り）× $b_2 \in \mathbb{Z}_2^2$（線形 1 通り / アフィン 4 通り）に対し、$\mathbb{F}_2$ ガウス消去で整合性を判定し、不整合時は**最小 XOR 衝突証明書（矛盾する元クリブ位置集合）**を出力する。
   - 整合時は、方程式に未出現の孤立文字を分離した上で、残余基底を Gray code で厳密全列挙し、**厳密ハミング重み 13（0 が 13 文字・1 が 13 文字）の解個数と各文字の確定ビット領域**を厳密計算する。
2. **Stage 2（mod 13 厳密網羅求解 over 全 `26,208` 行列 $\mathrm{GL}_2(\mathbb{Z}_{13})$）**:
   - 各 $A_{13} \in \mathrm{GL}_2(\mathbb{Z}_{13})$ に対し、$(\pi_{13}(A),\dots,\pi_{13}(Z), b_0, b_1)$ を未知数とする斉次線形系 $M_{\text{eq}} z = 0 \pmod{13}$ の厳密零空間を計算する。
   - アフィン定数シフト対称性 $u_{\text{const}} = [1,\dots,1, (\text{lhs\_coeff} - A_{r,0} - A_{r,1})]$（Direct は $\text{lhs\_coeff}=1$、CBC は $2$）を厳密商空間化し、さらに $\mathbb{Z}_{13}^\times$ スケーリング対称性を射影座標で割ることで、有効次元 $d_{\text{eff}} \le 4$ の全射影点を無損失走査し、**全 13 剰余が厳密に 2 回ずつ出現する $\pi_{13}$** のみを抽出する。
3. **Stage 3（厳密 CRT 結合制約）**:
   - 多重度 2 の $\pi_{13}$ が定める 13 ペア $\{(x_r, y_r)\}_{r=0}^{12}$ に対し、全単射条件は $\mathbb{F}_2$ 上の 13 本の線形方程式 $\pi_2(x_r) \oplus \pi_2(y_r) = 1$ と完全に等価である（これによりパリティ均等 13/13 も自動保証される）。これを全 $(A_2, b_2)$ のクリブ式と連立して厳密判定する。

### 3.3 オラクル検証・合成陽性検証・事前凍結

検証スクリプト: [verify_small_composite_oracle.py](verify_small_composite_oracle.py)、結果: [oracle_verification.json](results/oracle_verification.json)、事前凍結: [protocol_frozen.json](protocol_frozen.json)。

- **小合成法 $\mathbb{Z}_6 = \mathbb{Z}_2 \times \mathbb{Z}_3$ 総当たりオラクル**: 全 $6! = 720$ 全単射 × 全 $|\mathrm{GL}_2(\mathbb{Z}_6)| = 288$ 行列の総当たりと、4 条件（線形/アフィン、align 0/1、陽性/陰性）すべてで mod-2 均等解数・mod-3 多重度 2 集合・結合 $\mathbb{Z}_6$ 解集合が **100% 完全一致**。
- **周辺整合・結合不能（Compatible Marginal yet Incompatible Coupled）の総当たり実証**: 試行 `trial=131` において `mod2_sat_classes = 1`, `mod3_sat_matrices = 1`, かつ **`coupled_z6_sat_pairs = 0`** を検出し、総当たりと一致。
- **97 文字 $\mathbb{Z}_{26}$ 独立合成陽性（特殊ランダム秘密文字表・K4 同一クリブ位置）**:
  - Direct 3 条件（`linear_align0`, `affine_align0`, `affine_align1`）および Hill-CBC 3 条件（`linear_align0`, `affine_align0`, `affine_align1`, ランダム $\mathrm{IV}=(7,22)$）の**全 6/6 件で真の $A \bmod 26$ を完全復元**、24/24 クリブ一致・97 文字往復暗号化一致を確認。

---

## 4. Real-K4 厳密実験結果

実行スクリプト: [run_published_matrix_suite.py](run_published_matrix_suite.py)、統合結果: [suite_summary.json](results/suite_summary.json)。

### 4.1 既知アルファベット 2×2 ベンチマーク（Direct & Hill-CBC）

結果: [known_alphabet_benchmark.json](results/known_alphabet_benchmark.json)。
`STD`, `KRYPTOS`, `HILL` の 3 アルファベット × `{Direct, Hill-CBC}` × `{Linear, Affine}` × `align ∈ {0, 1}` の**全 24 条件**で、mod 2・mod 13・mod 26 の可逆解数はすべて **`0` 件**であった。

### 4.2 主要対象（Direct）および二次対象（Teseleanu Hill-CBC）— 任意秘密全単射 $\pi$

| 設定 ID（Real-K4） | 計算時間 | 関与文字数 | mod 2 SAT (`BC` 11字 -> 全 24字) | mod 2 全 24字内訳 (`LIN_UNSAT` / `BAL_UNSAT`) | mod 13 網羅率 (`unres`) | mod 13 `d_eff` 分布 (`0 / 1 / 2 / 3`) | mod 13 周辺 SAT | **結合 $\mathbb{Z}_{26}$ 解数** |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| `direct_linear_align0` | `17.4s` | 22 | `6/6` -> **`0/6`** | `0` / `6` | **100.0%** (`0`) | `22,159 / 4,012 / 37 / 0` | `0` | **`0`** |
| `direct_linear_align1` | `17.0s` | 22 | `6/6` -> **`0/6`** | `0` / `6` | **100.0%** (`0`) | `22,311 / 2,013 / 1,872 / 12` | `0` | **`0`** |
| `direct_affine_align0` | `21.0s` | 22 | `16/24` -> **`0/24`** | `14` / `10` | **100.0%** (`0`) | `22,147 / 4,044 / 17 / 0` | `0` | **`0`** |
| `direct_affine_align1` | `21.0s` | 22 | `20/24` -> **`0/24`** | `14` / `10` | **100.0%** (`0`) | `22,240 / 2,086 / 1,881 / 1` | `0` | **`0`** |
| `cbc_linear_align0` | `21.4s` | 22 | `6/6` -> **`0/6`** | `0` / `6` | **100.0%** (`0`) | `26,031 / 177 / 0 / 0` | `0` | **`0`** |
| `cbc_linear_align1` | `21.4s` | 22 | `6/6` -> **`1/6`** | `0` / `5` | **100.0%** (`0`) | `25,889 / 318 / 1 / 0` | `0` | **`0`** |
| `cbc_affine_align0` | `21.3s` | 22 | `24/24` -> **`0/24`** | `12` / `12` | **100.0%** (`0`) | `26,055 / 153 / 0 / 0` | `0` | **`0`** |
| `cbc_affine_align1` | `21.1s` | 22 | `24/24` -> **`2/24`** | `12` / `10` | **100.0%** (`0`) | `25,887 / 321 / 0 / 0` | `0` | **`0`** |

#### 主要な構造的観察と UNSAT 証明書例
- **`BC` 単体 -> `BC + ENE` による予測領域の劇的収縮**:
  - `direct_affine_align0` では `BC`（11 文字）のみだと 16/24 クラス・計 `105,428` 通りの均等 mod-2 割当が生存し平均確定ビット数は `2.5/26` に留まるが、`ENE`（13 文字）を加えると **`0/24`（解 0 件）**へ完全収縮する。`direct_affine_align1` も `20/24`（`121,660` 通り、確定 `1.2/26`）-> **`0/24`** へ完全収縮する。
- **最小 XOR 衝突証明書の具体例**（各設定の全証明書は `results/per_setting/k4_*.json` に保存）：
  - `direct_affine_align0`: $A_2 = \begin{pmatrix}0&1\\1&0\end{pmatrix}, b_2 = (0,1)$ にて単一クリブ位置 `[63]`（1 式のみで $0=1$ 矛盾）。
  - `direct_affine_align1`: $A_2 = \begin{pmatrix}0&1\\1&0\end{pmatrix}, b_2 = (1,0)$ にて単一クリブ位置 `[27]`（1 式のみで $0=1$ 矛盾）。
  - `cbc_affine_align0`: $A_2 = \begin{pmatrix}1&0\\1&1\end{pmatrix}, b_2 = (0,1)$ にて 3 式 `[25, 28, 68]` の XOR 和が $0=1$。
- **mod 2 残存クラスに対する mod 13 の決定的役割**:
  - `cbc_linear_align1`（mod 2 残存 `1/6`、確定ビット `26/26`）と `cbc_affine_align1`（mod 2 残存 `2/24`、確定ビット `26/26`）は mod 2 だけでは排除できないが、mod 13 の全 `26,208` 行列走査（`unres = 0`）により厳密に 0 件と証明された。

---

## 5. 一致 K4 シャッフル 10 件による較正と「周辺整合・結合不能」の実規模実証

K4 の文字組成を保存した 10 件の一致シャッフル（seed `20261207`）に対し、`direct_affine_align0` と `direct_affine_align1` の計 20 走査を Real-K4 と全く同一のパイプラインで実行した。

| シャッフル較正設定（10 件） | 平均 mod 2 SAT (`BC` -> 24字) | mod 2 24字生存シャッフル数 | 平均 mod 13 周辺 SAT 行列数 | mod 13 周辺 SAT 発生シャッフル数 | **結合 $\mathbb{Z}_{26}$ 証人総数** | 未解決行列数 (`unres`) |
|---|---:|---:|---:|---:|---:|---:|
| `direct_affine_align0` | `20.3` -> `2.1` | `6/10` | `0.10` | `1/10` (`shuf09`) | **`0/10`（計 0 件）** | **`0`** |
| `direct_affine_align1` | `21.0` -> `2.7` | `8/10` | `0.30` | `2/10` (`shuf01`, `shuf08`) | **`0/10`（計 0 件）** | **`0`** |

- **実規模 $\mathbb{Z}_{26}$ における「独立周辺整合・結合不能」の実例**:
  - `shuf01_direct_affine_align1`: mod 2 が **4 クラス SAT**、mod 13 が **1 行列 SAT** であるにもかかわらず、CRT 結合全単射は **0 件**。
  - `shuf08_direct_affine_align1`: mod 2 が **5 クラス SAT**、mod 13 が **2 行列 SAT** であるにもかかわらず、CRT 結合全単射は **0 件**。
- **識別力の確認**: 24 クリブは任意秘密全単射 $\pi$ に対しても十分過決定であり、ランダム文字組成シャッフル上で偽陽性証人が氾濫することはない（`0/20` 走査）。一方、真の合成陽性は 6/6 件すべて 100% 復元された。

---

## 6. 厳密なスコープ限定（本証明で否定されない仮説）

本レポートの厳密ゼロ証明が適用される範囲は以下に厳密限定される：
- **厳密排除された族**: 2×2 線形/アフィン Hill および 2×2 線形/アフィン Hill-CBC（$\mathbb{Z}_{26}$ 上、**平文・暗号文で同一の任意秘密全単射 $\pi$**、任意可逆行列 $M \in \mathrm{GL}_2(\mathbb{Z}_{26})$、任意定数シフト $v \in \mathbb{Z}_{26}^2$、任意 $\mathrm{IV} \in \mathbb{Z}_{26}^2$、両ペアアライメント `align ∈ {0, 1}`）。
- **本結果で否定されない仮説**:
  1. 平文と暗号文で**異なる**秘密全単射（$\pi_P \neq \pi_C$）を用いるモデル
  2. ブロック長 $m \ge 3$（3×3 以上）の行列暗号 × 任意秘密全単射 $\pi$
  3. 転置層・位置依存鍵・非線形置換と組み合わせた多段構成
  4. 行列暗号以外の体系（ホモフォニック、ランニングキー、機械式・手計算式非周期暗号等）

---

## 7. 再現手順および生成物一覧

```powershell
$env:OMP_NUM_THREADS='1'
python experiments/published_matrix_followup/verify_small_composite_oracle.py
python experiments/published_matrix_followup/freeze_protocol.py
python experiments/published_matrix_followup/run_published_matrix_suite.py
```

- コア代数エンジン: [hill_secret_alphabet.py](hill_secret_alphabet.py)
- オラクル・合成陽性検証: [verify_small_composite_oracle.py](verify_small_composite_oracle.py) / [oracle_verification.json](results/oracle_verification.json)
- 事前凍結プロトコル: [freeze_protocol.py](freeze_protocol.py) / [protocol_frozen.json](protocol_frozen.json)
- 網羅実行スクリプト: [run_published_matrix_suite.py](run_published_matrix_suite.py)
- 統合結果・既知アルファベット対照: [suite_summary.json](results/suite_summary.json) / [known_alphabet_benchmark.json](results/known_alphabet_benchmark.json)
- 設定別チェックポイント JSON（全 28 件）: `experiments/published_matrix_followup/results/per_setting/`（例: [k4_direct_affine_align0.json](results/per_setting/k4_direct_affine_align0.json), [k4_direct_affine_align1.json](results/per_setting/k4_direct_affine_align1.json), [k4_cbc_affine_align1.json](results/per_setting/k4_cbc_affine_align1.json)）
