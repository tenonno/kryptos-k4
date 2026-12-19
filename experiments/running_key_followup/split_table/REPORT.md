# 分割タブロー（共有入力ランク＋独立出力全単射）の識別可能性優先検証レポート（`split_table`）

- **事前凍結プロトコル**: [PROTOCOL.md](PROTOCOL.md)
- **Rust 厳密ソルバ（CRT + $\mathbb{F}_{13}/\mathbb{F}_2$ RREF + 等出力差分・出力単射性）**: [solver_rs/src/main.rs](solver_rs/src/main.rs)
- **Stage 0 検証 ＆ Stage 1 識別可能性・保留 13 文字予測ベンチマーク**: [run_identifiability_study.py](run_identifiability_study.py) → [results.json](results.json)
- **無関係書籍ランダム証人監査 ＆ BC-SAT 条件付き ENE 予測比較**: [inspect_witnesses_and_bcsat_holdout.py](inspect_witnesses_and_bcsat_holdout.py) → [nonidentifiability_audit.json](nonidentifiability_audit.json)
- **計算制約**: 最大 2 スレッド厳守（`--threads 2`, `cargo build -j 2`）。

---

## 1. 結論（Executive Summary）

**単一共有タブロー（`symbolic_table` / `symbolic_routes`）から出力全単射を分離し、平文・鍵の共有入力ランク $r_{\text{in}} \in S_{26}$ と独立任意な暗号文出力全単射 $r_{\text{out}} \in S_{26}$ を許容する分割タブロー緩和（`split_ct_out`）、および一次資料上の歴史的 ACA Quagmire IV 整列（`aca_quag4_pt_out`）の双方を Stage 1 で評価した結果、歴史的 ACA 役割は事前例示閾値（`0.5%`）を明確に超過し、主役割 `split_ct_out` も閾値未満ではあるものの無関係書籍・シャッフル双方で多数の厳密 24 クリブ共同 SAT 証人を生み、BC 単独 ENE 予測力も崩壊しているため、Carter 本走査・92 マップ再走査のゲートを不通過（停止）とした。**

1. **役割別の厳密なゲート判定・下界性・標本依存性の明示（標本件数表記）**:
   - **事前例示閾値 `0.5%`（`75 / 15,000`）との厳密照合**:
     - **歴史的 ACA Quagmire IV 役割 `aca_quag4_pt_out`**（$r_P(P_i) \equiv r_C(C_i) - r_C(K_i) - d \pmod{26}$）: 無関係 3 書籍 15,000 窓で **`136 / 15,000`（`0.907%`、`UNKNOWN = 11`）**、シャッフル 25,000 窓で **`1,092 / 25,000`（`4.37%`、`[779, 255, 21, 1, 36]`）**となり、**無関係窓・シャッフル窓の双方で例示閾値 `0.5%` を超過**した。
     - **主モデル役割 `split_ct_out`**（$r_{\text{out}}(C_i) \equiv r_{\text{in}}(P_i) + r_{\text{in}}(K_i) + d \pmod{26}$）: 無関係 3 書籍 15,000 窓で **`25 / 15,000`（`0.167%`、`UNKNOWN = 0`）**（Smith 8 件、`pg120` 10 件、`pg36` 7 件）、シャッフル 25,000 窓で **`123 / 25,000`（`0.492%`、`[95, 17, 5, 1, 5]`）**であり、**`split_ct_out` 単独では無関係窓・シャッフル窓のいずれも `0.5%` 閾値を超過していない**。
   - **ゲート停止根拠の明確化**: 実装上のゲートは両役割の連言（`split < 75 and quag4 < 75`）で不通過となったが、`split_ct_out` についても (i) 無関係 3 書籍のすべてで複数の厳密 24 クリブ証人が即座に出現し、単一 261,584 窓書籍への単純算術外挿（定常性仮定下の**算術的例示のみ**）で ~436 件（92 マップ×3 符号への算術的例示で ~12 万件；ただし非恒等マップでは `K27=K65` 制約が外れるため実測値ではなく参考試算に過ぎない）もの偶然証人が見込まれる点、(ii) 後述の BC 単独保留 13 文字予測力が無関係窓と区別不能である点から、24 クリブ充足性単独での大規模 Carter 走査は非識別的と判断した。
   - **下界性・`UNKNOWN`・有限標本依存性**: `UNKNOWN > 0` の場合（`aca_quag4_pt_out` 無関係窓 `11/15,000`、および植込み `split_ct_out` `5/20`）、実測 SAT 件数は真の充足件数の**下界（lower bound）**である。また、すべての比率は当該有限標本（無関係 3 書籍各 5,000 窓・シャッフル 5 回各 5,000 窓）および特定の K4 クリブ構成に依存する実測値である。
2. **保留 13 文字（`EASTNORTHEAST`）真予測診断における予測力の崩壊**:
   - `BERLINCLOCK`（0-indexed `63..73`、11 文字）のみを条件としたとき、BC-SAT 窓における 13 位置の平均許容平文ドメインサイズは、**植込み真窓（`pg84`, 20 件）で `19.37 / 26`**（`aca_quag4`: `19.87 / 26`）、**無関係 BC-SAT 窓（`pg120`, 20 件）で `19.34 / 26`**（`aca_quag4`: `19.70 / 26`）と完全に重なり、BC 単独では ENE の大部分が未制約のままである。
3. **事前凍結ゲート判定（`gate_passed_for_carter_scan = False`）**:
   - 本緩和モデル上で Carter 本走査や 92 マップ再走査を行っても、無関係書籍（例：『宝島』）と同等の数百〜数千件の偽陽性証人が生成されるのみで出典識別・解読の根拠にならないため、**プロトコル通り Carter 大規模走査・92 マップ再走査は実施せず停止**した。

---

## 2. 一次資料上の名称（Nomenclature）と代数構造の分離

| モデル名 | 代数方程式（$\bmod 26$） | 共有ランク / 独立出力 | 一次資料上の位置付け | 24 クリブ上の線形方程式数 |
|---|---|---|---|---:|
| **`split_ct_out`（主モデル）** | $r_{\text{out}}(C_i) \equiv r_{\text{in}}(P_i) + r_{\text{in}}(K_i) + d$ | $P, K$ が $r_{\text{in}}$ 共有 / $C$ が独立 $r_{\text{out}}$ | 平文・鍵共有入力＋独立任意出力置換の代数的緩和（ACA 定義とは鍵整列が異なる） | $24 - 14 = \mathbf{10}$ 本（出力 14 種、12 文字自由補完） |
| **`aca_quag4_pt_out`（歴史的参照）** | $r_P(P_i) \equiv r_C(C_i) - r_C(K_i) - d$ | $C, K$ が $r_C$ 共有 / $P$ が独立 $r_P$ | American Cryptogram Association（ACA, `cryptogram.org`）の **Quagmire IV**（$A_C$ 上の指標鍵 $K_i$ を $A_P$ の指標文字 $I_P$ 下へ整列） | $24 - 13 = \mathbf{11}$ 本（出力 13 種、13 文字自由補完） |

### なぜ非識別点（Point of Nonidentifiability）が生じるのか
1. **方程式数の急減**: 単一共有タブロー（`symbolic_table`）では 24 クリブが **24 本**の線形方程式（$\mathbb{F}_{13}$ 自由度 `nullity_p ≈ 0–2`）を与えたのに対し、出力全単射 $r_{\text{out}}$ を分離すると等出力差分制約のみが残り、方程式数は **`10` 本**（`split_ct_out`、うち 0-indexed `27`/`65` の $K_{27}=K_{65}$ が 1 本で残余 9 本）または **`11` 本**（`aca_quag4_pt_out`）へ半減する。
2. **高次元自由空間と自由補完**: 残余 9–11 本の線形方程式は ~17–22 個の活性入力変数に対し **`nullity_p ≈ 7–11`**（$\mathbb{F}_{13}$ 上で $13^7 \approx 6.27 \times 10^7$ 〜 $13^{11} \approx 1.79 \times 10^{12}$ 通り）の広大な解空間を残し、さらに出力側でも未出現の **12–13 文字が完全な自由補完（$12! \approx 4.79 \times 10^8$ 通り）**となる。
3. **BC 単独予測の破綻**: `BERLINCLOCK`（11 文字）には 9 種類の異なる暗号文文字（`N,Y,P,V,T,M,Z,F,K`）が出現するため、等 CT 方程式はわずか **$11 - 9 = 2$ 本**しか得られず、`EASTNORTHEAST` の 13 位置のうち **8 位置**の暗号文文字（`L,R,Q,G,S`）は BC に一度も出現しないため、$r_{\text{out}}$ 側で完全に未制約となる。

---

## 3. 実行前検証・識別可能性ベンチマーク・検証済み無関係証人

### 3.1 Stage 0 実行前検証（[results.json](results.json)）
- **$N=6$ 全列挙オラクル**（$6! = 720$ 全 $r_{\text{in}}$ 置換に対する等出力＋出力単射性の直接総当り）: **`300 / 300 PASS`**（`split_ct_out` / `aca_quag4_pt_out` 各 150 件、SAT=29, UNSAT=271）。
- **$N=10$（$2\times 5$）Z3 独立交差検証**: 30 件中 **`29 / 29` 一致**（Z3 5 s タイムアウト 1 件、全 SAT 証人が独立再暗号化通過）。
- **$N=26$ 植込み全 24 クリブ対照（分離生成 `pg84`）**:
  - `split_ct_out`: **`15 / 20` SAT 復元、`5 / 20` `UNKNOWN`**（200k ノード上限、`0` UNSAT、平均 `nullity_p = 9.1`）。
  - `aca_quag4_pt_out`: **`20 / 20` SAT 復元、`0` `UNKNOWN`、`0` UNSAT**（平均 `nullity_p = 10.2`）。

### 3.2 Stage 1 識別可能性比較（すべて標本件数）

| 評価群（恒等ルート） | `split_ct_out` 共同 24-crib SAT（`UNK`） | `aca_quag4_pt_out` 共同 24-crib SAT（`UNK`） | BC-SAT 条件付き ENE 平均許容ドメイン (/26) |
|---|---:|---:|---|
| 植込み真窓（`pg84`, 20 件） | `15 / 20` (`5`) | `20 / 20` (`0`) | `split: 19.37`（強制 `18/18`）/ `quag4: 19.87`（強制 `12/12`） |
| 無関係 `smith_1923`（5,000 窓） | **`8 / 5,000`** (`0`) | **`47 / 5,000`** (`4`) | — |
| 無関係 `pg120`『宝島』（5,000 窓） | **`10 / 5,000`** (`0`) | **`48 / 5,000`** (`5`) | `split: 19.34`（強制 `1/9`）/ `quag4: 19.70`（強制 `1/5`） |
| 無関係 `pg36`『宇宙戦争』（5,000 窓） | **`7 / 5,000`** (`0`) | **`41 / 5,000`** (`2`) | — |
| **無関係 3 書籍合計（15,000 窓）** | **`25 / 15,000` (`0.167%`)** | **`136 / 15,000` (`0.907%`)** | — |
| K4 シャッフル 5 回（25,000 窓） | **`123 / 25,000` (`0.492%`)** | **`1,092 / 25,000` (`4.37%`)** | — |

### 3.3 独立再暗号化済み・無関係書籍ランダム証人の具体例（[nonidentifiability_audit.json](nonidentifiability_audit.json)）
K4 とは無関係な R. L. Stevenson『宝島』（`pg120`）の任意窓から、実 K4 の全 24 クリブ（`EASTNORTHEAST`＋`BERLINCLOCK`）を誤差 0 で再暗号化する厳密証人が即座に構成できた：

1. **`split_ct_out` 証人（`pg120` offset `55`、`44` ノード、`nullity_p = 7`）**:
   - 鍵切片: `key[21..33] = "ACCORDANCEWIT"`, `key[63..73] = "GNARRATIVEH"`
   - `alpha_in  = "EIWCFABGJSHMVLPQUXTONYZKRD"`（活性 17 文字、自由補完 9 文字 `FJMPQUXYZ`）
   - `alpha_out = "GABPCFDKLESVRNZHIJQOYMUWXT"`（活性 14 文字、自由補完 12 文字 `ABCDEHIJOUWX`）
   - Python 独立再暗号化（$d=0$）: **24 / 24 クリブ完全一致（`verified_reencrypt_24cribs = true`）**。
2. **`aca_quag4_pt_out` 証人（`pg120` offset `27`、`1,362` ノード、`nullity_p = 11`）**:
   - 鍵切片: `key[21..33] = "NDTOSLOANAMER"`, `key[63..73] = "WHOSECLASSI"`
   - `alpha_in  = "FMCBDHETISRAJPQNYVOZKUGLXW"`（活性 22 文字、自由補完 4 文字 `BJUX`）
   - `alpha_out = "HIDSCNFGLJMEKPQUBOVAWRXYZT"`（活性 13 文字、自由補完 13 文字 `DFGJMPQUVWXYZ`）
   - Python 独立再暗号化（$d=0$）: **24 / 24 クリブ完全一致（`verified_reencrypt_24cribs = true`）**。

---

## 4. 結論的示唆と再現コマンド

- **方法論的帰結**: 既知出典窓を固定しても、入力と出力に 2 つの任意全単射（$S_{26} \times S_{26}$）を許した瞬間、24 クリブの記号的充足性は『宝島』等の無関係書籍から毎 600 窓に 1 件（`split_ct_out`）〜毎 110 窓に 1 件（`aca_quag4_pt_out`）の割合で厳密証人を量産する非識別領域へ突入する。したがって、分割タブロー／Quagmire IV 系を有意義に検証するには、(a) キーワード生成等の強い表構造事前制約、(b) 24 クリブ外 73 文字を含む全 97 文字英語平文制約、または (c) 追加クリブの導入が不可欠である。

```powershell
cargo build --release -j 2 --manifest-path experiments/running_key_followup/split_table/solver_rs/Cargo.toml
python experiments/running_key_followup/split_table/run_identifiability_study.py
python experiments/running_key_followup/split_table/inspect_witnesses_and_bcsat_holdout.py
```
