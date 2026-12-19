# 片側固定タブロー（STD / KRYPTOS）× もう一方完全自由（$S_{26}$）の厳密検証レポート（`one_fixed_table`）

- **事前凍結プロトコル・マニフェスト**: [PROTOCOL.md](PROTOCOL.md) / [protocol_frozen.json](protocol_frozen.json)
- **Rust 厳密ソルバ（全 4 型・8 モデル）**: [solver_rs/src/main.rs](solver_rs/src/main.rs)
- **全段階実行・検証・対照・BC→ENE 診断スクリプト**: [run_one_fixed_table.py](run_one_fixed_table.py) → [results.json](results.json)
- **並行修正済み前段レポート**: [split_table/REPORT.md](../split_table/REPORT.md)（役割別の例示閾値 `0.5%` 照合、`split_ct_out` が閾値未満である点、下界性・`UNKNOWN`・標本依存性、および 92 マップ外挿が算術的例示である点を明記済み）。
- **計算制約**: 最大 2 スレッド厳守（`--threads 2`, `cargo build -j 2`）。

---

## 1. 結論（Executive Summary）

**両表自由な `split_table`（$S_{26}\times S_{26}$）では非識別であったが、2 つの表のうち片側のみを `STD` または彫刻記載 `KRYPTOS` に固定し、もう一方を辞書制限なしの全置換 $S_{26}$（任意単一指標 $d \in \mathbb{Z}/26\mathbb{Z}$）とする中間モデル（全 8 ユニーク構成：ACA Quagmire I / II 相当および共有入力型双方を含む）は高い識別性を回復し、Carter Vol. I（1923 年 Doran 版・順逆両方向 523,168 窓 × 8 モデル ＝ 計 `4,185,344` 厳密評価、恒等ルート）のすべてにおいて実 K4 の解は厳密に 0 件（`SAT = 0`, `UNSAT = 4,185,344`, `UNKNOWN = 0`）であることが完全証明された。**

1. **出典非依存の決定論的障害の有無**:
   - 全 8 モデルとも 24 方程式すべてに窓文字 $K_i$ が現れるため、出典 $K$ に依存しない無条件の矛盾（source-independent obstruction）は存在しない。一方、Role A では 0-indexed `27`/`65` の $C_{27}=C_{65}=P, P_{27}=P_{65}=R$ による出典依存の必要条件 $K_{27}=K_{65}$ が働き、さらに片側固定表により全 24 位置で厳密な等式・単射性・モジュラー線形／差分グラフ制約が成立する。
2. **識別性と実行前検証（標本件数表記）**:
   - **代数的重複監査**: `STD` と `KRYPTOS` は $\mathrm{AGL}(1, \mathbb{Z}/26\mathbb{Z})$ で非同値、Role A と Role B も非同値であり、全 8 モデルは互いに代数的重複ゼロ。
   - **$N=6$ 全列挙オラクル（$6! \times 6 = 4,320$）**: 全 4 型 × 100 件＝**`400 / 400 PASS`**（SAT=122, UNSAT=278）。
   - **K1/K2 彫刻実例検証**: 4 つの `KRYPTOS` 固定モデル × K1（63 字）・K2（369 字）＝**`8 / 8 SAT PASS`**。
   - **独立全 97 文字植込み陽性復元**: 全 8 モデル × 各 2 件＝**`16 / 16` 復元**（Carter 全 261,584 窓走査、独立再暗号化通過、非植込み窓の偽陽性 **`0 / 4,185,328`**）。
   - **負対照群**: 無関係 3 書籍（`smith_1923`, `pg120`, `pg36` ＝計 `5,000,592` 評価）で **`0 / 5,000,592` SAT（`UNKNOWN = 0`）**、K4 暗号文シャッフル 5 回（計 `10,463,360` 評価）で **`0 / 10,463,360` SAT（`UNKNOWN = 0`）**。
3. **本走査（Carter Vol. I 順逆 523,168 窓 × 8 モデル）**:
   - 全 16 スキャン（順方向 8＋逆方向 8）すべて **`SAT = 0`, `UNSAT = 261,584`, `UNKNOWN = 0`, `nodes = 0`**（合計 `4,185,344` 厳密評価、計 `7.0 s`）。事前凍結方針に従い、本有限ファミリー外への無制限拡張は行わない。

---

## 2. Carter Vol. I 順逆全巻・対照群の厳密結果（[results.json](results.json)）

| モデル名 | 固定表 / 自由表 ($S_{26}$) | Carter 順方向（261,584 窓） | Carter 逆方向（261,584 窓） | 無関係 3 書籍（625,074 窓/モデル） | シャッフル 5 回（1,307,920 窓/モデル） | 植込み全 97 字復元 |
|---|---|---:|---:|---:|---:|---:|
| `RoleA_in_STD` | $r_{\text{in}}=\text{STD}$ / $r_{\text{out}}$ 自由 | `0 SAT / 0 UNK` (`0.01s`) | `0 SAT / 0 UNK` (`0.01s`) | `0 SAT / 0 UNK` | `0 SAT / 0 UNK` | `2/2` |
| `RoleA_in_KRY` | $r_{\text{in}}=\text{KRY}$ / $r_{\text{out}}$ 自由 | `0 SAT / 0 UNK` (`0.01s`) | `0 SAT / 0 UNK` (`0.01s`) | `0 SAT / 0 UNK` | `0 SAT / 0 UNK` | `2/2` |
| `RoleA_out_STD` | $r_{\text{out}}=\text{STD}$ / $r_{\text{in}}$ 自由 | `0 SAT / 0 UNK` (`0.03s`) | `0 SAT / 0 UNK` (`0.03s`) | `0 SAT / 0 UNK` | `0 SAT / 0 UNK` | `2/2` |
| `RoleA_out_KRY` | $r_{\text{out}}=\text{KRY}$ / $r_{\text{in}}$ 自由 | `0 SAT / 0 UNK` (`0.03s`) | `0 SAT / 0 UNK` (`0.03s`) | `0 SAT / 0 UNK` | `0 SAT / 0 UNK` | `2/2` |
| `RoleB_in_STD`（ACA Quagmire I） | $r_C=\text{STD}$ / $r_P$ 自由 | `0 SAT / 0 UNK` (`0.01s`) | `0 SAT / 0 UNK` (`0.01s`) | `0 SAT / 0 UNK` | `0 SAT / 0 UNK` | `2/2` |
| `RoleB_in_KRY` | $r_C=\text{KRY}$ / $r_P$ 自由 | `0 SAT / 0 UNK` (`0.01s`) | `0 SAT / 0 UNK` (`0.01s`) | `0 SAT / 0 UNK` | `0 SAT / 0 UNK` | `2/2` |
| `RoleB_out_STD`（ACA Quagmire II） | $r_P=\text{STD}$ / $r_C$ 自由 | `0 SAT / 0 UNK` (`1.84s`) | `0 SAT / 0 UNK` (`1.66s`) | `0 SAT / 0 UNK` | `0 SAT / 0 UNK` | `2/2` |
| `RoleB_out_KRY` | $r_P=\text{KRY}$ / $r_C$ 自由 | `0 SAT / 0 UNK` (`1.84s`) | `0 SAT / 0 UNK` (`1.59s`) | `0 SAT / 0 UNK` | `0 SAT / 0 UNK` | `2/2` |

---

## 3. BC 単独（`EASTNORTHEAST` 非参照）の ENE 強制ドメイン診断

Carter 第 5 章 `k3_breach` 付近の 200 窓（0-indexed 開始オフセット `131500..131699`）と植込み陽性 16 件（各モデル 2 件）を比較した：

| モデル名 | K4 BC 生存（/200） | K4 生存窓 ENE 平均許容 (/26) | K4 BC 強制（的中） | K4 真 ENE 全 13 字許容窓 | 植込み ENE 平均許容 (/26) | 植込み BC 強制（的中） | 植込み真 ENE 誤除外 |
|---|---:|---:|---|---:|---:|---|---:|
| `RoleA_in_STD` | `1 / 200` | `10.85` | `5` (`0`) | **`0`** | `8.73` | **`13 / 13`** | `0` |
| `RoleA_in_KRY` | `0 / 200` | — | `0` (`0`) | **`0`** | `10.85` | **`10 / 10`** | `0` |
| `RoleA_out_STD` | `59 / 200` | `17.57` | `40` (`2`) | **`0`** | `18.92` | **`3 / 3`** | `0` |
| `RoleA_out_KRY` | `57 / 200` | `17.95` | `27` (`1`) | **`0`** | `18.19` | **`4 / 4`** | `0` |
| `RoleB_in_STD` | `0 / 200` | — | `0` (`0`) | **`0`** | `10.85` | **`10 / 10`** | `0` |
| `RoleB_in_KRY` | `0 / 200` | — | `0` (`0`) | **`0`** | `10.85` | **`10 / 10`** | `0` |
| `RoleB_out_STD` | `125 / 200` | `19.69` | `25` (`2`) | **`0`** | `21.85` | **`1 / 1`** | `0` |
| `RoleB_out_KRY` | `123 / 200` | `19.99` | `22` (`0`) | **`0`** | `19.92` | **`2 / 2`** | `0` |

- **解釈**: 出力側自由モデル（`RoleA_in_*`, `RoleB_in_*`）では BC 11 文字単独で K4 窓の 99.5%–100% が即時棄却され、植込み陽性では 43/43（100%）の強制的中を示す。入力側自由モデル（`RoleA_out_*`, `RoleB_out_*`）では BC 単独生存窓が残るものの、全生存窓で少なくとも 1 文字の真の `EASTNORTHEAST` 文字が厳密除外され（`all13 = 0`）、共同 24 クリブでは Carter 順逆全 523,168 窓が完全 UNSAT となる。

---

## 4. 証明範囲と再現コマンド

- **証明範囲**: Carter Vol. I（1923 年 Doran クリーニング版・順逆 523,168 窓）・恒等ルート・上記 8 片側固定タブローモデル（もう一方は全 $26!$ 自由・任意単一指標 $d$）。転置ルートとの合成、インデル、別版／別書籍、および両表とも未知かつ構造制約付きの Quagmire IV は本証明の範囲外である。

```powershell
cargo build --release -j 2 --manifest-path experiments/running_key_followup/one_fixed_table/solver_rs/Cargo.toml
python experiments/running_key_followup/one_fixed_table/run_one_fixed_table.py
```
