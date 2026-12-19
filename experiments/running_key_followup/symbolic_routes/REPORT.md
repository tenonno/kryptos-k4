# Carter Vol. I × 固定 92 転置ルート × 完全未知共有タブロー（全 $26!$ 置換）の記号的厳密検証レポート（`symbolic_routes`）

- **事前凍結プロトコル・マニフェスト**: [PROTOCOL.md](PROTOCOL.md) / [protocol_frozen.json](protocol_frozen.json) / [maps_92.tsv](maps_92.tsv)
- **Rust 厳密ソルバ（CRT + $\mathbb{F}_{13}/\mathbb{F}_2$ RREF + 射影ゲージ破壊）**: [solver_rs/src/main.rs](solver_rs/src/main.rs)
- **実行前検証（$N=6$ オラクル・恒等一致・276 往復・非恒等 24 植込み）**: [verify_and_freeze.py](verify_and_freeze.py) → [verification_results.json](verification_results.json)
- **本走査・対照群・マップ別内訳・チェックポイント**: [run_symbolic_routes.py](run_symbolic_routes.py) → [results.json](results.json) / [k4_per_map_results.json](k4_per_map_results.json) / [checkpoints.jsonl](checkpoints.jsonl)
- **最難関ジョブ Z3 独立スポット監査**: [audit_hardest_21.py](audit_hardest_21.py) → [audit_summary.json](audit_summary.json)
- **並行修正**: 前段レポート [symbolic_table/REPORT.md](../symbolic_table/REPORT.md) の母集団 FPR/TPR 表記を有限標本件数表記へ修正し、検証コーパス・方向・符号モードの範囲および 0-indexed 位置番号（`27/65`, `32/73` 等）を明示済み。
- **計算制約**: 最大 2 スレッド厳守（`--threads 2`, `cargo build -j 2`）。

---

## 1. 結論（Executive Summary）

**`carter_rk_routes` の事前凍結 92 ユニーク `(c_pos, k_pos)` 転置マップ（物理 4/31×3 彫刻ルート群＋K3 制限ルート群、両合成順序 `rk_then_trans` / `trans_then_rk`、鍵順逆両向き `fwd` / `rev`）× 3 符号モード（`vig`, `beau`, `var`）＝全 276 ジョブ × Carter Vol. I 全 261,584 窓（計 `72,197,184` 窓評価）のすべてに対し、26 文字の全置換 $S_{26}$（辞書制限なし）および任意の単一指標 $d \in \mathbb{Z}/26\mathbb{Z}$ を許容する単一共有タブローモデルの下で、実 K4 の解は厳密に 0 件（`SAT = 0`, `UNSAT = 72,197,184`, `UNKNOWN = 0`）であることが完全証明された。**

1. **実質的成果**:
   - 先行の `carter_rk_routes` は同一の 92 マップを **STD / KRYPTOS の 2 固定表のみ**で棄却していたが、本実験は**固定表の仮定を完全に撤廃し全 $26! \approx 4.03 \times 10^{26}$ 通りの未知共有置換へ拡張してもなお、全 72,197,184 窓が `UNKNOWN = 0` で厳密 UNSAT**であることを実証した（総探索ノード数わずか `925`、実行時間 `5.78 s`、2 スレッド）。
   - 72,197,184 評価のうち **99.34%** が直接等式・対衝突フィルタ `F0`（`F0_DOUBLE_ZERO = 21,794,296`, `F0_PAIR_COLLISION = 49,925,240`）、**0.661%** が $\mathbb{F}_{13}$ RREF 三重衝突 `F1`（`477,530`）、`97` 件が $\mathbb{F}_2$ フィルタ `F2`、残りわずか **`21` 窓（17 ジョブ）**のみがバックトラッキング探索 `S_EXHAUSTED` に到達して完全網羅で UNSAT となった。最難関ジョブ群の F0 通過窓に対する Z3 独立スポット監査でも `9/10` が UNSAT 確認（`1/10` は 5 s タイムアウト、`0` 件 SAT）であった。
2. **実行前検証と対照群（標本件数表記）**:
   - **実行前検証**: $N=6$ 非恒等ルート全列挙オラクル **`120/120 PASS`**、全 92 マップ×3 符号のランダム $S_{26}$＋非零 $d$ 往復 **`276/276 PASS`**、恒等マップの `symbolic_table` との理由内訳完全一致 **`6/6 PASS`**、非恒等 12 マップ×2 符号の**全 97 文字植込み平文復元 `24/24`（95% Wilson CI `[86.2%, 100.0%]`、同一走査中の偽陽性 `0 / 6,277,992` 窓）**。
   - **無関係書籍対照（同一 92 マップ×3 符号）**: `smith_1923`（28,126,056 評価）・`pg120`（72,197,184 評価）・`pg36`（72,197,184 評価）の標本合計 **`0 / 172,520,424` SAT（`UNKNOWN = 0`）**。
   - **文字度数保存暗号文シャッフル対照（5 回 × 92 マップ × 3 符号 × Carter 全巻）**: 標本合計 **`0 / 360,985,920` SAT（`UNKNOWN = 0`）**。
   - 本走査で実 K4 の生存窓が `0` 件であったため、生存証人の事後比較・ゲージ重複除外対象は空集合である。
3. **公開クリブ充足性検定とホールドアウト予測の区別**:
   - 本実験の主結果は公開 24 クリブ（0-indexed `21..33` `EASTNORTHEAST` および `63..73` `BERLINCLOCK`）を同時制約する**事後的厳密充足性（Joint SAT）検定**であり、ホールドアウト予測ではない。一方、前段 `symbolic_table` で実施した BC 単独（`EASTNORTHEAST` 非参照）のドメイン予測診断と同様、本モデルクラスでは 24 クリブ同時充足すら 1 窓も成立しないことが確定した。

---

## 2. マップ重複監査・実行前検証サマリー（[verification_results.json](verification_results.json)）

| 検証段階 | 対象・条件 | 結果 |
|---|---|---|
| マップ重複監査 | 命名 30 ルート → ユニーク 24 置換 → 96 構成 → **92 ユニーク 97 文字 `(c_pos, k_pos)` マップ** | 24 クリブ位置制限でも **92/92 ユニーク**、`K4_CT[c_pos]` 組でも **92/92 ユニーク** |
| $N=6$ 非恒等ルート全列挙オラクル | `rk_then_trans`/`trans_then_rk` × `fwd`/`rev` × `vig`/`beau`/`var` | **`120 / 120 PASS`**（SAT 60, UNSAT 60, 植込み 60/60） |
| ルート添字規約往復検証 | 全 92 マップ × 3 符号、ランダム $S_{26}$＋非零 $d$ で全 97 文字暗号化・復号 | **`276 / 276 PASS`**（全 97 位置で点ごと方程式一致） |
| 恒等マップ整合性監査 | `identity|rk_then_trans|fwd` および `rev` × 3 符号（Carter 全 261,584 窓） | **`6 / 6 PASS`**（`symbolic_table` の `F0`/`F1`/`F2`/`S` 内訳と 1 件単位で一致） |
| 非恒等植込み全 97 文字復元 | 非恒等 12 マップ × 2 符号（非単元 $r(A) \in \{0,2,13,14,\dots\}$、非零 $d$）、Carter 全 261,584 窓走査 | **`24 / 24` 厳密復元**（独立復号で 24 クリブ一致、非植込み窓の偽陽性 `0 / 6,277,992`） |

---

## 3. 本走査および対照群の厳密結果（[results.json](results.json) / [k4_per_map_results.json](k4_per_map_results.json)）

### 3.1 実 K4 × Carter Vol. I（92 マップ × 3 符号 = 276 ジョブ）内訳

| 集計軸 | カテゴリ | ジョブ数 | 総窓評価数 | `SAT` | `UNSAT` | `UNKNOWN` | 総探索ノード |
|---|---|---:|---:|---:|---:|---:|---:|
| **全体** | **Carter Vol. I 全 92 マップ × 3 符号** | **276** | **72,197,184** | **0** | **72,197,184** | **0** | **925** |
| 符号別 | `vig`（K1/K2 主符号） | 92 | 24,065,728 | 0 | 24,065,728 | 0 | 497 |
| 符号別 | `beau` | 92 | 24,065,728 | 0 | 24,065,728 | 0 | 259 |
| 符号別 | `var` | 92 | 24,065,728 | 0 | 24,065,728 | 0 | 169 |
| ファミリー別 | `ragged_4_31x3`（物理 4/31×3 彫刻ルート） | 204 | 53,363,136 | 0 | 53,363,136 | 0 | — |
| ファミリー別 | `k3_restricted`（K3 二重回転制限ルート） | 72 | 18,834,048 | 0 | 18,834,048 | 0 | — |
| 合成順序別 | `rk_then_trans`（換字 → 転置） | 144 | 37,668,096 | 0 | 37,668,096 | 0 | — |
| 合成順序別 | `trans_then_rk`（転置 → 換字） | 132 | 34,529,088 | 0 | 34,529,088 | 0 | — |

- **UNSAT 証明理由の内訳（72,197,184 評価）**:
  - `F0_DOUBLE_ZERO`: `21,794,296` (`30.19%`)
  - `F0_PAIR_COLLISION`: `49,925,240` (`69.15%`)
  - `F1_MODP_TRIPLE_COLLISION`: `477,530` (`0.661%`)
  - `F2_MOD2_INCONSISTENT`: `96` / `F2_MOD2_IMBALANCED`: `1`
  - `S_EXHAUSTED`: `21`（17 ジョブ、最大 199 ノードで完全網羅）
  - `UNKNOWN_NODE_LIMIT`: `0`

### 3.2 対照群比較（全件同一 92 マップ × 3 符号 = 276 ジョブ）

| 対照群 | コーパス・条件 | 総窓評価数 | `SAT` | `UNSAT` | `UNKNOWN` | 総ノード | 実行時間 |
|---|---|---:|---:|---:|---:|---:|---:|
| 無関係書籍 1 | `smith_1923_clean.alpha`（101,906 窓） | 28,126,056 | **0** | 28,126,056 | **0** | 229 | `2.21 s` |
| 無関係書籍 2 | `pg120`（Treasure Island, 261,584 窓） | 72,197,184 | **0** | 72,197,184 | **0** | 657 | `5.84 s` |
| 無関係書籍 3 | `pg36`（War of the Worlds, 261,584 窓） | 72,197,184 | **0** | 72,197,184 | **0** | 109 | `5.78 s` |
| 暗号文シャッフル 1–5 | K4 暗号文シャッフル 5 回 × Carter 全巻 | 360,985,920 | **0** | 360,985,920 | **0** | `1,419–17,401`/回 | 計 `32.6 s` |

---

## 4. 証明範囲と残されたギャップ（Outstanding Gaps）

### 完全証明された範囲
- **Carter Vol. I（1923 年 Doran クリーニング版、261,680 字、SHA-256 `c92f2842...`）**の連続 97 文字窓 × **凍結 92 転置マップ（`ragged_4_31x3` および `k3_restricted`、両合成順序・鍵順逆両向き）** × **3 符号（`vig`, `beau`, `var`）** × **全 $26!$ 未知共有置換＋任意単一指標 $d$** の組合せには、実 K4 の 24 クリブを同時充足する解は 1 件も存在しない。

### 残された未検証領域（本証明の射程外）
1. **ルート族の限定性**: 物理 4/31×3 彫刻ルートと K3 制限ルート以外の一般列転置・任意転置は本有限 92 マップに含まれない。
2. **インデル・OCR 欠落・版差**: 1 文字の挿入・欠落（indel）は連続窓の添字をずらすため、特に非連続鍵位置を参照する `trans_then_rk` では本厳密一致証明の対象外となる（Doran 1923 以外の別版・未公開発掘日誌・Vol. II/III も対象外）。
3. **複数独立タブロー（Quagmire IV 型）および動的タブロー**: 平文・暗号文・鍵で異なる置換表を用いる場合、または位置ごとに指標・表が変化する機構は、単一共有一対一写像 $r$ の仮定外である。
4. **別出典テキスト**: Carter Vol. I 以外の歴史文書・未同定書籍に対する存在性は本実験から排除されない。

---

## 5. 再現コマンド

```powershell
cargo build --release -j 2 --manifest-path experiments/running_key_followup/symbolic_routes/solver_rs/Cargo.toml
python experiments/running_key_followup/symbolic_routes/verify_and_freeze.py
python experiments/running_key_followup/symbolic_routes/run_symbolic_routes.py
python experiments/running_key_followup/symbolic_routes/audit_hardest_21.py
```
