# 事前凍結プロトコル：片側固定タブロー（STD / KRYPTOS）× もう一方完全自由（$S_{26}$）の厳密検証（`one_fixed_table`）

- **凍結日時**: 2026-12-07（新規 K4 Carter 走査前に凍結）
- **所有ディレクトリ**: `experiments/running_key_followup/one_fixed_table/`
- **計算制約**: 最大 2 スレッド厳守（`--threads 2`, `cargo build -j 2`）。

---

## 1. モデル定義（8 ユニーク構成）・代数的重複監査・先行 H との境界

2 つの役割規約（Role A: 平文・鍵共有入力ランク $r_{\text{in}}$＋独立暗号文出力 $r_{\text{out}}$、Role B: 歴史的 ACA Quagmire IV 規約＝暗号文・鍵共有 $r_C$＋独立平文 $r_P$）のそれぞれに対し、片方の表を `STD` または彫刻記載 `KRYPTOS` に固定し、もう一方の表を辞書制限なしの全置換 $S_{26}$（任意単一指標 $d \in \mathbb{Z}/26\mathbb{Z}$）とする **8 構成**を凍結対象とする：

| ID | モデル名 | 方程式（$\bmod 26$） | 固定表 | 自由表 ($S_{26}$) | 歴史的 ACA 名称との対応 | 厳密求解アルゴリズム |
|---|---|---|---|---|---|---|
| 1–2 | `RoleA_in_STD` / `_KRY` | $r_{\text{out}}(C_i) \equiv r_{\text{in}}^{\text{fix}}(P_i)+r_{\text{in}}^{\text{fix}}(K_i)+d$ | $r_{\text{in}}$ | $r_{\text{out}}$ | $r_{\text{in}}=\text{STD}$ は共有入力型出力混合表 | $O(24)$ 等 CT 一致＋異 CT 単射性（$d$ 吸収） |
| 3–4 | `RoleA_out_STD` / `_KRY` | $r_{\text{in}}(P_i)+r_{\text{in}}(K_i)+d' \equiv r_{\text{out}}^{\text{fix}}(C_i)$ | $r_{\text{out}}$ | $r_{\text{in}}$ | 固定出力表＋未知共有入力表 | 非同次 CRT+RREF（並進により $d' \in \{0, 1\}$ の 2 偶奇へ厳密帰着） |
| 5–6 | `RoleB_in_STD` / `_KRY` | $r_P(P_i) \equiv r_C^{\text{fix}}(C_i)-r_C^{\text{fix}}(K_i)-d$ | $r_C$ | $r_P$ | $r_C=\text{STD}$ は **ACA Quagmire I** | $O(24)$ 等 PT 一致＋異 PT 単射性（$d$ 吸収） |
| 7–8 | `RoleB_out_STD` / `_KRY` | $r_C(C_i)-r_C(K_i)-d \equiv r_P^{\text{fix}}(P_i)$ | $r_P$ | $r_C$ | $r_P=\text{STD}$ は **ACA Quagmire II** | 全 $d \in 0..25$ に対する重み付き差分グラフ連結成分＋ビットマスク非交差シフト |

- **代数的重複監査**: `STD` と `KRYPTOS` は $\mathrm{AGL}(1, \mathbb{Z}/26\mathbb{Z})$ において非同値（直接検証済み）であり、Role A（$P, K$ 対称）と Role B（$C, -K$ 対称）も非同値であるため、全 8 モデルは互いに代数的重複を持たない。
- **出典非依存の決定論的障害の有無**: 8 モデルはいずれも 24 方程式すべてに窓文字 $K_i$ が現れるため、出典 $K$ に依存しない無条件の矛盾は存在しない（恒等ルート・Role A では 0-indexed `27`/`65` の $C_{27}=C_{65}=P, P_{27}=P_{65}=R$ により出典依存の必要条件 $K_{27}=K_{65}$ が生じる）。
- **先行研究との非重複**: `H14`/`keyed_tableau`（出典未知・辞書鍵語表）、`carter_volume_rk`/`sources`（両表とも `STD` または `KRYPTOS` 固定）、`symbolic_table`（単一共有一致 $r_{\text{in}} = r_{\text{out}} \in S_{26}$）、`split_table`（両表自由 $S_{26}\times S_{26}$、非識別）のいずれとも重複しない中間モデルである。

---

## 2. 事前凍結の検証・走査範囲

1. **実行前検証**: $N=6$ 全列挙オラクル（400 件）、K1/K2 彫刻実例往復検証（4 KRYPTOS 固定モデル）、全 8 モデル × 各 2 件＝**16 件の独立全 97 文字植込み陽性復元**（Carter 全 261,584 窓走査＋独立再暗号化）。
2. **本走査（有限凍結ファミリー）**: Carter Vol. I（1923 年 Doran クリーニング版、261,680 字）の**順方向（261,584 窓）および逆方向（261,584 窓）× 全 8 モデル ＝ 4,185,344 厳密評価**（恒等ルートのみ；対照群が正当化しない限り本有限ファミリー外へ拡張しない）。
3. **対照群**: 無関係 3 書籍（`smith_1923`, `pg120`, `pg36`、計 5,000,592 評価）および K4 暗号文シャッフル 5 回 × Carter 順方向（計 10,463,360 評価）。
4. **BC 単独 ENE ドメイン診断**: 全 8 モデルについて `k3_breach_passage`（Carter 第 5 章 200 窓）および植込み陽性 16 件で、`BERLINCLOCK`（11 文字）単独からの強制・許容 ENE ドメインを比較する。
