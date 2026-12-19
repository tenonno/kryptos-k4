# 事前凍結プロトコル：分割タブロー（共有入力ランク＋独立出力全単射）の識別可能性優先検証（`split_table`）

- **凍結日時**: 2026-12-07（Carter 本走査の是非を判断する Stage 1 識別可能性ゲート前に凍結）
- **所有ディレクトリ**: `experiments/running_key_followup/split_table/`
- **計算制約**: 最大 2 スレッド厳守（`--threads 2`, `cargo build -j 2`）。

---

## 1. 代数モデル定義と一次資料上の名称（Nomenclature）の厳密分離

### 1.1 主代数モデル（`split_ct_out`：平文・鍵共有入力ランク＋独立任意暗号文出力全単射）
2 つの独立した全単射 $r_{\text{in}}, r_{\text{out}}: \{A,\dots,Z\} \to \mathbb{Z}/26\mathbb{Z}$ および単一固定指標 $d \in \mathbb{Z}/26\mathbb{Z}$ を用い、恒等ルート上で
$$r_{\text{out}}(C_i) \equiv r_{\text{in}}(P_i) + r_{\text{in}}(K_i) + d \pmod{26}$$
とする。$r_{\text{out}}$ が任意全単射であるため $d$ は $r'_{\text{out}}(c) = r_{\text{out}}(c) - d$ に完全吸収され、$(r_{\text{out}}, d)$ の存在は次の $r_{\text{in}}$ のみの必要十分条件と等価になる：
1. **等 CT 差分制約（Equal-CT difference constraints）**: $C_i = C_j \implies r_{\text{in}}(P_i) + r_{\text{in}}(K_i) - r_{\text{in}}(P_j) - r_{\text{in}}(K_j) \equiv 0 \pmod{26}$。
2. **異 CT 出力単射性（Distinct-CT output-injectivity）**: $C_i \ne C_j \implies r_{\text{in}}(P_i) + r_{\text{in}}(K_i) \not\equiv r_{\text{in}}(P_j) + r_{\text{in}}(K_j) \pmod{26}$。

K4 の 24 クリブには 14 種類の異なる暗号文文字しか出現しないため、等 CT 差分制約は **$24 - 14 = 10$ 本の線形方程式**（うち 0-indexed `27`/`65` の $C_{27}=C_{65}=P, P_{27}=P_{65}=R$ は $K_{27} = K_{65}$ を強制し、残る 9 本が ~22 変数の $r_{\text{in}}$ に課される）に過ぎない。また全方程式の係数和が 0 であるため、任意の並進 $r_{\text{in}}(x) \mapsto r_{\text{in}}(x) + t$ と単元乗算 $r_{\text{in}}(x) \mapsto u \cdot r_{\text{in}}(x)$ が許容ゲージとなり、1 文字を $r_{\text{in}}(x_0) = 0$ に固定したうえで $\mathbb{F}_{13}$ 射影正規化を 100% 健全に適用できる。

### 1.2 一次資料上の歴史的 ACA Quagmire IV 名称との区別（`aca_quag4_pt_out`）
American Cryptogram Association（ACA, `cryptogram.org`）の標準定義における歴史的 **Quagmire IV** は、平文アルファベット $A_P$ と異なる暗号文アルファベット $A_C$ を持ち、**指標鍵文字 $K_i$ は暗号文アルファベット $A_C$ 側で整列し、平文アルファベット $A_P$ の固定指標文字 $I_P$ の下に配置する**。代数化すると
$$r_C(C_i) - r_C(K_i) \equiv r_P(P_i) - r_P(I_P) \pmod{26}$$
となり、**暗号文 $C_i$ と鍵 $K_i$ が $r_C$ を共有し、平文 $P_i$ が独立全単射 $r_P$ を持つ**（K4 の 24 クリブには 13 種類の平文文字が出現するため、等 PT 差分制約は $24 - 13 = 11$ 本）。本実験では名称と代数を明確に分離し、主モデル `split_ct_out` に加えて歴史的 ACA 整列 `aca_quag4_pt_out` も同一の Stage 1 識別可能性ベンチマークで併せて評価する。

---

## 2. Stage 1 識別可能性優先ゲート（Carter 本走査前）

1. **実行前検証**: $N=6$ 全列挙オラクル（300 件）、$N=10$ Z3 独立交差検証（30 件）、$N=26$ 植込み全 97 文字対照（`split_ct_out` 20 件＋`aca_quag4_pt_out` 10 件、独立再暗号化検証）。
2. **識別可能性ベンチマーク（Carter 非参照、分離生成）**:
   - **真の出典窓（植込み 30 件、`pg84`）** vs **無関係書籍窓（`smith_1923`, `pg120`, `pg36` 各 5,000 窓＝計 15,000 窓）** vs **K4 文字度数保存シャッフル対照（5 回 × 5,000 窓＝計 25,000 窓）**。
   - **保留 13 文字（`EASTNORTHEAST`）真予測診断**: `BERLINCLOCK`（11 文字）のみを条件としたとき、13 位置の許容平文ドメインサイズ・除外数・強制精度を実測する。
3. **判定ゲート**:
   - 無関係書籍窓またはシャッフル対照で多数の厳密 24 クリブ共同 SAT 証人（例：無関係窓の $\ge 0.5\%$ 以上）が生成される場合、本緩和モデル（24 クリブ上での自由な出力全単射）は**非識別（uninformative）**と結論し、92 マップの再走査や大規模 Carter 走査は行わず、独立再暗号化済みの無関係ランダム証人および自由度解析を報告する。
   - 識別的（無関係窓・シャッフルでの SAT 率が極めて低い）場合のみ、有界な Carter 厳密走査を凍結実行し、タイムアウトを `UNKNOWN` として報告する。
