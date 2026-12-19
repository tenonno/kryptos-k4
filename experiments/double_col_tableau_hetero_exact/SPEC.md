# H282 仕様書：彫刻右タブロー異種表引き（外枠 `STD` × 本体 `KRYPTOS`：Quagmire I / II 周期換字 ＆ 非線形クロス軸異種自己鍵）× 二重不完全列転置 厳密検証

## 1. 選定理由と既存検証との境界

- **資料的・物理的根拠**:
  1. 彫刻右パネルの Vigenère 表には、K1・K2（内側本体のみを使う同種表 Quagmire III）では未使用の外枠標準見出し `STD`（`A–Z`）が上下および左端に刻まれている。作者の後続作品 *Cyrillic Projector*（[REPORT.md](../projector_lineage/REPORT.md)）では、実際にこの「外枠 `STD` で平文・鍵を引き、内側混合本体で暗号文を読む」異種表引き（Quagmire II 型）が使われていた。
  2. 平文軸 $A_P$ と暗号文軸 $A_C$ が異なるため、K4 の自己暗号化2箇所（33字目 `S→S`, 74字目 `K→K`）において $\text{rank}_{\text{STD}}(\text{S})=18 \ne 6=\text{rank}_{\text{KRY}}(\text{S})$、$\text{rank}_{\text{STD}}(\text{K})=10 \ne 0=\text{rank}_{\text{KRY}}(\text{K})$ となり、同種表で生じる固定点制約が自然に解消される。
  3. さらに異種表での自己鍵（PT/CT-Autokey）では、フィードバック文字 $F_{t-L}$ を外枠 `STD` で引くか内側 `KRYPTOS` で引くかによって `STD ↔ KRYPTOS` 間の**非線形置換ブリッジ**が生じ、同種表自己鍵とは全く異なる非周期ストリームを生成する。
- **既存実験との重複確認（完全未検証の穴）**:
  - [H117](../tableau_hetero_trans_exact/REPORT.md) は外枠 `STD` × 本体 `KRYPTOS` の異種周期換字（$p=2..12$）および異種 PT/CT-Autokey（$L=1..12$）を**単一**転置のみで検証し、「二重列転置」を明示的に範囲外として残していた。
  - 一方、二重不完全列転置を厳密検査した [exact_double_columns](../exact_double_columns/REPORT.md)・[exact_calibration_routes](../exact_calibration_routes/REPORT.md)・[H125](../double_col_nonconsecutive_exact/REPORT.md)・[H279](../double_col_same_and_k12_closure/REPORT.md)・[H280](../double_col_autokey_exact/REPORT.md) はすべて同種表（$A_P = A_C \in \{\text{STD}, \text{KRYPTOS}\}$）のみであり、異種表対 $(A_P, A_C) \in \{(\text{STD}, \text{KRYPTOS}), (\text{KRYPTOS}, \text{STD})\}$ × 二重列転置は**周期換字・自己鍵ともに全幅・全層で未検証**だった。

## 2. 対象範囲（全 25,296 非冗長厳密設定）

入力暗号文97字・文字表（`STD`, `KRYPTOS`）・公開平文（22〜34字目 `EASTNORTHEAST`、64〜74字目 `BERLINCLOCK`）はすべて `k4/data.py` から読み込む。異種文字表対は $(A_P, A_C) \in \{(\text{STD}, \text{KRYPTOS}), (\text{KRYPTOS}, \text{STD})\}$ の2通り。

### Part A：異種表 Quagmire I / II 周期換字（$p = 2..12$ 全 $26^p$ 鍵）× 二重不完全列転置（6,864 非冗長設定 ＝ 27,456 スケジュール）
- **幅ペア（13組、各組とも詰め物なし全順列対 $(\pi_1, \pi_2) \in S_{w_1} \times S_{w_2}$、最大 $8! \times 10! = 146,313,216,000$ 対）**:
  - 同幅ペア：`(6, 6), (7, 7), (8, 8)`（`BERLIN`=6, `KRYPTOS`=7, `ABSCISSA`=8）
  - 異幅ペア：`(6, 8), (8, 6), (7, 8), (8, 7), (7, 9), (9, 7), (7, 10), (10, 7), (8, 10), (10, 8)`（`BERLIN`×`ABSCISSA`, `KRYPTOS`×`ABSCISSA`, `KRYPTOS`×`EAST`間隔9, `KRYPTOS`×`PALIMPSEST`, `ABSCISSA`×`PALIMPSEST`）
- **転置方向・換字層**: 全4方向 `fwd_fwd, inv_inv, fwd_inv, inv_fwd` × 全3層 `S_T1_T2`, 中間サンドイッチ層 `T1_S_T2`, `T1_T2_S`
- **換字式**: $r_C(Y_t) \equiv s_P \, r_P(X_t) + K_{t \bmod p} \pmod{26}$（$s_P \in \{+1, -1\}$、全 $K \in \mathbb{Z}_{26}^p$ で両鍵軸 $A_K \in \{\text{STD}, \text{KRYPTOS}\}$・両鍵符号 $s_K \in \{+1, -1\}$ の全4通りを全単射網羅）× 周期 $p = 2..12$
- **設定数**: $13 \times 4 \times 3 \times 2 \times 2 \times 11 = \mathbf{6,864}$ 非冗長設定（全符号・鍵軸換算 **27,456** スケジュール）。

### Part B：異種表 PT/CT-Autokey（非線形クロス軸を含む全32自己鍵則 × $L = 1..12$ 全 $26^L$ 未知初期鍵）× 二重不完全列転置（18,432 設定）
- **幅ペア（作品核心4組、全順列対 $(\pi_1, \pi_2) \in S_{w_1} \times S_{w_2}$、最大 $7! \times 8! = 203,212,800$ 対）**:
  - `(6, 6), (7, 7), (7, 8), (8, 7)`
- **転置方向・換字層**: 全4方向 `fwd_fwd, inv_inv, fwd_inv, inv_fwd` × 全3層 `S_T1_T2`, `T1_S_T2`, `T1_T2_S`
- **異種自己鍵則（全32則）**:
  - 初期区間 $0 \le t < L$：$r_C(Y_t) \equiv s_P \, r_P(X_t) + k_t \pmod{26}$（任意の未知初期鍵 $k_0 \dots k_{L-1} \in \mathbb{Z}_{26}^L$）
  - 自己鍵区間 $t \ge L$：$r_C(Y_t) \equiv s_P \, r_P(X_t) + s_K \, r_K(F_{t-L}) \pmod{26}$
    - $(A_P, A_C) \in \{(\text{STD}, \text{KRYPTOS}), (\text{KRYPTOS}, \text{STD})\}$（2組）
    - $F \in \{\text{PT} \ (X_{t-L}), \text{CT} \ (Y_{t-L})\}$（2種）
    - フィードバック鍵軸 $A_K \in \{\text{STD}, \text{KRYPTOS}\}$（2軸；$A_K \ne A_P$ または $A_K \ne A_C$ で非線形置換フィードバック）
    - 全4符号対 $(s_P, s_K) \in \{(+1,+1), (+1,-1), (-1,+1), (-1,-1)\}$（4組）
  - 初期鍵長 $L = 1, 2, \dots, 12$
- **設定数**: $4 \times 4 \times 3 \times 32 \times 12 = \mathbf{18,432}$ 設定（Part A＋Part B 合計 **25,296** 設定）。

## 3. 新しく予測できる未知文字の位置と2段階判定基準

### Stage 1：公開語分割ホールドアウト予測試験（`EASTNORTHEAST` → `BERLINCLOCK`）
- **条件**: 22〜34字目 `EASTNORTHEAST`（13字）**のみ**を用いて候補と鍵／初期プライマーを復元する。64〜74字目 `BERLINCLOCK`（11字）は探索・未知73字英語バイグラム採点（`[1..21], [35..63], [75..97]` の確定位置平均対数尤度）・同点処理のいずれにも一切使用しない。
- **対象**: Part A 短周期 $p = 2, 3$ × `(6,6), (7,7), (8,8), (7,8), (8,7)`（480設定）＋ Part B 短初期鍵 $L = 1, 2$ × `(6,6), (7,7), (7,8), (8,7)`（3,072設定）＝ **計 3,552 設定**。
- **対照と合格基準**: 盲検陽性対照 **8件**（Part A 4件＋Part B 非線形クロス軸含む 4件）および文字度数保存シャッフル陰性対照 **8本** に同一の 3,552 設定・採点規則を適用し、保留語 `BERLINCLOCK` **8 / 11 字以上** かつ全シャッフル最大値超えで予測成功とする。

### Stage 2：全 25,296 設定における公開24字厳密判定と未知73字復元
- **予測される未知位置**: 証人が存在する場合、Part A（$p \le 12$）では公開24字が入る全法 $p$ 剰余類上の未知位置（58〜73位置）、Part B（$L \le 12$）では `CT-Autokey` で換字軸 $t \ge L$ の全未知位置（61〜72位置）・`PT-Autokey` でクリブを含む全法 $L$ 連鎖上の未知位置（45〜73位置）が決定論的に確定する。同長0クリブ列の対称閉包を含む全証人共通の強制未知文字を抽出し、独立2Dグリッド実装で97字すべてを再暗号化して照合する。
- **対照実験（同一候補数・同一計算量）**: 実 K4 と全く同じ **全 25,296 設定** を、盲検陽性対照 **6件**（Part A 3件［`8×10 T1_S_T2` 含む］＋Part B 3件［非線形クロス軸 PT/CT-Autokey・`T1_S_T2` 含む］）および文字度数保存シャッフル陰性対照 **5本** に打ち切りなし（`unresolved_timeout = 0`）で適用する（計 $12 \times 25,296 = 303,552$ 厳密ジョブ）。

## 4. 計算資源と事前オラクル検算

- **CPU 共有**: 16論理コア中 **最大 4 スレッド** を使用（予想所要時間：約 25〜35 分）。
- **小規模完全総当たりオラクル**: 起動時に Part A は素数長 $N = 29$（クリブ8字）で `(4,4), (3,5), (5,3)` × 全4方向 × 全3層 × 両異種対 × 2符号 × $p = 2..6$ ×（陽性＋無作為）＝ **1,440 ケース**、Part B は小法 $M = 5$・素数長 $N = 19$（クリブ7字）・非アフィン異種2文字表置換 $(\alpha_0, \alpha_1) \in S_5 \times S_5$ 上で `(3,3), (3,4), (4,3)` × 全4方向 × 全3層 × 全32異種自己鍵則 × $L = 1, 2$ ×（陽性＋無作為）＝ **4,608 ケース**（**合計 6,048 ケース**）について、全 $w_1! \times w_2! \times M^{p\text{ or }L}$ 通りの直接総当たりと高速ソルバーが 6,048 / 6,048 完全一致することを自動検証する。
- **ビルド出力**: Rust バイナリおよび中間ファイルは OS の一時ディレクトリに置き、コミットしない。
