# SPEC: 彫刻右タブロー「外枠 `STD` × 本体 `KRYPTOS` 異種表引き（Quagmire I / II 型）」× 転置・自己鍵・1文字誤り 厳密検証

## 1. 背景と目的
彫刻右パネルの Vigenère 表は、上下見出し行（1・28行目）と左見出し列（1列目）が標準アルファベット `STD`（`A–Z`）であり、内側本体が `KRYPTOS` 混合文字表 `KRY`（`KRYPTOSABCDEFGHIJLMNQUVWXZ`）の巡回表になっている。作者の後続作品 *Cyrillic Projector* の一次再現（[../projector_lineage/REPORT.md](../projector_lineage/REPORT.md)）では、外枠の標準見出しで平文と鍵を引き、内側の鍵付き本体を読む方式（Quagmire II 型）が実際に使われていた。また平文軸と暗号文軸が異なるため、K4 の自己暗号化2箇所（33字目 `S→S`, 74字目 `K→K`）による固定点矛盾が生じない。

既存の広幅列転置・AMSCO・自己鍵・1文字誤り許容の厳密検証（[../exact_column_frontier/REPORT.md](../exact_column_frontier/REPORT.md), [../ciphertext_error_robustness/REPORT.md](../ciphertext_error_robustness/REPORT.md), [../ciphertext_error_autokey_columns/REPORT.md](../ciphertext_error_autokey_columns/REPORT.md), [../anomaly_matrix_shifts/REPORT.md](../anomaly_matrix_shifts/REPORT.md)）はすべて同種文字表（$A_P = A_C \in \{\text{STD}, \text{KRY}\}$）のみを対象としており、異種表×転置を扱った [../quagmire4_trans_exact/REPORT.md](../quagmire4_trans_exact/REPORT.md) も 20,860 転置バンク（列転置 `w <= 7` 全順列のみ）かつ周期 `p <= 7`・PT自己鍵 `L <= 5`（片順のみ）で止まっていた（K1 `PALIMPSEST` の `p=10` や K2 `ABSCISSA` の `p=8` が範囲外）。

本実験では、彫刻上の外枠 `STD` と本体 `KRY` を平文・暗号文に割り当てた異種表引きモデルについて、以下の未検証領域を打ち切りなしで厳密判定する。

## 2. 対象範囲
入力はすべて [../../k4/data.py](../../k4/data.py) から読む。異種文字表対は $(A_P, A_C) \in \{(\text{STD}, \text{KRY}), (\text{KRY}, \text{STD})\}$ の2通り。

1. **Part A（誤りなし97字 × 周期換字 `p = 2..12`）**：
   - 換字式：$r_C(C) \equiv r_P(P) + k_t \pmod{26}$（`Vig/Var`、全 $26^p$ 任意鍵で減算型と全単射等価）および $r_C(C) \equiv k_t - r_P(P) \pmod{26}$（`Beau`）。両順（`Sub->Trans`, `Trans->Sub`）× 両向き（`fwd`, `inv`）。
   - **A1（広幅単一不完全列転置）**：幅 `w = 2..15` の全列順 `w!` × `p = 2..12` × 16設定。
   - **A2（AMSCO 転置）**：幅 `w = 3..14` の全列順 `w!`（`chk1, chk2`、偶数幅は `seq1, seq2` を含む）× `p = 2..12` × 16設定。
   - **A3（一般転置バンク ＆ 異常位置シアシフト）**：重複除去済み 20,860 転置バンク（Myszkowski・Rail Fence・格子ルート・K3二重回転等）および全幅 `W = 7..32` の行/列線形シアシフト（50,676転置）× `p = 2..12` × 8設定（転置群が逆置換を含む）。
   - **短周期ホールドアウト予測（`p = 2..4`）**：`BERLINCLOCK`（1始まり 64〜74字目、11字）単独で候補と鍵を選び、モデル選択にも同点解消にも使わない保留語 `EASTNORTHEAST`（22〜34字目、13字）の一致数を採点する。
2. **Part B（暗号文1文字誤り許容 × 周期 `p = 2..12`）**：
   - 誤り型 609 通り（公開24字のうち1字不一致 `sub` 24通り、1字脱落 `del` 98位置×3シフト＝294通り、余分な1字 `ins` 97位置×3シフト＝291通り）。
   - 単一不完全列転置 `w = 2..12` 全列順、および AMSCO `w = 3..11` 全列順 × `p = 2..12` × 16設定。
3. **Part C（異種 PT/CT 自己鍵 × 単一列転置 `w = 2..14` 全列順 × 初期鍵長 `L = 1..12`）**：
   - フィードバック文字 $F_{t-L}$（$F \in \{\text{PT}, \text{CT}\}$）を引く鍵軸 $A_K \in \{\text{STD}, \text{KRY}\}$ の2通りと、全4符号 $r_C(C_t) \equiv s_P r_P(P_t) + s_K r_K(F_{t-L}) \pmod{26}$（$s_P, s_K \in \{-1, +1\}$、$t < L$ は任意の初期鍵 $k_0 \dots k_{L-1} \in \mathbb{Z}_{26}^L$）をすべて網羅する。
   - 両順（`Sub->Trans`, `Trans->Sub`）× 両向き（`fwd`, `inv`）＝ 各 `(w, L)` につき $2 \times 2 \times 4 \times 2 \times 2 \times 2 = 128$ 設定。

## 3. 新しく予測できる未知文字の位置
- **短周期ホールドアウト（`p = 2..4`）**：`BERLINCLOCK`（64〜74字目）の11字のみで全周期剰余類の鍵値が確定するため、保留語 `EASTNORTHEAST`（22〜34字目）の全13字および未知73字（1〜21, 35〜63, 75〜97字目）すべてを一意に予測できる。
- **全24字整合（`p = 2..12`, `L = 1..12`）**：公開24字（22〜34, 64〜74字目）と同じ鍵剰余類または自己鍵連鎖に入る未知位置（Part A/B では `p <= 12` で最低 58〜73字、Part C では `L <= 12` でプライマー外の最大 61〜73字）が一意に決定される。

## 4. 判定基準と対照実験
- **陽性対照（盲検合成暗号）**：Part A（A1, A2, A3, ホールドアウト）・Part B（`sub`, `del`, `ins`）・Part C（PT/CT 自己鍵 × `STD`/`KRY` フィードバック軸）の各区分から計16件の合成暗号文を生成し、鍵・列順・設定を伏せたまま同一ソルバーに入力して 16/16 回収および独立 Python 再暗号化97字（`del` は98字、`ins` は96字）完全一致を検証する。
- **陰性対照（文字度数保存シャッフル）**：K4 の文字度数を保った無作為シャッフル暗号文（Part A/C は5本、Part B は3本）に同一計算量・同一判定を適用する。
- **結論の分類**：打ち切り件数 `capped = 0` で両立候補が 0件なら `exact`（証明した範囲で解なし）。候補が出た場合は独立 Python 実装で再暗号化照合のうえ、保留語予測または未知領域の英文スコアをシャッフル対照と比較して判定する。

## 5. 計算資源と所要時間見積もり
- スレッド数：CPU 共有のため最大 **4 スレッド**（`THREADS = 4`）。
- ビルド出力：OS の一時ディレクトリ（`TEMP`）に出力し、リポジトリにバイナリを残さない。
- 予想所要時間：Part A 約10〜20秒、Part B 約15〜30秒、Part C 約10〜20秒（対照込み合計 1〜2分以内）。
