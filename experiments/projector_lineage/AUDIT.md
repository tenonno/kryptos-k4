# Audit of `projector_lineage` Prior to `phase_bounds` Extension

本監査ドキュメントは、`experiments/projector_lineage/phase_bounds/` への拡張に先立ち、`projector_lineage` の数理的定義・計数規約・比較対照・外部検証範囲を厳密に精査・明文化したものである。

---

## 1. 完全な `(key, pi)` 補完数 vs 正規剰余割り当て数（Canonical Residue Assignments）

- `k4_projector_transfer.py` が報告した `exact_count` は、**活性剰余類 $R \le p$ 上の正規鍵剰余ベクトル** $(k_0 = 0, k_1, \dots, k_{p-1})$ の個数である。
- 1 つの正規鍵剰余ベクトルに対応する完全な `(key, pi) ∈ Z_26^p × S_26` の個数は次式で与えられる：
  $$N_{\text{full}}(\text{per canonical } k) = 26 \times 26^{\,p - R} \times (26 - |S_{\text{obs}}|)!$$
  - `26`：位相並進冗長性（$k_r \mapsto (k_r + \Delta) \bmod 26$, $\pi(s) \mapsto \pi((s - \Delta) \bmod 26)$）による自由度。
  - $26^{p-R}$：既知クリブが一度も踏まない非活性剰余類（$p - R$ 個）の自由度。
  - $(26 - |S_{\text{obs}}|)!$：既知クリブに出現しない暗号文字スロットに対する出力全単射 $\pi$ の自由補完数。
- **帰結**:
  - 正規解数が **`0`** のとき、完全 `(key, pi)` 解数も厳密に **`0`**（代数的不能証明は完全）。
  - 正規解数が **$> 0$** のとき（例：$p=11$ 孤立証人 $|S_{\text{obs}}|=14$）、完全補完数は $26 \times 12! \approx 1.24 \times 10^{10}$ 通り存在する。したがって `phase_bounds/` では**完全平文数ではなく、観測位置上の重複排除済み位相関数数および制約充足（feasibility）**を明示的に計数する。

---

## 2. 任意出力全単射 $\pi \in S_{26}$ における符号等価性（`add` ≡ `sub`）

- 任意の未知出力全単射 $\pi \in S_{26}$ を許すとき、加算型（`add`: $C_i = \pi((k_{r(i)} + p_i) \bmod 26)$）と減算／Beaufort 型（`sub`: $C_i = \pi((k_{r(i)} - p_i) \bmod 26)$）は**厳密に代数同型**である：
  $$\pi\!\big((k_{r(i)} - p_i) \bmod 26\big) = \pi_{\text{rev}}\!\big(((-k_{r(i)}) + p_i) \bmod 26\big), \qquad \pi_{\text{rev}}(x) \coloneqq \pi((-x) \bmod 26) \in S_{26}.$$
- `k4_projector_transfer.py` で全条件において `add_count == sub_count` となったのは偶然ではなく、この厳密同型によるものである（`add` と `sub` が別モデルになるのは、反転非対称な**固定既知表** $\pi$ を仮定する場合のみ）。したがって `phase_bounds/` では任意 $\pi \in S_{26}$ に対して `add` のみを重複なく求解すれば `sub` も同時証明される。

---

## 3. 単一マッチシャッフル vs 母集団統計推論

- `projector_lineage` で実施した `matched_null_K4_shuffle` は **`N = 1` 本のみ**であり、退化境界の定性的例示には使えるが、**「K4 が帰無母集団に対して異常に少ない（unusual minimum）」という統計主張は一切できない**。
- `phase_bounds/` では、同一パイプラインで **`N = 100` 本（$\ge 99$ 本）のマッチ帰無シャッフル**を実行し、飽和率（解 $\ge 1$ を許すシャッフル割合）、中央値・四分位範囲、および経験的片側 $p$ 値 $(1 + \#\{\text{null} \le \text{K4}\}) / (1 + N)$ を算出する。

---

## 4. 最初の 1 証人復号 vs 全解共通の論理的強制文字（Logically Forced Letters）

- `projector_lineage` の `bc_only_pred` は、2,000 件超の解が存在する中で**最初の 1 証人（`witnesses[0]`）のみ**を用いて `ENE` を復号していた（解の順序に依存する恣意的な代表値）。
- 1 ブロック全体を秘匿して予測を報告する際（`BC → ENE` または `ENE → BC`）に数理的に正当な予測は、**全生存解の共通部分（論理的強制文字）**、すなわち「すべての生存正規証人が同一の文字 $P_j = a$ を出力する位置のみを出力し、1 つでも異なる解が存在する位置および未観測暗号文字は `?` で棄権する」基準である。`phase_bounds/` ではこの厳密な全解強制基準を実装する。

---

## 5. `p = 6, delta = 3` 全 97 破断位置の人間検証可能証明書（1-based 座標）

独立スクリプト [phase_bounds/verify_p6_d3_certificate.py](phase_bounds/verify_p6_d3_certificate.py)（出力 [phase_bounds/p6_d3_human_certificate.json](phase_bounds/p6_d3_human_certificate.json)）により、**1-based 座標 `1..97`**（`ENE = 22..34`, `BC = 64..74`）の全 97 破断位置（`b = 1` 無スリップ＋`b = 2..97` 全 96 破断）が、わずか **8 区間・すべて 2 位置の同剰余類矛盾**で手計算検証可能であることを確認した（さらに同剰余類矛盾は単一 $\pi$ の巡回シフトすら仮定しないため、6 個の完全独立な任意換字表 $\pi_0,\dots,\pi_5 \in S_{26}$ すら同時に排除する）：

| 1-based 破断位置区間 $b$ | 位置数 | 同剰余類 $r \pmod 6$ | 矛盾する 2 位置（1-based, `PT→CT`） | 手計算チェック |
|---|---:|---:|---|---|
| `b = 1`（無スリップ） | 1 | `0` | `25 (T→V)` & `67 (L→V)` | $67 - 25 = 42 \equiv 0 \pmod 6$、`T ≠ L` なのに同暗号字 `V` |
| `b ∈ [2..22]` | 21 | `3` | `25 (T→V)` & `67 (L→V)` | 双方 $\ge b$ で同剰余、`T ≠ L` なのに同暗号字 `V` |
| `b ∈ [23..31]` | 9 | `3` | `22 (E→F)` & `31 (E→G)` | $31 - 22 = 9 \equiv 3 \pmod 6$、跨ぎ `+3` で同剰余、`E == E` なのに `F ≠ G` |
| `b = 32` | 1 | `4` | `23 (A→L)` & `32 (A→K)` | $32 - 23 = 9 \equiv 3 \pmod 6$、跨ぎ `+3` で同剰余、`A == A` なのに `L ≠ K` |
| `b = 33` | 1 | `5` | `24 (S→R)` & `33 (S→S)` | $33 - 24 = 9 \equiv 3 \pmod 6$、跨ぎ `+3` で同剰余、`S == S` なのに `R ≠ S` |
| `b = 34` | 1 | `0` | `25 (T→V)` & `34 (T→S)` | $34 - 25 = 9 \equiv 3 \pmod 6$、跨ぎ `+3` で同剰余、`T == T` なのに `V ≠ S` |
| `b ∈ [35..67]`（クリブ間全域含む） | 33 | `2` | `27 (O→Q)` & `72 (O→F)` | $72 - 27 = 45 \equiv 3 \pmod 6$、跨ぎ `+3` で同剰余、`O == O` なのに `Q ≠ F` |
| `b ∈ [68..97]` | 30 | `0` | `25 (T→V)` & `67 (L→V)` | 双方 $< b$ で同剰余、`T ≠ L` なのに同暗号字 `V` |

---

## 6. 74 文字・40 文字ロシア語再現箇所の由来と外部照合範囲の監査

- **74 文字冒頭区間（`upper_ct[0:74]`）**:
  - **由来**: Elonka Dunin の 2003-06-13 公開翻刻（`cyrillic.html`）を Frank Corr の 32 文字表（`CPSolution.html`）で復号。
  - **外部照合**: `CyrillicProjectorAnnouncement.html`（102–116 行・144–147 行）に公開されたロシア語平文 `ВЫСОЧАЙЪИМ ИСКУССТВОМ В ТАЙНОЙ РАЗВЕДКЕ СПИТАЕТСЯ СПОСОБНОСТЬ РАЗРАБОТАТЬ ИСТОЧНИК` と**1 文字単位で外部照合一致**（74/74 文字）。
- **40 文字ホールドアウト区間（第 2 部 `full_ct[810:850]`）**:
  - **由来**: `cyrillic.html` 下段パネルの 780 文字以降を `+3 mod 6` 位相整列で復号。
  - **外部照合の限界（明示）**: `CPSolution.html`・`CyrillicProjectorAnnouncement.html` には第 2 部の全文ロシア語平文は掲載されていないため、**40 文字の往復再暗号化（`encrypt(decrypt(ct)) == ct`）は内部代数的整合チェック**であり、外部照合したのは `CyrillicProjectorAnnouncement.html` の要約（サハロフ、アメリカ、ソ連に関する KGB 文書）に対応するロシア語キーワード 3 語（`САХАРОВ`, `АМЕРИКАН`, `СОВЕТСК`）の出現確認である。

---

## 7. `registry.json` 重複確認（2 回独立位相ジャンプ）

- `H25` は標準 6 モード（$\pi = \text{id}$）および Quagmire III に対するクリブ内 0..2 スキップを検証、`H32` は物理行 25–28 境界の鍵リセットを検証、`H10`/`H41` は中断鍵（Interrupted Key）を検証した。
- **同一の単一任意出力置換 $\pi \in S_{26}$ と単一周期鍵 $k \in \mathbb{Z}_{26}^p$ のもとで 2 回の独立な位相ジャンプ $(b_1, \delta_1, b_2, \delta_2)$ を許す Quagmire II の厳密制約境界**は `registry.json` 上に重複がない新規領域である。
