# Prior Coverage Audit & Algebraic Equivalence Map (`projector_lineage`)

本ドキュメントは、Frank Corr による *Cyrillic Projector*（Quagmire II 型）の K4 への限定的転移検証に先立ち、既存リポジトリの検証済みモデルとの代数的等価性・重複・未カバー領域を厳密に整理したものである。既棄却モデルの単なる名称変更（relabelling）を新発見と誤認することを防ぐ。

---

## 1. K1/K2（Quagmire III）と Cyrillic Projector（Quagmire II）の代数的役割比較

| 彫刻 / 暗号 | 暗号族 | 平文ランク $p_i$ | 周期鍵ランク $k_{r(i)}$ | 出力行 $\pi$ | 暗号化式 | 固定点（$C_i = P_i$）の帰結 |
|---|---|---|---|---|---|---|
| **K1 / K2** (`KRYPTOS` 表 + `PALIMPSEST` / `ABSCISSA`) | **Quagmire III** | 鍵付き表 $\pi^{-1}(P_i)$ | 鍵付き表 $\pi^{-1}(K_{r(i)})$ | 同一鍵付き表 $\pi$ | $C_i = \pi((\pi^{-1}(P_i) + \pi^{-1}(K_{r(i)})) \bmod 26)$ | **$C_i = P_i \implies \Delta_{r(i)} \equiv 0 \pmod{26}$**（同剰余類全文字が恒等写像になり即矛盾） |
| **Cyrillic Projector** (`ТЕНЬ`+`ШЦЧ` 表 + `МЕДУЗА`) | **Quagmire II** | **標準順** $r_{\text{std}}(P_i)$ | **標準順** $r_{\text{std}}(K_{r(i)})$ | 鍵付き巡回行 $\pi_{\text{CP}}$ | $C_i = \pi((r_{\text{std}}(P_i) + r_{\text{std}}(K_{r(i)})) \bmod M)$ | $C_i = P_i$ は $\pi((p_i + k_{r(i)}) \bmod M) = P_i$ のみであり、**$k_{r(i)} = 0$ を強制しない** |

- **重要な代数的帰結**: K4 における 2 つの自己暗号化固定点（位置 32 `S→S`, 位置 73 `K→K`）は **Quagmire III**（任意 $\pi \in S_{26}$ を含む）では直ちに同剰余類の恒等矛盾を引き起こすが、**Quagmire II（Cyrillic Projector 型）では固定点矛盾は生じない**。代わりに、Quagmire II は次の**厳密スロット等式・不等式制約**に従う：
  $$C_i = C_j \iff (p_i + k_{r(i)}) \equiv (p_j + k_{r(j)}) \pmod{26}, \qquad C_i \neq C_j \iff (p_i + k_{r(i)}) \not\equiv (p_j + k_{r(j)}) \pmod{26}$$
- **位相並進冗長性（Phase Translation Redundancy）**: すべての鍵剰余に定数 $\Delta$ を加算し $k_r' = (k_r + \Delta) \bmod 26$、同時に出力全単射を巡回シフト $\pi'(s) = \pi((s - \Delta) \bmod 26)$ とすると、暗号文は完全に不変である。したがって一般性を失わず **$k_0 = 0$** に正規化でき、鍵空間は $26^{p-1}$ に厳密縮約される。

---

## 2. 既存リポジトリ検証との等価性・重複マップ

| 既存実験 / 仮説 ID | 検証済みモデル範囲 | Quagmire II（Cyrillic Projector 型）との代数的関係・重複 | 残余の未検証ギャップ |
|---|---|---|---|
| **`H01`**（周期的多表換字） | $p=1..26$ の Vigenère / Beaufort / Variant および任意 $\pi \in S_{26}$ の **Quagmire III**（固定点矛盾で完全排除）；一般周期換字は IoC $\le 0.0440$ の統計評価。 | 固定点排除は **Quagmire III** 固有であり、任意 $\pi \in S_{26}$ の **Quagmire II** には直接適用できない。一般周期全単射 $(26!)^p$ の IoC 統計とは異なり、Quagmire II は全剰余類が**単一の巡回出力置換 $\pi$** を共有する強い構造を持つ。 | 任意 $\pi \in S_{26}$ の Quagmire II に対する全 $(k_0,\dots,k_{p-1})$ 厳密制約求解（および 1 回位相スリップ）は未実施。 |
| **`H14`**（Running Key & Quagmire IV スキャン） | 50×50 鍵付き表×26 シフトの Quagmire IV 復元鍵列スキャン（英語フレーズなし）。 | 特定 50×50 辞書表の鍵列検査であり、任意 $\pi \in S_{26}$ の周期 Quagmire II + 位相スリップではない。 | 任意出力置換 $\pi \in S_{26}$ と疎な位相スリップの厳密境界。 |
| **`H25`**（非周期ヌル挿入・クリブ内スキップ） | 標準 6 モード ($p=1..12$) および任意 Quagmire III ($p=1..11$) に対するギャップヌル・クリブ内 0..2 スキップ。 | 標準 6 モード（$\pi = \text{id}$）および Quagmire III の 1 回位相ズレは `H25` で既排除。**任意 $\pi \in S_{26}$ の Quagmire II** は含まれていない。 | 任意 $\pi \in S_{26}$ の Quagmire II での 1 回位相スリップ（特に Corr の `3 mod 6` および固定符号付きスリップ $\delta$）。 |
| **`H45`**（未知表 Hill 暗号） | 未知 $\pi \in S_{26}$ 上の 2×2 / 3×3 Hill・アフィン Hill。 | 線形ブロック換字であり、文字単位の周期 Quagmire II とは代数的別族。 | 重複なし。 |
| **`H51`**（本不要 Running Key×転置 & 非標準タブロー） | 225 表 Quagmire III/IV×2,307 転置、右側タブロー非標準抽出。 | ランニングキー＋転置および Quagmire III/IV 対象。 | 任意 $\pi \in S_{26}$ の周期 Quagmire II + 位相スリップは未カバー。 |
| **`H94`**（一般化 Autokey） | 逆方向・2 タップ Fibonacci・異種文字盤 Autokey×転置。 | Autokey（状態依存鍵）であり、周期鍵＋局所位相スリップとは別族。 | 重複なし。 |
| **`H90`**（彫刻右側・物理 28 行タブロー監査） | 物理銅板 28 行タブロー（Extra L ズレ込み含む）の直接 2D 参照・スライディング。 | K4 物理タブロー固有の表構造を既検証。本実験の探索的 Kryptos パネル表（`KRYPTOS`, `PALIMPSEST`, `ABSCISSA`）は既存既知表の再確認（明示的探索枠）にとどめる。 | 任意出力置換 $\pi \in S_{26}$ は物理タブローに依存しない一般枠。 |
| **`keyed_tableau` / `table_neighborhood` / `open_alphabet`** | 未知キーワード表上の**ランニングキー**暗号（周期鍵ではない）。 | ランニングキー（非周期自然英語鍵）が対象。本実験の周期 Quagmire II とは鍵モデルが異なる。 | 周期 Quagmire II（任意 $\pi$）の厳密代数境界。 |
| **`periodic_control`（`inside_crib` 等）** | ランニングキー HMM に対する周期 Vigenère 負対照・周期減衰検証。 | 標準 Vigenère 等の周期対照は既検証。任意 $\pi \in S_{26}$ の Quagmire II + 単一位相スリップの厳密制約求解は未実施。 | 本実験の主対象。 |

---

## 3. 本実験（`projector_lineage`）で新規に確定する厳密領域

1. **既棄却との重複を明示した探索的枠**: Kryptos パネル由来表（`KRYPTOS`, `PALIMPSEST`, `ABSCISSA`）および CP 英語音訳語（`MEDUSA`, `SHADOW`）を出力行 $\pi$ とする Quagmire II（標準 26 文字平文・鍵ランク）を、無スリップ・単一位相スリップで検証（32→26 の恣意的写像は一切作らない）。
2. **新規の厳密代数境界（キーワード推測不要）**: 任意の未知出力全単射 $\pi \in S_{26}$ に対する Quagmire II（加算型 `add`: $s_i = (p_i + k_{r(i)}) \bmod 26$ および Beaufort 型 `sub`: $s_i = (k_{r(i)} - p_i) \bmod 26$）について、
   - **無スリップ（No-Slip）**: $p = 1..12$ の全鍵剰余 $(0, k_1, \dots, k_{p-1}) \in \mathbb{Z}_{26}^{p-1}$ を厳密求解。
   - **単一未知位相スリップ（One-Slip）**: 任意のスリップ位置 $b \in \{1, \dots, 96\}$・固定符号付きズレ $\delta \in \{1, \dots, p-1\}$（Corr の $p=6, \delta=3$ を一次仮説とし、$p=4..10$ の全非零 $\delta$ を別立てで検証）を厳密求解し、**代数不能境界（解 0 件）と退化境界（実 K4 とマッチ帰無の双方で偽解が急増する領域）**を厳密に特定する。
   - **BC のみ予測領域（11 文字）vs 全 24 文字同時制約**、**証人再暗号化（witness re-encryption）**、**未観測文字の棄権（abstention）**、および **合成正例（無スリップ／1 スリップ）・マッチ帰無対照**を同一コードで検証する。
