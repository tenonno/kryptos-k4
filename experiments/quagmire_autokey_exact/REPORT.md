# 任意 26! 文字表上の Quagmire I / II / III オートキー厳密代数検証レポート

- **作業ディレクトリ**: `experiments/quagmire_autokey_exact/`
- **実行スクリプト**: [solve_quagmire_autokey_exact.py](solve_quagmire_autokey_exact.py)
- **結果 JSON**: [k4_quagmire_autokey_exact_results.json](k4_quagmire_autokey_exact_results.json)
- **結論区分**: **証明した範囲で解なし**（計 1,911 設定、各設定で全 $26! \approx 4.03 \times 10^{26}$ 通りの未知文字表および全 26 通りのインジケータシフトを厳密網羅し、**SAT = 0 件・未判定 = 0 件**、総実行時間 `3.589 s`）。
- **既存結果との照合と予測対象だった未知位置**:
  - 既存の `H02`・`H39`・`H94` は `STD`/`KRYPTOS` 表のみ、`H31` は既知 75 キーワード表のみ、`H37` はヒューリスティック SA のみであり、**任意未知 26 文字全単射 $\pi \in S_{26}$ 全体に対する厳密判定は未実施**だった。
  - 本仮説で 1 件でも全単射 $\pi \in S_{26}$ が成立すれば、順方向 CT-Autokey では位置 $L+1 \dots 97$、逆方向 CT-Autokey では位置 $1 \dots 97-L$（最大で未知 73 文字すべて）、PT-Autokey では公開平文から連鎖する全未知位置が一意に予測される。

---

## 1. 代数的定式化と完全盲検陽性対照

未知の文字表を全単射 $x: \{\text{A}\dots\text{Z}\} \to \mathbb{Z}_{26}$ とおくと、Quagmire III の CT-Autokey（順方向 $K_i = C_{i-L}$・逆方向 $K_i = C_{i+L}$）、2 タップ CT-Autokey（$K_i = C_{i-a} \pm C_{i-b}$）、PT-Autokey（$K_i = P_{i-L}$）、および Quagmire II の CT-Autokey は、いずれも未知変数 $x[\text{A}]\dots x[\text{Z}]$ に関する **$\mathbb{Z}_{26}$ 上の連立一次方程式**に帰着する。さらに係数和が $\pm 1$ の単一タップ系では、任意のインジケータ文字による定数シフト $c \in \mathbb{Z}_{26}$ が $x$ の定数平行移動ゲージに完全吸収される。

本ソルバーは、方程式に出現しない未出現文字（零列）を自動縮約したうえで、(1) $\mathbb{F}_2$ 上で「全 26 文字でハミング重み 13 に拡張可能」な解空間、(2) $\mathbb{F}_{13}$ 上で「各剰余 $0\dots 12$ が最大 2 回」の解空間、(3) 中国剰余定理（CRT）による全単射結合を厳密列挙した。

- **完全盲検 97 文字陽性対照（未知ランダム $26!$ 文字表、5 件）**:
  - 順方向 `L=5, Vig`（出現 23/26 字）: 復元 `66/66`（出現文字上の全位置 100% 一致）
  - 順方向 `L=11, Beau`（出現 25/26 字）: 一意解 `bijs=1`、復元 `83/83`（100% 一致）
  - 順方向 `L=17, VarBeau`（出現 24/26 字）: 一意解 `bijs=1`、復元 `74/74`（100% 一致）
  - 逆方向 `L=7, Vig`（出現 25/26 字）: 一意解 `bijs=1`、復元 `80/80`（100% 一致）
  - 逆方向 `L=13, Beau`（出現 25/26 字）: 一意解 `bijs=1`、復元 `80/80`（100% 一致）

---

## 2. 実 K4 に対する厳密全数結果（計 1,911 設定 × 全 $26!$ 表）

| ファミリー | 対象範囲 | 設定数 | `SAT` | 未判定 | 厳密排除の内訳 |
|---|---|---:|---:|---:|---|
| **Quagmire III 順方向 CT-Autokey** | `L = 1..21` × `{Vig, Beau, VarBeau}` | 63 | **0** | 0 | `GF2_UNSAT_BALANCE`: 57, `GF13_UNSAT_BALANCE`: 6 |
| **Quagmire III 逆方向 CT-Autokey** | `L = 1..23` × `{Vig, Beau, VarBeau}` | 69 | **0** | 0 | `GF2_UNSAT_BALANCE`: 45, `GF13_UNSAT_BALANCE`: 24 |
| **Quagmire III 2 タップ CT-Autokey** | `1 ≤ a < b ≤ 21` × `±` × 3 モード × 全 26 シフト | 1,260 | **0** | 0 | 全件 `UNSAT_ALL_C`（1,260 / 1,260） |
| **Quagmire III 順方向 PT-Autokey** | `L = 1..5` × `{Vig, Beau, VarBeau}` | 15 | **0** | 0 | `GF2_UNSAT_BALANCE`: 3, `GF13_UNSAT_BALANCE`: 12 |
| **Quagmire II 順・逆 CT-Autokey** | `{STD, KRYPTOS}` × `{fwd, rev}` × `L = 1..21` × 3 モード | 252 | **0** | 0 | `GF2_UNSAT_LINEAR`: 246, `GF13_UNSAT_LINEAR`: 6 |
| **Quagmire I 順・逆 CT-Autokey** | `{STD, KRYPTOS}` × `{fwd, rev}` × `L = 1..21` × 3 モード | 252 | **0** | 0 | 全件直接単射矛盾（252 / 252） |
| **合計** | **全 $26!$ 文字表 × 全 26 インジケータ** | **1,911** | **0** | **0** | **100.0% 厳密 `UNSAT`（`3.589 s`）** |

---

## 3. 再現コマンド

```powershell
python experiments/quagmire_autokey_exact/solve_quagmire_autokey_exact.py
```
