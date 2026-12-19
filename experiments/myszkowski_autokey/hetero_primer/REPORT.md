# 異長プライマー（$L \neq w$）Myszkowski × 任意未知プライマー PT/CT-Autokey 厳密閉包レポート（Wave A）

- **関連レポート（不変保持）**: [experiments/myszkowski_autokey/PT_AUTOKEY_REPORT.md](../PT_AUTOKEY_REPORT.md)（同レポート §4 で `未検証 (Open)` とされていた異長プライマー $L \neq w$ 領域を厳密に閉包）
- **結論区分**: **証明した範囲で解なし**（`w = 4..7` 全任意タイ弱順序 `46,684` ＋ `w = 8..16` 辞書・資料タイ弱順序 `103,627` ＝ 重複なし `150,311` 経路 × プライマー長 `L = 1..16` × `{PT, CT}` × `{Sub->Trans, Trans->Sub}` × `{fwd, inv}` × `{STD, KRYPTOS}` × `{Vig, Beau, VarBeau}` ＝ **計 115,438,848 厳密検査、各検査で全 $26^L$ 未知プライマーを解析網羅**し、実 K4 の生存は **`0` 件**、実行時間 `0.66 s`）。
- **予測対象だった未知位置**: 1 件でも整合する経路・プライマー長 $L$ が存在すれば、公開平文を含む剰余類上の全未知位置（`L ≤ 16` で未知 73 文字中 58〜73 文字）が厳密に強制される仮説。

## 1. 完全盲検 97 文字陽性対照（$L \neq w$, 4 件）

全 `115,438,848` 検査から経路・順序・向き・文字表・モード・プライマー長 $L$・未知プライマーを一切与えずに走査した結果、**4/4 件すべてで真の構成が一意生存（`total_survivors = 1`）**した。

| 対照 | 真の経路（幅 $w$） | $L$ | 種別 | 順序・向き・文字表・モード | 実行時間 | 全生存数 | 一致 |
|---|---|---:|---|---|---:|---:|---|
| 1 | `arb_w7_0202101` (`w=7`) | `11` | `PT` | `Sub->Trans / fwd / KRYPTOS / Vig` | `0.69 s` | **1** | **1/1** |
| 2 | `dict_w10_PALIMPSEST` (`w=10`) | `6` | `CT` | `Trans->Sub / inv / STD / Beau` | `0.67 s` | **1** | **1/1** |
| 3 | `arb_w6_211210` (`w=6`) | `13` | `PT` | `Trans->Sub / fwd / STD / VarBeau` | `0.66 s` | **1** | **1/1** |
| 4 | `dict_w12_ABANDONMENTS` (`w=12`) | `5` | `CT` | `Sub->Trans / inv / KRYPTOS / Vig` | `0.67 s` | **1** | **1/1** |

## 2. 実 K4 厳密全数結果

- **総検査数**: `150,311 routes × 16 lags × 48 settings = 115,438,848`（各設定で全 $26^L$ 任意未知プライマーを厳密網羅）
- **実 K4 生存数**: **`0` 件**（`0.66 s`）
- **生成物**: [export_routes.py](export_routes.py), [hetero_rs/src/main.rs](hetero_rs/src/main.rs), [verify_and_run.py](verify_and_run.py), [k4_mysz_hetero_results.json](k4_mysz_hetero_results.json)
