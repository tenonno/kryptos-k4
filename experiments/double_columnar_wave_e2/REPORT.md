# 二重列転置 1,000×1,000（100 万組）× 周期換字・未知プライマー PT/CT オートキー厳密検証レポート（Wave E2）

- **作業ディレクトリ**: `experiments/double_columnar_wave_e2/`
- **生成物**: [double_col_rs/src/main.rs](double_col_rs/src/main.rs), [verify_and_run_wave_e2.py](verify_and_run_wave_e2.py), [wave_e2_double_col_results.json](wave_e2_double_col_results.json)
- **結論区分**: **証明した範囲で解なし**（Kryptos・ベルリン・カーター関連語 150 語＋英語辞書由来 850 語の重複なし 1,000 単一列転置の全順序対 **`1,000 × 1,000 = 1,000,000` 二重列転置** × `{Sub->Trans, Trans->Sub}` × `{fwd, inv}` × `{STD, KRYPTOS}` ×（周期換字 `p=2..14` `{Vig/VarBeau, Beau}` ＋ 未知プライマー PT/CT オートキー `L=1..12` `{Vig, Beau, VarBeau}`）＝ **計 `784,000,000` 厳密検査、各検査で全 $26^p$ / $26^L$ 未知鍵を網羅**し、実 K4 の生存は **`0` 件**、実行時間 `3.74 s`）。
- **予測対象だった未知位置**: 1 件でも整合する組が存在すれば、被覆剰余類上の全未知位置（`p ≤ 14` / `L ≤ 12` で未知 73 文字中およそ 65〜73 文字）を一意に予測する仮説。

## 1. 完全盲検 97 文字陽性対照（3 件、各 7.84 億検査から復元）

| 対照 | 真の構成（二重列転置・換字・鍵長） | 実行時間 | 全ヒット数 | 一致 |
|---|---|---:|---:|---|
| 1 | `KRYPTOS × ABSCISSA`, `Periodic`, `Sub->Trans / fwd / KRYPTOS / Vig / p=10` | `3.81 s` | **1** | **1/1** |
| 2 | `BERLIN × SHADOWS`, `PT-Autokey`, `Trans->Sub / inv / STD / Beau / L=9` | `3.73 s` | **1** | **1/1** |
| 3 | `LANGLEY × CARTER`, `CT-Autokey`, `Sub->Trans / inv / KRYPTOS / VarBeau / L=6` | `3.73 s` | **1** | **1/1** |

## 2. 実 K4 厳密全数結果

- **総検査数**: `1,000,000` 二重列転置 × `784` 設定 ＝ **`784,000,000` 厳密検査**（各検査で全 $26^p$ / $26^L$ 鍵を解析網羅）
- **実 K4 ヒット数**: **`0` 件**（`3.74 s`）
