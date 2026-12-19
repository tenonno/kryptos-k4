# 暗号文トリガー不規則鍵歩進（Reset / Stutter / Double-Step）× 20,860 転置 厳密全探索レポート（Wave E3）

- **作業ディレクトリ**: `experiments/interrupted_trans_wave_e3/`
- **生成物**: [interrupted_rs/src/main.rs](interrupted_rs/src/main.rs), [verify_and_run_wave_e3.py](verify_and_run_wave_e3.py), [wave_e3_interrupted_results.json](wave_e3_interrupted_results.json)
- **結論区分**: **証明した範囲で解なし**（20,860 転置 × `{Sub->Trans, Trans->Sub}` × 28 トリガー集合（単一文字 `A..Z`, `AEIOU`, `KRYPTOS`）× 3 不規則歩進則（`Reset`, `Stutter`, `DoubleStep`）× `p = 2..14` × `{STD, KRYPTOS}` × `{Vig/VarBeau, Beau}` ＝ **計 `182,148,720` 厳密検査、各検査で全 $26^p$ 任意未知鍵を網羅**し、実 K4 の生存は **`0` 件**、実行時間 `0.64 s`）。
- **予測対象だった未知位置**: 1 件でも整合すれば、被覆鍵位置上の未知 73 文字すべてを一意に復号できる仮説。

## 1. 完全盲検 97 文字陽性対照（3 件、各 1.6〜1.7 億検査から復元）

| 対照 | 真の構成（転置・トリガー・歩進則・文字表・モード・周期） | 実行時間 | `SAT` | 1 位復元 |
|---|---|---:|---:|---|
| 1 | `col_w7_3051624`, `Sub->Trans`, `trig=KRYPTOS`, `Reset`, `KRYPTOS/Vig`, `p=10` | `0.59 s` | `2` | **`97/97` 完全復元** |
| 2 | `amsco_w6_s2_chk_415032`, `Trans->Sub`, `trig=AEIOU`, `Stutter`, `STD/Beau`, `p=8` | `0.57 s` | `1` | **`97/97` 完全復元** |
| 3 | `dbl_rotCW10_rotCCW11`, `Sub->Trans`, `trig=X`, `DoubleStep`, `KRYPTOS/Vig`, `p=7` | `0.59 s` | `2` | **`97/97` 完全復元** |

## 2. 実 K4 およびシャッフル対照（3 件）

- **実 K4**（`0.64 s`, `182,148,720` 検査）: **`SAT = 0`**
- **シャッフル対照 3 件**: 全 3 件とも **`SAT = 0`**
