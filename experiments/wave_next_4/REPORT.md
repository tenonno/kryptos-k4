# Wave Next 4 Verification Report (`experiments/wave_next_4`)

4つの新アイデアについて、全件 **合成陽性テスト（100%復元 assert）→ K4 本番全探索 → シャッフル陰性対照（100〜200回）＋非クリブ73文字英語統計** で厳密検証した。

## 総合結論

**4実験すべてで K4 の解・有意な信号は 0 件（明確に棄却）。**

| 実験 | 検証内容 | 検証規模 | 合成陽性 | K4 結果 | 陰性対照比較 | スクリプト / 結果 |
|---|---|---:|:---:|---|---|---|
| **Exp A** | 紙の折りたたみ／鏡像ペア暗号（`23..33`↔`63..73` 鏡像重なり・全93対称軸/平行シフト・2×2アフィン・Feistel・タブロー自己重ね・2〜8段蛇腹折り） | **108,706** 構成 | 11/11 PASS | **0 件** | 200回対照：全13指標で最小 $p = 0.130$（非クリブ IoC `0.035–0.043`） | [exp_a_folding_mirror.py](exp_a_folding_mirror.py) / [exp_a_results.json](exp_a_results.json) |
| **Exp B** | 26枚のカード動的アルファベット（MTF/MTB/SWAP/MOVE_MID/CUT × 124初期表、CT/PT駆動・周期鍵 `p=1..16` 任意鍵一括判定・2リスト連動） | **499,408+** 構成（+`p=1..16`全 $26^p$ 厳密） | 5/5 PASS | **0 件**（B1最大 `8/24`, B3最大 `6/24`） | 200回対照：全パート帰無分布内（B2最小 `p=0.110`, B3 `p=1.000`） | [exp_b_mtf_dynamic.py](exp_b_mtf_dynamic.py) / [exp_b_results.json](exp_b_results.json) |
| **Exp C** | 米国政府・CIA創設法・**CIA World Factbook 1990–92**・冷戦/ベルリン演説・Friedman/Hitt/Kerckhoffs 等 26資料 Running Key | **26資料・6,780,284字**（直接12モード＋`42±3`ファジー＋552ルート併用） | 5/5 PASS | **0 件**（直接最大 `9/24`, ルート併用 `0件`） | 100回対照：全指標 $p \ge 0.802$ | [exp_c_gov_docs_rk.py](exp_c_gov_docs_rk.py) / [exp_c_results.json](exp_c_results.json) |
| **Exp D** | 未来参照 Autokey（`P_{i+k}`/`C_{i+k}`, 列転置併用）＆ 1D/2D **QWERTY / ドイツ語 QWERTZ** キーボード配列暗号 | **1,941,460** 構成（全 $26^k$/$26^p$ 厳密一括） | 16/16 PASS | **0 件**（単層最大 `18/24`, 2D最大 `19/24`） | 200回対照：全パート帰無分布内（非クリブ IoC `0.035–0.041`） | [exp_d_future_ak_qwerty.py](exp_d_future_ak_qwerty.py) / [exp_d_results.json](exp_d_results.json) |
