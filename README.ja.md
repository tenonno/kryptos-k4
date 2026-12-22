# Kryptos K4 — 網羅的暗号解析 & 実寸3D曲面物理光学 研究アーカイブ

[English (README.md)](README.md) | **日本語**

CIA 本部中庭（バージニア州ラングレー）の彫刻 **Kryptos** に残された最後の未解読セクション **K4**（97文字）に対し、古典暗号・組合せ最適化（マルチスレッド **Rust 分枝限定法 / CSP / 状態DAGソルバー**）・大規模コーパス走査（**Project Gutenberg 英語 61,730冊**＋歴史一次資料41ストリーム）・**実寸3D S字曲面物理光学＆凹面鏡面コースティクス**（**Godot 4.7** 3D物理レイキャストと誤差 `< 0.15 mm` で相互検算）・**「本来98文字（`7×14` 完全長方形・1文字脱落）」および規則駆動ダミー除去・実効長シフト厳密検証**・ならびに **Fleissner `10×10`（$4^{25}$）＆180度/裏返しステンシル（$2^{49}$）・世界時計24角回転円筒（$24!\times 24^3$）・紙帯/タブロー多層演算・英単語頭リセット断続鍵・任意全 $26!$ 混合表 Quagmire III** までを、**全313レジストリエントリ（`H00` 基礎統計 ＋ `H01`〜`H312` 対照付き実験）** として体系的に検証・記録した再現可能な研究アーカイブです。

> **現在の結論（`H00`〜`H312`）**  
> **無条件に確定できた未知 K4 平文：0 / 73 文字。**  
> すべての実験は [`experiments/registry.json`](experiments/registry.json) において、「数学的・全数探索で厳密に解なしと証明された領域（`exact`）」「陽性・陰性対照との比較による統計的評価（`statistical`）」「計算上限での探索不検出（`heuristic_search`）」に厳格に分類されており、高自由度暗号による24字クリブ過適合と真の制約を明確に区別できます。

---

## 1. レジストリ統計と証拠分類（[`experiments/registry.json`](experiments/registry.json)）

作業および分類ルールは [`AGENTS.md`](AGENTS.md) に定義されています。

| フィールド | 値 | 件数 | 定義 |
| --- | --- | ---: | --- |
| **`evidence`** | `exact` | **191** | 指定パラメータ空間の打ち切りなし（`unresolved = 0`）での解なし証明、または代数的同値・強制文字の厳密証明 |
| **`evidence`** | `statistical` | **74** | 鍵を伏せた合成暗号（陽性対照）と文字度数保存シャッフル（陰性対照）を伴うホールドアウト統計検定 |
| **`evidence`** | `mixed` | **35** | `exact` な領域絞り込みと、残存候補に対する `statistical` / ハンガリアン大域最尤評価の組み合わせ |
| **`evidence`** | `heuristic_search` | **9** | ビームサーチ・焼きなまし等の計算予算上限での探索不検出（主要な SA 仮説群は後続の `H286`〜`H312` で厳密閉鎖済み） |
| **`evidence`** | `analysis` | **4** | 基礎統計解析および一次資料監査 |
| **`status`** | `ruled_out` | **147** | 対象範囲全体での棄却 |
| **`status`** | `ruled_out_standalone` | **23** | 単独1段機構としての棄却（多層合成は後続の専用実験で検証） |
| **`status`** | `reference` | **143** | 基礎統計、条件付き強制文字の同値証明、識別不能性境界、または統計キャリブレーション |

---

## 2. 対象データと彫刻の物理構造（[`k4/data.py`](k4/data.py), [`k4/sculpture_layout.py`](k4/sculpture_layout.py)）

- **暗号文（97文字・素数長、Friedman 一致指数 IoC = `0.03608` ／ 一様ランダム `0.03846`・英語 `0.0667`）**:
  ```text
  OBKRUOXOGHULBSOLIFBBWFLRVQQPRNGKSSOTWTQSJQSSEKZZWATJKLUDIAWINFBNYPVTTMZFPKWGDKZXTJCDIGKUHUAUEKCAR
  ```
- **公開平文（計24文字既知・残り73文字未知）**:

  | 公開語 | 長さ | 1始まり位置 | Python 0始まりスライス | 対応する暗号文 | 自己暗号化位置 |
  | --- | ---: | :---: | :---: | :---: | :---: |
  | `EASTNORTHEAST` | 13 | `22..34` | `[21:34]` | `FLRVQQPRNGKSS` | `33`字目（0始まり`32`）: `S → S` |
  | `BERLINCLOCK` | 11 | `64..74` | `[63:74]` | `NYPVTTMZFPK` | `74`字目（0始まり`73`）: `K → K` |

- **文字表と銅板レイアウト**:
  - `STD_ALPHABET`: `ABCDEFGHIJKLMNOPQRSTUVWXYZ`
  - `KRYPTOS_ALPHABET`: `KRYPTOSABCDEFGHIJLMNQUVWXZ`
  - 左パネル（全28行）の下4行が K4（25行目の `?` 直後の4文字 `OBKR` ＋ 26〜28行目の各31文字 ＝ 97文字）。
  - 右パネル（全28行 Vigenère タブロー）は上下と左端に標準 `STD` 見出し枠を持ち、通常31列・15行目（`N`行）のみ末尾32列目に **`余分な L`（Extra L）** が突出（一次資料の詳細は [`notes/verified_clues.md`](notes/verified_clues.md)・[`notes/marker_inventory.md`](notes/marker_inventory.md)・[`notes/antipodes_comparison.md`](notes/antipodes_comparison.md) 参照）。

---

## 3. 実験プロトコルと過適合防止設計（[`AGENTS.md`](AGENTS.md)）

1. **2段階クリブ分割盲検ホールドアウト（`Stage 1: EASTNORTHEAST → BERLINCLOCK`）**:
   モデル選択・鍵復元・英語バイグラム採点（保留区間 `64..74` を完全に除外）・同点解消には前半13字 `EASTNORTHEAST` **のみ**を使い、凍結した単一予測で後半11字 `BERLINCLOCK` を1回だけ盲検採点した後、`Stage 2` で公開24字全体の厳密両立性（`unresolved = 0`）を検証します。
2. **同一計算量の陽性対照・度数保存シャッフル陰性対照**:
   学習外実在英文を未知鍵で暗号化した盲検陽性対照（偽陰性ゼロと未知73字復元力の確認）と、K4 の97文字マルチセットを保つシャッフル陰性対照（偽陽性率の計測）に全く同じ探索空間・計算量を適用します。
3. **起動時小規模総当たりオラクル & コード非共有の独立再暗号化検算（`verify.py`）**:
   Rust 高速ソルバーは起動時に小法・短長での素朴全列挙とビット単位で照合してから本探索に入り、得られた証人・陽性対照はソルバーとコードを一切共有しない `verify.py` で全長（97字／98字）再暗号化して照合します。

---

## 4. 検証済み領域の全体マップ（`H00`〜`H312`）

### 4.1 広幅単一転置 CSP・分画暗号・古典複合系（`H01`–`H101`, `H105`, `H116`–`H120`, `H124`）
- **広幅単一列転置・周期ブロック転置**: 幅 $w = 10..16$ 全順列 × 周期 $p = 1..12$（[`H88`](experiments/h88_rust_wide_columnar_csp/)、22.3兆構成を0.86秒で厳密棄却）、周期ブロック転置 $B = 2..14 \times p = 1..12$（[`H100`](experiments/h100_rust_block_trans_csp/)、40.6兆構成＋回転ブロック10.2億構成 解なし）。
- **手動・諜報系複合暗号**: VIC 階段状転置 $w = 7..10 \times p = 2..12$（[`vic_staircase_exact`](experiments/vic_staircase_exact/)・[`vic_staircase_width10`](experiments/vic_staircase_width10/)）、ニコデムス暗号 $w = 8..10$ ＆ 1字置換許容（[`nicodemus_coupled_exact`](experiments/nicodemus_coupled_exact/)・[`nicodemus_one_error`](experiments/nicodemus_one_error/)）、AMSCO $w = 3..16$ 完全閉包（[`amsco_exact_recovery`](experiments/amsco_exact_recovery/frontier_closure/REPORT.md)）、Myszkowski × 未知初期鍵 Autokey（[`myszkowski_autokey`](experiments/myszkowski_autokey/PT_AUTOKEY_REPORT.md)）、Gromark 強制文字監査（[`gromark_forced_plaintext`](experiments/gromark_forced_plaintext/)）。
- **二重キーワード超暗号化 & 混合文字表 Quagmire III**: 二部グラフ閉路整合による $7.74 \times 10^{48}$ 鍵の代数排除（[`H101`](experiments/h101_dual_keyword_superencipher.py)）、全辞書 132,989 文字表 × 20,860 転置および彫刻 79 文字表 × 広幅列転置 $w = 8..14$ 全列順（[`H105`](experiments/quagmire3_keyed_trans_exact/REPORT.md)、653兆構成 解なし；残存199設定も未知73位置すべてで A–Z 全26文字を取り得ることを [`q3_199_letter_domains`](experiments/q3_199_letter_domains/REPORT.md) で証明）。
- **分画・状態機械・手計算PRNG**: 標準 $5 \times 5$ Delastelle Bifid（全 $25!$ 任意盤面 × 全96周期 $bp = 2..97$ × 外層多表、[`H124`](experiments/standard_bifid5x5_outer_exact/)）、非正方26字ダイグラフ・Feistel（`H93`/`H118`）、右タブロー31列 `Extra L` 境界オーバーラン状態機械（[`H119`](experiments/tableau_boundary_step_exact/)）、動的2チャネル切替（[`H116`](experiments/dynamic_channel_switch/)）、RC4-26 / Solitaire / LCG / Lagged-Fibonacci（`H98`）すべて `exact` 解なし。

### 4.2 二重不完全列転置の完全閉包（`H125`, `H279`–`H282`）
詰め物なし二重不完全列転置 $T_1(w_1, \pi_1) \circ T_2(w_2, \pi_2)$ について、任意の順列対 $(\pi_1, \pi_2) \in S_{w_1} \times S_{w_2}$（最大 $8! \times 10! = 1,463$億対・$9! \times 9! = 1,317$億対）、**全4転置方向**、および **中間サンドイッチ層 `T1 → Sub → T2` を含む全3換字層** を打ち切りゼロ（`exact`）で閉包：
- **同種周期換字（[`H125`](experiments/double_col_nonconsecutive_exact/REPORT.md), [`H279`](experiments/double_col_same_and_k12_closure/REPORT.md)）**: 同幅 `6×6`〜`9×9`、非連続 `7×9, 7×10, 8×10`、連続幅短周期死角を含む $p = 2..12$ 全域で解 0 件。
- **非周期 自己鍵 `PT/CT-Autokey`（[`H280`](experiments/double_col_autokey_exact/REPORT.md)）**: 核心9幅ペア `(6,6), (7,7), (8,8), (7,8), (8,7), (7,10), (10,7), (8,10), (10,8)` × 全 $26^L$ 未知初期プライマー（$L = 1..12$）の全 15,552 設定で解 0 件（盲検陽性 6/6 唯一回収）。
- **彫刻・タブロー・K0 一次資料 Running Key × 二重転置（[`H281`](experiments/double_trans_sculpture_rk_exact/REPORT.md)）**: 一次資料29ストリーム（15,226有向窓）× 20換字式 × 固定段346種 × 任意幅 $w = 2..14$ 全列順（全6合成型、延べ $1.188 \times 10^{20}$ 構成）で解 0 件。
- **右タブロー異種表引き（外枠 `STD` × 本体 `KRYPTOS`、*Cyrillic Projector* 系譜）× 二重列転置（[`H282`](experiments/double_col_tableau_hetero_exact/REPORT.md)）**: Quagmire I/II 異種周期 $p = 2..12$（13幅ペア）＋ 非線形クロス軸フィードバックを含む全32異種 `PT/CT-Autokey` 則 $L = 1..12$（4核心幅ペア）の計 25,296 設定すべて解 0 件。

### 4.3 行列・可逆アフィン Hill 暗号（`H04`, `H104`, `published_matrix_followup`）
- 任意の秘密文字番号全単射 $\phi \in S_{26}$ を共有する $\mathbb{Z}_{26}$ 上の $2 \times 2$ 可逆アフィン Hill および連鎖モードを $(\bmod\ 2, \bmod\ 13)$ 結合全単射条件で厳密除外（[`published_matrix_followup`](experiments/published_matrix_followup/REPORT.md)）。
- 全辞書 × 全辞書（$132,989^2 \times 3 = 53,058,222,363$ 設定）の異文字表 $3 \times 3$ 可逆アフィン Hill を打ち切りなしで走査し解 0 件（[`H104`](experiments/hill3_all_dictionary_pairs/REPORT.md)）。

### 4.4 Project Gutenberg 全英語本（61,730冊）& 一次資料 Running Key（`H107`–`H115`, `H121`–`H123`, `H126`–`H129`）
- **Gutenberg 英語 61,730冊（[`H126`–`H128`](experiments/gutenberg_rk/REPORT.md), [`initials_rk`](experiments/initials_rk/REPORT.md)）**: 固定表＋周期 $p \le 12$ 重ねがけ（約9.5兆設定）で **0件（`exact`）**；任意単一換字表 $S_{26}$（171.6億窓）での911件は偶然一致率（100万字あたり約0.05件）および対照群と一致（`statistical`）；語頭抽出（61,678冊、約2.1兆設定）も **0件（`exact`）**。
- **歴史・彫刻一次資料**: Howard Carter『ツタンカーメンの墓』全3巻（[`symbolic_routes`](experiments/running_key_followup/symbolic_routes/REPORT.md), [`H107`](experiments/carter_vol23_rk/)）・グリフィス研究所発掘日誌14本（[`H111`](experiments/carter_journals_rk/)）・ベルリン歴史演説/会見文書（[`H112`](experiments/berlin_docs_rk/)）・K0モールス（[`H114`](experiments/k0_morse_exact/)）・単一列転置 $w = 2..14$ 結合（[`H123`](experiments/rk_wide_columnar/)）・1〜2字誤り許容（[`H115`](experiments/rk_error_tolerant_exact/)）すべて解 0 件。

### 4.5 刻字誤り耐性 & 「本来98文字（`7×14` 完全長方形・1文字脱落）」厳密証明（`H102`, `H103`, `H106`, `H109`, `H285`）
- 単一列転置・AMSCO × 周期換字の1文字脱落/余分/置換（[`H102`・`H103`](experiments/ciphertext_error_robustness/REPORT.md)）、公開語2字緩和（`H109`）、単一列転置 × 自己鍵の1文字誤り全706通り（[`H106`](experiments/ciphertext_error_autokey_columns/REPORT.md)、448万ジョブ）すべて解 0 件。
- **[`H285`](experiments/n98_dropped_char_double_exact/REPORT.md)（本来98文字・1文字脱落厳密検証）**: Ed Scheidt の *"98 characters left"* 証言と K2 の `S` 彫り忘れ前例に基づき、全98脱落位置 × 公開語3シフト ＝ **全294脱落仮説** を `Slot98`（`u128` 98脱落同時ビット並列分枝限定法）等で検証。`2×49, 7×14, 14×7, 49×2` 上の K3直系1〜3段矩形回転 6,137種、右タブロー異種単一列転置、および **両段余りゼロの `7×7`（`14×7`）完全矩形を含む8幅ペア二重列転置（個別換算 15.16兆ノード相当）** のすべてで実 K4 解 **0 件（`exact`）**（98→97植込み陽性対照 6/6 完全復元）。

### 4.6 実寸3D S字曲面物理光学・鏡面コースティクス・二層合成 `X LAYER TWO`（`H148`, `H283`, `H284`）
- **3D貫通幾何の発見と Godot 4.7 相互検算（[`H283`](experiments/s_curve_3d_optics_exact/REPORT.md)）**: CIA 公式写真で確認された中央継ぎ目鏡像対向配置（15行目32列の `余分な L` が中央継ぎ目直近 $s \approx 0.515$ に突出）では、左ローブ浮き文字 `YAR (15, 4..7)` から `余分な L (15, 32)` への3D直線視線が遮蔽ゼロで貫通し、右タブロー凹面 `(15, 6..8) = 'L','M','N'` を射抜くことを確認（Godot 4.7.2 メッシュ物理レイキャストと **不一致 0/291、最大誤差 0.145 mm** で一致）。
- **厳密除外された3D光学・二層機構（すべて `0` 件、`exact`）**:
  - [`H283`](experiments/s_curve_3d_optics_exact/REPORT.md): ローブ間3D光線鍵、**20,794,967 通り**の3D曲面V字折り返し影リボン転置 ×（$S_{26}$・周期 $p \le 12$・自己鍵 $L \le 8$・一次RK）、連続円筒巻き戻し鍵、805,378 窓の3D遮蔽ステンシルRK、1,154 明暗2チャネルマスク。
  - [`H284`](experiments/s_curve_3d_caustic_and_layer2/REPORT.md): 凹面銅板での**鏡面反射コースティクス**（焦線 $R/2$ を挟み K4 上段行と下段行が左右反転交差する **1,180,790 通り**の地面投影順）、Langley 日周太陽移動・影境界通過時刻による **21,759 種**の時間変化タブロー鍵、および **3D視覚転置 360種 × 任意列順 $w = 2..9!$ 不完全列転置の全6層合成（`X LAYER TWO`）**。

### 4.7 偶奇規則・9列進行鍵・二字組結合と条件付き代数的同値（`H143`–`H278`）
総括ノート [`notes/anchors_20261219.md`](notes/anchors_20261219.md) および [`notes/width_20261219.md`](notes/width_20261219.md) に集約：
- 先頭開始の二字組全単射では刻字 `SS` の反復から **`43..44 = ST`**（`H151`）、9列一定送りでは **`36 = O, 40..42 = LAN`**、9列奇数送り＋先頭二字組では **`45 = H`・`48 = R`・遠隔3位置一致 `P[3] = P[39] = P[75]` が数学的に同値**（[`H273`](experiments/width_that_remote/REPORT.md), [`H274`](experiments/width_hr/REPORT.md)）であることを証明。
- 一方、公開語の片方や中央4刻字を伏せた盲検試験（`H210`, `H233`, `H261`–`H271`）により、9列への重み集中が2つの `EAST` に依存すること、二字組区切りの尤度比が主に種類数（44対 vs 45対）に由来すること、`ST` 直前の `AN` の重み（`6.82%`）が度数保存シャッフル中央値（`6.82%`）と一致し独立解読証拠にならないことを定量化しています。

### 4.8 手作業暗号器具・多層タブロー演算・実効長ダミー除去・回転ステンシル・世界時計24角円筒・単語断続鍵＆全 $26!$ 混合表の厳密閉鎖（`H286`–`H312`）
過去の焼きなまし探索（旧 `H33D, H38, H41, H48, H55, H57`）で未閉鎖だった物理工作・状態遷移・実効長シフト仮説を、重複除去済み **105,982 転置経路バンク** 上の厳密ソルバー27実験で一括閉鎖：
- **3段サンドイッチ・状態依存歩進・切貼ストリップ・一次資料ギャップ付きRK（`H286`–`H300`）**: `PolySub1 → Trans → PolySub2` $p_1+p_2\le 21$（[`H286`](experiments/sandwich_medium_exact/REPORT.md)）、逆3段 `Trans1 → PolySub → Trans2` $15,362^2 = 2.36$億経路対＆ブロック境界シフト（[`H297`](experiments/block_reset_and_rev_sandwich_exact/REPORT.md)）、平文/暗号文トリガー歩進・法26筆算キャリー・2周期マルチプレクサ（[`H288`](experiments/stateful_mask_trans_exact/REPORT.md), [`H290`](experiments/reverse_stateful_mux_trans_exact/REPORT.md), [`H291`](experiments/keyed_alpha_stateful_and_affine_trans_exact/REPORT.md)）、紙ストリップ切貼 $k=4..16$（[`H294`](experiments/cut_and_paste_strips_exact/REPORT.md)）、進行鍵/自己鍵×広幅 $w=9..14!$（[`H295`](experiments/trans_nonperiodic_autokey_prog_exact/REPORT.md)）、外層多表×全 $25!$ Playfair/Four-Square（[`H296`](experiments/vig_digraph_5x5_exact/REPORT.md)）、彫刻消費型ホモフォニック（[`H298`](experiments/sculpture_running_homophonic_exact/REPORT.md)）、平文スクランブル上界監査（[`H299`](experiments/scrambled_plaintext_survivor_audit/REPORT.md)）、一次資料41本（221.4万字）ギャップ付きRK（[`H300`](experiments/gapped_running_key_primary_exact/REPORT.md)）すべて棄却。
- **手作業器具・右タブロー（`Extra L` 含）2層/3層演算（`H301`–`H306`）**: 米陸軍 M-138-A / Bazeries 紙帯・Alberti 円盤・1ローター（[`H301`](experiments/paper_strip_m138_alberti_trans_exact/REPORT.md)）、Chaocipher・動的MTF紙帯・ACA Phillips 8盤面・Wheatstone 27:26時計（[`H302`](experiments/dynamic_strip_chaocipher_phillips_trans_exact/REPORT.md)）、26字視覚行列・上下パネル `2×13` 全 $26!$ ＆共役Bifid・右タブロー連鎖分画（[`H303`](experiments/visual_matrix_26_fractionation_trans_exact/REPORT.md)）、右タブロー連鎖加算鍵展開（[`H304`](experiments/tableau_chain_addition_trans_exact/REPORT.md)）、彫刻下半部 `434=434`（`YAR ⇔ Extra L`）2層交差表引き鍵（[`H305`](experiments/sculpture_two_layer_cross_key_exact/REPORT.md)）、段階シフト文字盤・シアK3鍵生成（[`H306`](experiments/progressive_matrix_shift_key_exact/REPORT.md)）すべて解 0 件。
- **見えない単語空白＆規則駆動ダミー除去による実効長変化（`H307`–`H309`）**: 見えない単語空白による鍵 `+1/+2` 歩進（[`H307`](experiments/phantom_space_key_stepping_exact/REPORT.md)）、枠合わせ合成数実効長6コア（98字 `?` 込・96字端1字抜・93字 `OBKR` 抜 `3×31`・92字5`W`抜 `4×23`、[`H308`](experiments/composite_effective_length_nulls_exact/REPORT.md)）、および非クリブ文字種の単一12種＋ペア66種＝**全78ダミー除去コア** × `5×5` ダイグラフ4,608表・**全 $25!$ 任意 `5×5` Bifid**・法25多表/自己鍵・一次資料41本RK（[`H309`](experiments/rule_driven_null_alphabet_exact/REPORT.md)）すべて厳密解 0 件（`exact`）。
- **ベルリン世界時計24角円筒・Fleissner／裏返しステンシル・単語断続鍵＆任意全 $26!$ 混合表（`H292`–`H293`, `H310`–`H312`）**:
  - **アレクサンダー広場24角世界時計 `97 = 4×24 + 1` ＆ `96 + 1`**（[`H292`](experiments/weltzeituhr_24facet_exact/REPORT.md), [`H310`](experiments/weltzeituhr_24gon_cylinder_exact/REPORT.md)）：物理円環 61,348 経路および **任意の未知全 $24!$ 面順列 × 全 $24^3 = 13,824$ 独立4段リング回転** × 1989年改修前実物地名（`CHABAROWSK`, `MAGADAN`, `SACHALIN` 等48語）・自己鍵・一次資料41本RK・周期 $p\le 6$ で解 0 件（過少決定 $p=6..8$ 全338生存解も `24×24` ハンガリアン大域最尤監査で非英語ノイズ確定）。
  - **Fleissner `10×10 − 3 = 97` 4回転グリル（全 $4^{25} \approx 1,125$ 兆通り×16配置）＆ `98 − 1` / `96 + 1` 180度回転・上下左右裏返し2回転ステンシル（全 $2^{49} \approx 563$ 兆通り×104配置）**（[`H293`](experiments/fleissner_turning_grille_exact/REPORT.md), [`H311`](experiments/fleissner_2turn_folding_autokey_rk_exact/REPORT.md)）：外周玉ねぎ剥離＋区間先読み法および50ビット単一レジスタDPにより **延べ7.59京通り** を近似ゼロで全数判定し、混合表Q3・PT/CT自己鍵（$L\le 12$）・一次資料全41本RKの両順序すべてで厳密解 **0 件（`exact`）**。
  - **英単語頭リセット断続鍵（ACA Interrupted Key）＆ 辞書外の任意全 $26! \approx 4.03\times 10^{26}$ 混合表 Quagmire III**（[`H312`](experiments/word_interrupted_key_and_s26_q3_exact/REPORT.md)）：107,490転置経路（広幅列転置 $w=7..16$ 含）に対し、非周期フレーズ鍵 $p=\infty$ を含む単語断続鍵全域および全 $26!$ 混合表 $p=2..4$ 両順序で厳密解 **0 件**（$p=5..6$ 境界の全23生存解も `26×26` ハンガリアン監査でシャッフル10本中7本に劣後）。

---

## 5. 未棄却の残存フロンティア（今後の研究対象）

1. **彫刻外・1928年以降の著作権保護文献や作者固有の非公開原稿を鍵とする Running Key**
2. **外部大規模コーパスからの非連続抽出（語頭以外）＋ 未知転置の組み合わせ**
3. **24字クリブに過適合させずに事前特定可能な独自の文字頻度マスキング工程**
4. **高幅・多層境界**（核心9幅ペア外または $L \ge 13$ の二重列転置×自己鍵、列幅 $w \ge 10$ の `X LAYER TWO` 3D視覚×行列合成、辞書外の任意 $S_{26} \times S_{26}$ 全単射対による $3 \times 3$ アフィン Hill、2文字以上の同時刻字誤り×二重転置など）

---

## 6. クイックスタート・独立検算・3Dシミュレータ

- **必要環境**: **Python 3.10+**（コア [`k4/`](k4/)・[`dashboard/server.py`](dashboard/server.py)・各 `verify.py` は外部パッケージ依存ゼロの標準ライブラリのみで動作）、フル探索再実行時のみ **Rust (`rustc` 1.75+)**、3D物理プロジェクト実行時のみ **Godot 4.7+**。

```bash
# 1. 基準データ（97文字・クリブ24文字・一致指数 0.03608）の確認
python -c "from k4.data import K4_CIPHERTEXT as c, CRIB_CHARS as k; from k4.stats import index_of_coincidence as ioc; print(len(c), len(k), round(ioc(c), 5), c[21:34], c[63:74])"

# 2. 主要実験の高速独立検算（verify.py：ソルバー再実行不要・数秒で全証人の97/98字再暗号化を照合）
python -B -X utf8 -m experiments.n98_dropped_char_double_exact.verify
python -B -X utf8 -m experiments.s_curve_3d_caustic_and_layer2.verify
python -B -X utf8 -m experiments.s_curve_3d_optics_exact.verify
python -B -X utf8 -m experiments.double_col_tableau_hetero_exact.verify
python -B -X utf8 -m experiments.double_col_autokey_exact.verify
python -B -X utf8 -m experiments.width_hr.verify

# 3. ローカル実験レジストリ Web ダッシュボード（http://127.0.0.1:8404）
python dashboard/server.py
```

- **ブラウザ単体 3D S字曲面・太陽光/点光源・凹面鏡コースティクスビューア**: [`dashboard/kryptos_3d_optics_v2.html`](dashboard/kryptos_3d_optics_v2.html) をそのままブラウザで開くと動作します。
- **Godot 4.7 実寸3D S字彫刻＆影投影シミュレータ**: `godot --path dashboard/godot_kryptos_3d`

---

## 7. ライセンス・権利表記（Non-Commercial Research Notice）

- 本リポジトリ内の自作解析コード・Rust/Python ソルバー・3Dシミュレーション実装は **[MIT License](LICENSE)** の下で提供されます。
- **Kryptos 彫刻および暗号文に関する権利**: *Kryptos* の彫刻作品・刻字テキスト（`K0`〜`K4`）・文字表に関する著作権および関連諸権利は原作者 **Jim Sanborn** 氏および関連権利者に帰属します。本リポジトリにおける97文字暗号文および公開クリブの引用は、**非商用の暗号解析研究および学術的検証目的**に限られます。
- **外部資料・コーパス**: 第三者の論文 PDF・ACA 暗号仕様書・外部書籍コーパス本体は本リポジトリに同梱していません（オンデマンド取得＋SHA-256 照合）。
