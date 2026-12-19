# Kryptos K4 総合検証レポート（最終総括）

- **作成日**: 2026-12-07
- **対象**: Kryptos K4 公式暗号文 97文字 ＆ Jim Sanborn 公表クリブ 24文字（`EASTNORTHEAST` @ `21..33`, `BERLINCLOCK` @ `63..73`）
- **厳守原則**: 流出平文・ネタバレ不使用／全実験で合成陽性テスト（planted synthetic positive）または独立オラクル検証＋シャッフル陰性対照／片側クリブ交差検証を適用し、「数学的完全証明」「厳密全探索」「ヒューリスティック／統計的不検出」「未解決（タイムアウト）」を厳格に区別。

---

## 1. 総合結論

**K4 の解読には至っておらず、有意な突破口・候補は現時点で「0 件」である。**

本リポジトリ全体で、古典暗号・冷戦期手動暗号・機械式暗号・多段ハイブリッド・時計モデル・外部書籍 Running Key・手作業フィードバック・奇抜アナログ操作・手作業ミス許容・繰り上がり筆算・非英語平文探索・厳密二重列転置までを系統的に検証したが、公式24クリブと整合しかつ非クリブ73文字に有意な構造（英語・ドイツ語・逆さ読み・電報・低エントロピー等）を持つ解は1件も検出されなかった。

---

## 2. 証拠レベル別の到達範囲（全体マップ）

### A. 数学的完全証明・厳密全探索で完全排除した領域（例外ゼロ）

| カテゴリー | 厳密に閉鎖した空間・内容 | 主要参照 |
|---|---|---|
| **単層古典暗号のほぼ全域** | 任意表 Quagmire III (`p=1..26`, 全 $26!$), 反射板 Enigma, 全 $27!$ Trifid, 全 $26!$ Bifid / Fractionated Morse, 2×2〜4×4 Hill, Playfair / Two-Square / Four-Square / Slidefair / Portax, 周期アフィン ($2.9\times 10^{50}$ 鍵), 1ローター Hebern / Alberti / Jefferson, Chaocipher (左1,508種), Morbit / Pollux, 反対半音階 Porta × 12,580転置 等。 | [master_report_wave1_9.md](master_report_wave1_9.md), [registry.json](../experiments/registry.json) |
| **単一不完全列転置 × 周期換字** | `w=9..20, p=2..12` および `w=9..16, p=13..16` の全 **2,624 タプル**（タイムアウト0件）：**2,617件が空集合と厳密証明**。残る7件の形式解も全平文 IoC `0.0339–0.0436` の完全ノイズ（シャッフル対照 $p=0.650$）。 | [exact_column_frontier/REPORT.md](../experiments/exact_column_frontier/REPORT.md) |
| **二重不完全列転置 × 周期換字** | ①幅ペア `(5,8)..(9,6)` の8組 × 全3層（`T1_S_T2`含む）× `p=2..12`（$1.79\times 10^{11}$ 構成）：**100% 空集合（0件）**。<br>②幅ペア `(7,8)` および `(8,9)` × **全4方向（`fwd_fwd`, `inv_inv`, `fwd_inv`, `inv_fwd`）× 全3層** × `p=5..12`（1,152設定＝1,728スケジュール）：**100% 空集合（0件）**。<br>③幅ペア `(9,10)` 外層 `p=5..12`（**128/128設定＝192/192スケジュール、`resolve_9_10` 追試込み**）：**100% 空集合（0件）**（※768校正スケジュールのうち `576/768` を完全証明、残る未解決は `(10,11)` 128設定＝192スケジュールのみ）。 | [exact_double_columns/REPORT.md](../experiments/exact_double_columns/REPORT.md), [exact_calibration_routes/REPORT.md](../experiments/exact_calibration_routes/REPORT.md) |
| **手作業フィードバック・回転円盤・切替表** | ①加算変位ダイヤル：`ST→RV/SS` 矛盾により任意入出力表でも数学的排除＋回避4ファミリー（71,104構成）0件。<br>②暗号文駆動の任意非線形円盤（30,294規則 × **全 $26!$ 任意内盤 $R$ 一括判定**）：0件（`p=0.888`）。ノッチ/トリガー・既知50語平文駆動1ローター共役（4.25億設定）：0件。<br>③暗号文駆動切替（54規則）・直前平文V/C切替（27/28排除）・グループフィードバック切替（720規則＋4不可能性定理）。 | [dial_independent/REPORT.md](../experiments/dial_independent/REPORT.md), [unconventional_5/REPORT.md](../experiments/unconventional_5/REPORT.md), [group_feedback/REPORT.md](../experiments/group_feedback/REPORT.md), [feedback_plaintext_audit_report.md](../experiments/feedback_plaintext_audit_report.md) |
| **不規則ヌル散在・特定ルール間引き** | 非クリブ領域に**何文字・どの位置に**ヌルが散在しても STD/KRY × Vig/Beau/Var 周期換字（`p≤23`、または鍵重なり≥1の `p≤26`）は厳密に不可能と証明。縮小長96〜90の矩形・列転置（7,853万構成）も0件。 | [unconventional_5/REPORT.md](../experiments/unconventional_5/REPORT.md) |
| **手作業ミス（引き間違い・鍵スリップ・インデル）許容** | ①1〜2文字引き間違い許容（単層周期・Autokey・Progressive・列転置 `w=2..7` 全5,912順列）：22/24以上 **0件**（最大17/24、対照平均以下）。<br>②クリブ内部含む全97位置での1回鍵位相スリップ許容（単層 `p=2..18`・列転置 `w=2..6`）：**0件**（最大19/24）。<br>③1文字脱漏/重複（98/96文字化）＋1文字引き間違い（1.3億構成）：**0件**。 | [part_ab_results.json](../experiments/error_tolerant/part_ab_results.json), [part_cd_results.json](../experiments/error_tolerant/part_cd_results.json) |
| **繰り上がり（carry）あり筆算・連鎖加算** | 26進筆算（繰り上がり伝播あり）× 周期 `p=1..20`（4状態キャリーDP）・列転置 `w=2..6`（18.8万設定）、26進自己累積キャリー、10進2桁筆算（85語＋周期厳密バックトラック）、VIC型チェイン加算（全4桁96万＋全5桁480万シード）すべて **0件**（`p=0.84`）。 | [carry_arithmetic/REPORT.md](../experiments/carry_arithmetic/REPORT.md) |
| **奇抜アナログ・物理・座標分解** | タブロー2D方位ウォーク（3,426万評価）、表裏反転タブロー＆物理左右パネル透かし（498万構成）、母音/子音分離＆`2×13`/`5×5`/`3×9`カスタム座標分解（535万構成）、Weltzeituhr 4リング全探索（$24^4$）・都市リング×11,873転置・ブロック境界リセット（`B=7..36`）すべて **0件**。 | [unconventional_5/REPORT.md](../experiments/unconventional_5/REPORT.md), [goal_research_log.md](goal_research_log.md) |
| **外部書籍 Running Key（Carter 全3巻＋PD 98冊）＆ 多言語本不要検出** | ①**Carter & Mace 全3巻（Vol. I–III）**＋ベルリン/冷戦一次資料13種（174万字超）を厳密・ルート併用・インデル許容ファジー走査：**0件**。<br>②**Project Gutenberg パブリックドメイン98冊（5,261万字）**（暗号・推理・エジプト・ドイツ語・スパイ・聖書・シェイクスピア・米国建国文書等）を直接12モード（6.31億評価）・間隔 `42±3` ファジー・上位60冊×552ルート併用（126.3億評価）で一括走査：**0件**（50回対照 `p ≥ 0.451`）。<br>③本不要（Bookless）の**ドイツ語・フランス語・ラテン語・英語** Running Key 検出（142,170構成）：すべて帰無水準（`p ≥ 0.089`）。 | [carter_volume_rk/REPORT.md](../experiments/carter_volume_rk/REPORT.md), [german_and_books_rk/REPORT.md](../experiments/german_and_books_rk/REPORT.md), [pd_corpus_rk/REPORT.md](../experiments/pd_corpus_rk/REPORT.md) |
| **可変長符号化（Straddling Checkerboard）＋ 桁加算／転置** | 8/10/8型 SC に桁加算・VICチェイン加算・桁列転置を挟んで再文字化すると Row-0 が約80%を占め IoC が `~0.0844` へ上昇する構造的パラドクスを発見（K4は `IoC=0.0361`, 上位8字計 `51.5%`, $p < 10^{-10}$）。クリブ逆算1,000設定＋直接復号44.9万候補×101本（4,500万超評価）すべて **0件**（全指標 $p \ge 0.218$）。 | [straddling_checkerboard/REPORT.md](../experiments/straddling_checkerboard/REPORT.md) |
| **辞書外層 × 分画 / Hill / 3段構成** | ENABLE1 169,426語（＋固有語248語）外層 × Trifid / 2×13 Bifid / Hill / 3段サンドイッチ（`H72`–`H74`）：**0件**（※`Inner→Outer`・`#`なし中間文・ENABLE1範囲内の条件付き）。 | [registry.json](../experiments/registry.json), [exclusion_audit_report.md](../experiments/exclusion_audit/exclusion_audit_report.md) |

### B. 統計・一次資料・非英語プロファイルによる決着
- **統計異常の精算**：`lag 7` ピークおよび `Beaufort KKK` 偏りは多重検定補正で偽陽性ノイズと確定（`H44`）。
- ***Antipodes* 一次写真監査**：1997年 *Antipodes* の2コピーとも K4 は97/97完全一致する一方、行区切りが Kryptos と完全に異なり**縦・斜め隣接エッジの一致率は 0%**（[antipodes_comparison.md](antipodes_comparison.md)）。
- **英語スコア不使用・非標準平文探索**：逆さ英語・ドイツ語・X区切り座標電報・言語非依存圧縮率（`zlib`/エントロピー）および片側ホールドアウトで再探索したが、全25指標すべて $z \in [-1.23, +1.27]$（最小 $p = 0.0990$）で有意差ゼロ（[non_english_pt_search/REPORT.md](../experiments/non_english_pt_search/REPORT.md)）。
- **凍結プロトコル列転置 SA（`column_calibration_k4`）**：独立監査で判明した旧 SA の欠陥を排した凍結プロトコルで K4 を3回実行し、ゲート通過 `0/9` の明確な陰性（[column_calibration_k4/REPORT.md](../experiments/column_calibration_k4/REPORT.md)）。

---

## 3. 正直に残っている未解決・未開拓領域

本調査の厳密性を保つため、「まだ排除できていない領域」を明確に残しておく：
1. **未同定の外部テキスト（Running Key / Book Cipher）**：1989–1990年当時の未デジタル化文献・新聞・手紙・共作小説家のテキスト・Carter 未刊行現場日誌（Griffith Institute）など、テキスト自体が手元にないケース（特に未知26文字表 Quagmire IV や複雑な転置との併用）。
2. **計算量上限により未解決の極大二重列転置**：`exact_calibration_routes` の `Tier1D (10,11)` の128設定（`unresolved_timeout`）。（※`(9,10)` は `resolve_9_10` により128/128完全解決済み）
3. **2ローター以上の未知配線機械式暗号 × 転置**、および **複数箇所の複雑な構造的マスキング（語単位の非規則な切り貼り・可変長符号化・複数方式の非対称混在）** など、パラメータ空間が超指数的に広がるアーティスト独自の非教科書的手順。
