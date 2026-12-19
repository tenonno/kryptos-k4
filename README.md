# Kryptos K4 — Exhaustive Cryptanalysis & 3D Physical-Optics Archive

CIA 本部中庭の彫刻 **Kryptos** に残された最後の未解読セクション **K4**（97文字）に対し、古典暗号・組合せ最適化（Rust 分枝限定法 / CSP / SAT）・彫刻の3次元 S字曲面光学（Godot 4.7 物理レイキャスト / Three.js）・銅板切り抜き時の1文字脱落仮説（`N = 98 = 7×14` 完全矩形）までを、**陽性対照（鍵を伏せた合成暗号）と陰性対照（文字度数保存シャッフル）を伴う再現可能な実験（全 285 仮説・`H00`〜`H285`）** として体系的に検証・記録した研究アーカイブです。

> **現在の結論**：検証した全 285 実験の範囲において、無条件に確定できた未知平文は **0 文字** です。各仮説が「数学的に厳密に解なしと証明された（`exact`）」のか、「探索上限での不検出（`heuristic_search`）」か、「統計的に対照群と区別不能（`statistical`）」かはすべて [`experiments/registry.json`](experiments/registry.json) に分類・記録されています。

---

## 対象データ（一次資料準拠・[`k4/data.py`](k4/data.py)）

- **暗号文（97文字）**:
  `OBKRUOXOGHULBSOLIFBBWFLRVQQPRNGKSSOTWTQSJQSSEKZZWATJKLUDIAWINFBNYPVTTMZFPKWGDKZXTJCDIGKUHUAUEKCAR`
- **公開平文（1始まり）**:
  - `22..34`（13文字）: `FLRVQQPRNGKSS` → `EASTNORTHEAST`
  - `64..74`（11文字）: `NYPVTTMZFPK` → `BERLINCLOCK`

---

## 主な検証領域ハイライト

1. **多段転置・二重列転置・広幅 CSP・分画暗号の厳密除外（`exact`）**
   - 単一・二重列転置、Myszkowski、Amsco、Nicodemus、Gromark / Periodic Gromark、Quagmire I–IV、非線形クロス軸 Autokey、26文字完全対応ダイグラフ / Bifid / Trifid / Hill 等の厳密全探索および公開語分割ホールドアウト（`EASTNORTHEAST` のみでモデル凍結 → 盲検で `BERLINCLOCK` 11字を1回採点）。
2. **一次資料 Running Key（ランニングキー）× 転置・任意単一換字 $S_{26}$**
   - 彫刻全文（K0モールス・K1〜K3・右タブロー直接/鏡像重ね合わせ）、Howard Carter『ツタンカーメン王墓の発見』全巻・発掘日誌、ベルリン関連歴史文書、Project Gutenberg パブリックドメイン書籍群（外部テキスト本体はリポジトリに同梱せず、オンデマンド取得＋SHA-256 照合）。
3. **実寸3D S字曲面・物理光学・鏡面コースティクス・二層構造 `X LAYER TWO`（[`H283`](experiments/s_curve_3d_optics_exact/REPORT.md), [`H284`](experiments/s_curve_3d_caustic_and_layer2/REPORT.md)）**
   - CIA 中庭（北緯 38.9517°, 西経 77.1467°）の実寸 S字銅板を Godot 4.7 3D 物理エンジンおよび解析レイトレーサで再現（誤差 `< 0.15 mm`）。
   - `YAR (15,4..7)` → 中央継ぎ目で突出する `余分な L (15,32)` → 右タブロー `(15,6..8) 'L','M','N'` が3次元空間で一直線に並ぶ物理照準線を確認しつつ、影リボン転置（2,079万種）・凹面鏡コースティクス焦点反転・太陽日周軌道時変鍵・`3D視覚層 × 行列転置層` 二層合成を全件厳密検証。
4. **「本来98文字（K2型1文字彫り忘れ・`98 = 7×14` 完全長方形）」厳密検証（[`H285`](experiments/n98_dropped_char_double_exact/REPORT.md)）**
   - Ed Scheidt の2005年 WIRED 証言（*"98 characters left"*）と K2 の `S` 脱落前例に基づき、全98脱落位置 × 公開語3シフト ＝ **全294脱落仮説** を `Slot98`（`u128` 98脱落同時ビット並列分枝限定法）で検証。K3直系多段矩形回転 6,137種、右タブロー異種単一列転置、および **両段余りゼロの `7×7`（`14×7`）完全矩形を含む8幅ペア二重列転置（個別換算 15.16兆ノード相当）** で厳密解 `0` 件を証明。

---

## ディレクトリ構成

- [`k4/`](k4/) — 暗号文・公開平文・文字表定義・基本検算モジュール・実験レジストリ管理（Python）
- [`experiments/`](experiments/) — 全 285 実験の事前仕様（`SPEC.md`）・Python/Rust ソルバー・結果 JSON・独立検算（`verify.py`）・日本語報告書（`REPORT.md`）および統合台帳 [`experiments/registry.json`](experiments/registry.json)
- [`dashboard/`](dashboard/)
  - `python dashboard/server.py` — 実験レジストリ閲覧用ローカル Web ダッシュボード（`http://127.0.0.1:8404`）
  - [`dashboard/kryptos_3d_optics_v2.html`](dashboard/kryptos_3d_optics_v2.html) — ブラウザ単体で動作する Three.js 3D S字曲面・太陽光/点光源・凹面鏡コースティクス可視化ビューア
  - [`dashboard/godot_kryptos_3d/`](dashboard/godot_kryptos_3d/) — Godot 4.7 用 実寸3D S字彫刻＆影投影シミュレータ
- [`notes/`](notes/) — 一次資料に基づく検証済み手がかり一覧（[`notes/verified_clues.md`](notes/verified_clues.md)）および構造分析ノート
- [`AGENTS.md`](AGENTS.md) — 実験設計・公開語ホールドアウト分離・対照実験・証拠分類（`exact` / `heuristic_search` / `statistical`）の厳格ルール

---

## ライセンス・権利表記（Non-Commercial Research Notice）

- 本リポジトリ内の自作解析コード・Rust/Python ソルバー・3Dシミュレーション実装は **[MIT License](LICENSE)** の下で提供されます。
- **Kryptos 彫刻および暗号文に関する権利**：Kryptos の彫刻作品・刻字テキスト・文字表に関する著作権および商標等の諸権利は原作者 Jim Sanborn 氏および関連権利者に帰属します。本リポジトリにおける97文字暗号文および公開クリブの引用は、**非商用の暗号解析研究および検証目的**に限られます。
- **外部資料・コーパス**：第三者の論文 PDF・ACA 暗号仕様書・外部書籍コーパス本体は本リポジトリに同梱していません（各実験フォルダの `SOURCES.md` または取得スクリプトから公式公開元を参照してください）。
