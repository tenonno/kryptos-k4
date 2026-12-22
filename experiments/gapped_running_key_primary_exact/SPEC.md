# H300 事前仕様書（SPEC）：一次資料コーパス全体に対する「区間ズレ・語句飛ばし・分割 Running Key（Gapped / Interrupted Running Key）」および「非ゼロ指標 $d \neq 0$ × 全 105,982 転置経路」厳密検証

## 1. 目的と既存検証（H115・H121・H123）との厳密な差分

既存の一次資料 Running Key 実験群（[../carter_volume_rk/REPORT.md](../carter_volume_rk/REPORT.md)、[../carter_vol23_rk/REPORT.md](../carter_vol23_rk/REPORT.md)、[../carter_journals_rk/REPORT.md](../carter_journals_rk/REPORT.md)、[../berlin_docs_rk/REPORT.md](../berlin_docs_rk/REPORT.md)、[../sculpture_text_rk/REPORT.md](../sculpture_text_rk/REPORT.md)、[../k0_morse_exact/REPORT.md](../k0_morse_exact/REPORT.md)、および拡張検証 `H115` [../rk_error_tolerant_exact/REPORT.md](../rk_error_tolerant_exact/REPORT.md)・`H121` [../tableau_header_and_shifts/REPORT.md](../tableau_header_and_shifts/REPORT.md)・`H123` [../rk_wide_columnar/REPORT.md](../rk_wide_columnar/REPORT.md)）を精査した結果、手作業による書籍・彫刻鍵暗号として現実的でありながら未検証のまま残されていた **3つの構造的空白** が特定された：

1. **空白①：`RK -> Trans`（Running Key 換字 → 転置）における「無制限の区間ズレ・分割鍵 $\Delta \in (-\infty, +\infty)$」および「非ゼロ指標シフト $d \in \{1..25\}$ × 全 105,982 転置経路」**
   - 先行 `H115` のブロック間ずれ許容は $\Delta \in \{-2, -1, +1, +2\}$（1〜2文字の脱落・重複のみ）に限られ、しかも Carter 第1巻を含んでいなかった。また先行 `H123`（単一列転置 $w = 2..14$）は書籍コーパスに対して **指標シフト $d = 0$ のみ**（`REPORT.md` 範囲外に明記）かつ連続窓（$\Delta = 0$）のみであり、AMSCO・Myszkowski・Rail Fence・格子渦巻・K3二重回転を含んでいなかった。
   - `RK -> Trans` では、外側の転置 $T \in S_{97}$ が何であっても、`EASTNORTHEAST`（1始まり 22〜34字目、13連続文字）は鍵本文の連続13字を消費し、`BERLINCLOCK`（64〜74字目、11連続文字）は鍵本文の連続11字を消費する。したがって、一次資料全ストリーム（約300万文字）の全連続13字・11字の1階差分署名をハッシュ索引化することで、**全 105,982 転置経路 × 全 32 文字表/符号モデル（`{STD, KRYPTOS}^3 × 4符号`）× 全 26 定数シフト $d \in \mathbb{Z}_{26}$（計 832 換字式）× 無制限の区間ズレ $\Delta \in (-\infty, +\infty)$（語句・行・段落飛ばしや2文書分割鍵を含む！）** を偽陰性ゼロで一括厳密判定できる。
2. **空白②：`Trans -> RK` および 92＋拡張非連続位置対応における「無制限の単独クリブ一致（$\Delta \in (-\infty, +\infty)$）」と「クリブ内誤字併用（`ENE >= 12/13` かつ `BC >= 10/11`）× 広域語句・行・段落ズレ $\Delta \in [-256, +256]$」**
   - 転置後に Running Key を適用する `Trans -> RK`（92標準位置対応＋キーワード列転置・物理格子・Rail Fence 等の非連続鍵テンプレート）について、(B1) Carter 第1〜3巻・発掘日誌14本・ベルリン文書7本・彫刻7本・K0モールス5本の全ストリームにわたる無制限 $\Delta \in (-\infty, +\infty)$ の `ENE 13/13`・`BC 11/11` 単独厳密走査、および (B2) 92標準位置対応における **クリブ内各1文字誤字許容（`ENE >= 12/13` かつ `BC >= 10/11`）と広域区間ズレ $\Delta \in [-256, +256]$（`H115` の128倍のズレ幅、1語〜数行・段落単位の飛ばし読みや改行重複を網羅）の同時許容厳密走査** を行う。
3. **空白③：未知の任意 $26!$ 共通文字表 $A \in S_{26}$ × 定数シフト $d \in \mathbb{Z}_{26}$ × `{Vig, Beau, Var}` × 92位置対応における語句・改行ズレ $\Delta \neq 0$**
   - 優先度の最も高いコア一次資料（彫刻7系統・K0モールス5変種・ベルリン関連文書7本・Carter 第1巻第5章「墓の発見（"wonderful things" 対話を含む）」・Carter 第1シーズン発掘日誌＆懐中日記）に対し、任意の共通文字表 $A \in S_{26}$ のもとで `ENE` と `BC` の間に **語句飛ばし・重複 $\Delta \in [-24, +24] \setminus \{0\}$ および改行幅ジャンプ $\Delta \in \{\pm 28, \pm 30, \pm 31, \pm 32, \pm 60, \pm 62\}$（計56種の非ゼロ区間ズレ）** を許す厳密 GF(2)/mod-13/$S_{26}$ 制約充足走査（打ち切り `UNKNOWN = 0`）を実行する。

## 2. 対象一次資料コーパス（リポジトリ外キャッシュ）

すべて `%LOCALAPPDATA%\Temp\k4_h293_gapped_rk_work\corpus_cache` 内に取得・整形し、リポジトリ内の他ディレクトリには一切書き込まない。

1. **彫刻＆K0モールス群（12本）**：彫刻パネル7系統（`left_rows`, `left_cols`, `right_rows`, `right_cols`, `screen_rows`, `k123_pt_carved`, `k123_pt_intended`）＋ K0モールス5変種。
2. **Howard Carter『The Tomb of Tut.Ankh.Amen』第1〜3巻（6本）**：第1巻（1923 Doran XML 柱除去 clean ＋ raw、および 1923 Cassell 英国版 clean）、第2巻（1927 Doran clean ＋ Cassell clean）、第3巻（1933 Cassell `ignca` clean）。
3. **Griffith Institute カーター＆Mace 発掘日誌・懐中日記（15本）**：全14ページ個別＋時系列連結 `all_journals_concat`。
4. **ベルリン歴史演説・1989記者会見資料（7本）**：Reagan 1987、Kennedy 1963、Schabowski 1989 独語全文・朗読メモ・ウムラウト展開・英語抜粋。

## 3. 新しく予測できる未知文字の位置とホールドアウト規律

- いずれかのパートで公開クリブと両立する区間ズレ鍵が見つかった場合、分割位置 $s_{\text{split}} \in [35..63]$（1始まり）ごとに未知73字（1始まり `1..21`, `35..63`, `75..97`）を復号し、凍結英語バイグラム言語モデル `unk_ll` で採点する。
- **ホールドアウト検証**：単一クリブ（`BC` 11字のみ、または `ENE` 13字のみ）で選択した候補について、モデル選択に一切使っていない他方のクリブ（`ENE` 13字または `BC` 11字）の一致文字数を採点する。

## 4. 対照実験と判定基準

1. **小規模総当たりオラクル（実行時 `assert`）**：
   - Part A の1階差分ハッシュ結合と素朴な全窓×全経路×全832式総当たりの完全一致検証。
   - Part B2 の2分割鳩の巣索引（`ENE >= 12/13 & BC >= 10/11, \Delta in [-256, +256]`）と素朴な3重ループ総当たりの完全一致検証。
   - Part C の任意文字表区間ズレ CSP ソルバーとミニチュア $S_8$（$8! = 40,320$ 文字表×8シフト）全順列総当たりオラクルの完全一致検証。
2. **盲検陽性対照（12件）**：
   - Part A 用4件（非ゼロ指標 $d \neq 0$ × 列転置/AMSCO/渦巻 × 語句・段落ジャンプ $\Delta \in \{+9, -18, +47, +1850\}$）。
   - Part B 用4件（`Trans -> RK` × 語句/改行ジャンプ $\Delta \in \{+7, -14, +31, -62\}$、うち2件は `ENE` 内1字誤字＋`BC` 内1字誤字を同時注入）。
   - Part C 用4件（無作為 $26!$ 共通文字表×定数シフト×語句/改行ジャンプ $\Delta \in \{+5, -12, +19, -31\}$）。
3. **陰性対照（文字度数保存シャッフル10本）**：K4 と同一のコーパス・経路・区間ズレ範囲・閾値・言語モデル採点をシャッフル10本に適用する。

## 5. 計算資源と所要時間見積もり

- 使用スレッド数：**6 スレッド**（一時ディレクトリ `%LOCALAPPDATA%\Temp\k4_h293_gapped_rk_work`）。
- 予想所要時間：コーパス取得・整形を含め約 **60〜150 秒**（計算本体は約 **30〜60 秒**）。
