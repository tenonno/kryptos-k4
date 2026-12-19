# 語頭の文字を鍵にする英文鍵方式

- **新たに読めた K4 の文字：0字**
- **結論：証明した範囲で解なし。**
  - K1〜K3 の平文の語頭の列（区切りの X を含む形・除いた形）と語末の列：文字表を固定した形でも任意の文字表でも、公開24字と両立する窓は0件。
  - Project Gutenberg の英語の本6万1,678冊の語頭の列（38.8億字）：標準表・KRYPTOS 表、92通りの位置対応、Vigenère／Beaufort／Variant Beaufort、周期12までの鍵の重ねがけで、どの連続97字を鍵にしても両立する設定は0件。
- 仕様：[SPEC.md](SPEC.md)。連続した文字を鍵にする形（[gutenberg_rk](../gutenberg_rk/REPORT.md)、H126・H127）を、語頭だけを拾う形に広げた。

## 1. K1〜K3 の平文

| 列 | 字数 | 文字表固定（552設定／窓） | 任意の文字表（厳密ソルバー） |
|---|---|---|---|
| 語頭 | 163 | 0件 | 両立0・不両立1万8,492・未判定0 |
| 語頭（区切りの X を除く） | 157 | 0件 | 両立0・不両立1万6,836・未判定0 |
| 語末（比較用） | 163 | 0件 | 両立0・不両立1万8,492・未判定0 |

- 区切りは Wilson の転写で、文字をつなげるとリポジトリの K1〜K3 の平文と一致する（[k123_words.json](k123_words.json)）。K2 は訂正後の XLAYERTWO。
- 再現：`python run_k123.py`（結果は [k123_results.json](k123_results.json)）。

## 2. Project Gutenberg 全体

| 項目 | 値 |
|---|---|
| 本 | 英語（目録で Type=Text, Language=en）6万1,678冊 |
| 語頭の字数・窓 | 38億7,666万字、38億7,074万4,057窓（本の境目をまたがない） |
| 1窓あたりの設定 | 92位置対応 × 文字表2 × 演算3 = 552（各設定で周期1〜12の重ねがけを含む） |
| 照合した設定 | 約2.14兆 |
| K4 で両立 | **0** |
| 所要時間 | 10スレッドで延べ2.2時間（26まとまり） |

- 語の区切り：前置き・後置きを除いた本文で、アクセント付きの文字を基本の英字に直し、英字の連なりを1語とする。アポストロフィ（' と ’）でつながる語は1語、ハイフン・数字・記号は区切り。抽出は [prepare_stream.py](../gutenberg_rk/prepare_stream.py) の `initials` モード。
- 対象の本は H126 と同じ6万1,730冊から、語頭が97字に満たない52冊を除いたもの（H126 の本はすべて新しい目録でも英語のテキスト）。
- 窓の総数は、各本の語頭の字数から計算した値と一致した。走査の記録は [scan_stats.jsonl](scan_stats.jsonl)、本の番号と語頭の字数は [book_index.tsv.gz](book_index.tsv.gz)、集計は [results.json](results.json)。

## 対照

- **陽性対照 20/20**（[結果](positive_controls_results.json)）。最初のまとまりで最も長い本（第11800番、語頭406万字）の語頭の列から、無作為な窓・位置対応・文字表・演算・周期（1〜12）で公開24字を運ぶ暗号文字を作り、同じ走査器で本全体を調べた。20件すべてで、一致は植え込んだ1件だけだった。
- **陰性対照**（[結果](negative_controls_results.json)）。K4 を並べ替えた3通りで、最初のまとまり（2,249冊、1.5億窓）を走査し、すべて0件。

## 範囲と限界

- 文字表は標準表と KRYPTOS 表に固定した。任意の文字表は K1〜K3 だけで、Gutenberg 全体では行っていない。H127 と同じく、偶然の一致を英文らしさで選別する別の設計が必要になる。
- 転置は92通りの決まった形だけ。
- 語の区切りの流儀（ハイフンでつないだ語を1語とみなす、数字を語に数える、など）が違えば列が変わる。今回は上の1通りだけ。
- 本は Gutenberg の版に限る。作者が使った版と改行・脚注・見出しの扱いが違えば、列がずれる。

## 再現

```powershell
# 1. 公式フィードから取得（約11.3GB）。本家が 503 を返す間は公式ミラー gutenberg.pglaf.org の同じファイルを使った
curl -C - -o txt-files.tar.zip https://www.gutenberg.org/cache/epub/feeds/txt-files.tar.zip
curl -o pg_catalog.csv.gz https://www.gutenberg.org/cache/epub/feeds/pg_catalog.csv.gz
# 2. 語頭の列を作りながら走査（gutenberg_rk の走査器）
python ../gutenberg_rk/prepare_stream.py <txt-files.tar.zip> <pg_catalog.csv> <workdir> initials
python ../gutenberg_rk/run_scan.py <workdir> 10
# 3. 陽性対照（本の語頭の列を1行の文字列で保存したファイルを渡す）
python ../gutenberg_rk/positive_controls.py <book.alpha> 20 ../initials_rk/positive_controls_results.json
```

使ったアーカイブは2026年11月9日版（11,333,943,015 バイト）。本文と中間ファイルはリポジトリに含めない。
