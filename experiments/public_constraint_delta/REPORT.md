# 公開一次資料からの新規復号制約デルタ監査レポート（`public_constraint_delta`）

## 1. 総合判定

今回確認できた公開記録と既存実験の範囲では、未知の平文を予測できる新しい復号手順は得られなかった。追加の K4 探索は実施していない。以下は資料を三群に分けた調査記録であり、本文を直接確認できた範囲は資料ごとに異なる。

---

## 2. 既存ノート未収録の公開一次資料 3 件の精査

| # | 資料・一次 URL | 箇所（頁／時刻／画像） | 種別（手順 vs. 物語） | 確認できた事実（英語抜粋は各資料 20 語以内） | 不確実性・制約不足 | リポジトリ既存実験との厳密重複 |
|---|---|---|---|---|---|---|
| **1** | **Ed Scheidt 公開 Q&A**（Klaus Schmeh 記録、2015-10-25 Kryptos Workshop）<br>直接 URL: `https://youtu.be/25YFYKKKkDo?t=2704`<br>（査読引用: Bean, HistoCrypt 2021, p.5, p.9, `experiments/bean_east_source_audit/papers/bean_2021_author.pdf`） | 動画 **`45:04` (`t=2704`)** | **手順**（多段性・マスキング） | [Bean 公開の発言録](https://richardbean.id.au/misc/kryptos/scheidt2015.txt)で、複数の段階と英語の特徴を隠す操作に触れていることを確認した。同じ発言録の 35:42–39:07 で、Scheidt は完成した K4 を自身で復号して照合していないと説明している。動画音声との独立照合は未実施。 | 「複数段」の具体的組み合わせ（鍵展開＋換字、転置＋換字、分画＋換字、二重換字等）、適用順序、アルファベット、鍵長を一切特定しない。発言録からは各段の順序や鍵を決められない。 | 多段古典暗号群は既検証：`H02/H07`・`gromark_*`（鍵展開＋換字）、`H03/H09/H17/H21/H33/H58`・`amsco_exact_recovery`（転置×換字）、`H06/H101`（二重換字）、`H08/H20/H34`（分画）、`H11/H19`（マスキング）。 |
| **2** | **Jim Sanborn 2010 年 11 月公開符号化表＆NPR 取材**<br>NYT (John Schwartz, 2010-11-20): `https://www.nytimes.com/2010/11/21/us/21code.html`<br>NPR *All Things Considered* (2010-11-22, Story ID `131520768`): `https://www.npr.org/2010/11/22/131520768/kryptos-sculptor-drops-new-clue-in-20-year-mystery` | NYT 掲載の **K1・K2 手書き符号化表画像**（`PALIMPCEST` / `ABSCISSA`）／NPR 2010-11-22 放送 | **手順・物理作業表**（ただし対象は K1/K2） | NYT が K1・K2 の手書き作業表を公開し、直後の NPR 取材で Sanborn がそれらを法医学的に調べるよう示唆（この放送の原文は未照合）。`verified_clues.md` / `hand_method_evidence.md` には 2010 年 NPR 取材が未収録。 | (1) 公開シートは **K1・K2 のみ**であり、K4 の暗号文・鍵・転置格子・アルファベットを含まない。(2) K1/K2 の折り目や誤綴りから K4 の数値パラメータを導くには恣意的な創作が不可欠。(3) NYT・NPR とも自動 HTTP 取得は `403 Forbidden`（アクセス制約）。 | `k3_worksheet_transfer/REPORT.md` が 2010 年 NYT K1/K2 表および K3 作業表転用（F1〜F3）の 100% 重複を監査済み。K1/K2 系タブロー・誤綴り鍵は `H01`, `H05`, `H15`, `sculpture_tableau_alignment` で既検証。 |
| **3** | **CIA / NSA 機密解除一次記録**<br>David D. Stein (1999), *Studies in Intelligence* Vol.43 No.1（CIA FOIA `https://www.cia.gov/readingroom/document/06712772`、GWU PDF ミラー `https://nsarchive2.gwu.edu/NSAEBB/NSAEBB431/docs/intell_ebb_010.PDF` 全 11 頁直接取得済）<br>NSA FOIA (Redacted 2007; 2013-05-21 公開 Case #61191): `https://www.nsa.gov/Portals/70/documents/news-features/declassified-documents/cia-kryptos-sculpture/KRYPTOS_Summary.pdf` | Stein 1999 **p.3, p.7, p.10–11**／NSA 2007（Bean 2021 p.3 引用） | **機関一次解析記録**（物理確認・統計観察） | Stein 本人の CIA 誌論文（既存ノート S4 は新聞記事のみ引用で本論文は未収録）を直接確認：865 字＋`?` 4 個と改変タブロー（p.3）、現地銅板の触診確認（p.7）、K4（「Part V」表記）は難度が高いが興味深いパターンがある旨の記述（p.10、一部 FOIA 黒塗りあり）、手作業解読の明言（p.11）。NSA 2007 文書は幅 7 での二重文字（`BB,QQ,SS,ZZ,TT`）整列から多表換字＋転置の可能性を指摘。 | Stein 論文は K4 の復号方式・鍵・位置に対する具体的制約を一切含まない。NSA の幅 7 二重文字所見は作者制約ではなく暗号文自体の統計観察であり、方式を一意に絞らない。NSA PDF は自動取得 `403 Forbidden`。 | 幅 7・`N=98`・ラグ 7・転置×多表換字は `H03`, `H09`, `H11`, `H16`, `H33`, `H43`, `H58`, `H66`, `amsco_exact_recovery`（`w=8..16`）および `review_wave6.py` で広範に既検証。 |

> **物語ヒントとの分離**: 2025 年 8 月公開書簡（`"what's the point?"`）および 2025 年 11 月 12 日会見（`BERLINCLOCK`＝アレクサンダー広場の *Weltzeituhr*）は既に `notes/verified_clues.md` に収録済みであり、いずれも**平文の指示対象（物語・主題）に関する説明**であって、97 文字の復号手順・順序・アルファベット・位置を制約する操作仕様は与えていない。

---

## 3. ソースアクセス制約（Source Access Gaps）
[check_public_sources.py](check_public_sources.py) による直接 HTTP 検証結果（[source_access_probe.json](source_access_probe.json)）：

- **直接取得・本文検証できた一次資料 (`HTTP 200`)**:
  - CIA の旧URLは閲覧室トップへ転送。本文を直接取得したのは GWU National Security Archive PDF (`intell_ebb_010.PDF` → ローカル保存 [stein_1999_declassified.pdf](SOURCES.md)、全 11 頁を直接抽出・精読)。
  - Klaus Schmeh 2015 Workshop YouTube ページ (`HTTP 200`；ただし音声文字起こし自体は未実施のため文言は Bean 公開の発言録で照合)。
- **自動取得不可・閲覧制限（アクセスギャップ）**:
  - **NYT 2010-11-20 (`21code.html`)**: `HTTP 403`（ペイウォール／ボット遮断により高解像度 K1/K2 符号化表画像を直接再確認不可）。
  - **NPR 2010-11-22 (`131520768`)**: `HTTP 403`（放送音声・全文トランスクリプトを直接取得不可）。
  - **NSA FOIA 2007/2013 (`KRYPTOS_Summary.pdf`)**: `HTTP 403`（`nsa.gov` 側の自動アクセス遮断により PDF 本文の直接抽出不可；Bean 2021 p.3 の引用範囲で確認）。
  - **Smithsonian AAA (`jim-sanborn-papers-15950` および 2009 年オーラルヒストリー `oral-history-interview-jim-sanborn-15700`)**: `HTTP 403`（加えて物理アーカイブの Kryptos 関連一部資料は 2025 年に作者要請で閲覧制限されており、本監査では一切アクセスを試みていない）。

---

## 4. 結論と生成物
今回確認できた範囲の資料は、**創作パラメータなしで実装・反証可能な新規 K4 復号テストを定義しない**。したがって停止規則に従い、K4 に対する新規モデル掃引は実施せず、本監査をもって **`NO ACTIONABLE CONSTRAINT`** として終了する。

- 検証スクリプト＆結果: [check_public_sources.py](check_public_sources.py), [source_access_probe.json](source_access_probe.json), [inspect_stein_pdf.py](inspect_stein_pdf.py), [stein_1999_declassified.pdf](SOURCES.md)
