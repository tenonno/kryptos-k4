# 語頭の文字を鍵にする英文鍵方式

## 根拠

- 文章の各単語の最初の文字を並べて鍵にするのは、手作業の古典的な工夫。
- Wilson は、K2 の鍵 ABSCISSA が K1 の詩の語頭（ABSence、light＝C、Iqlusion、Subtle Shading、And）から読めると指摘した（作者は未確認、[marker_inventory.md](../../notes/marker_inventory.md)）。
- 作者は「I have left instructions in the earlier text that refer to later text」と述べた（WIRED 2005、一次）。
- 連続した文字を鍵にする形は Gutenberg 全体で除外済み（[gutenberg_rk](../gutenberg_rk/REPORT.md)、H126・H127）。語頭だけを拾う形は、他の人の試みも含めて記録がない。

## 対象

1. **K1〜K3 の平文**：区切りは Wilson の転写（リポジトリの平文と文字が一致することを確認）。K2 は訂正後の XLAYERTWO。語頭の列（163字）、区切りの X を除いた語頭の列（157字）、比較用の語末の列（163字）。
2. **Project Gutenberg の英語の本**：H126 と同じ公式フィードの一括アーカイブ、同じ6万冊余り、同じ前置き・後置きの除去。単語は英字の連なり（アポストロフィでつながる語は1語、ハイフンで区切る）。アクセント付きの文字は基本の英字に直す。各語の最初の文字を並べた列を本ごとに作る。

## 模型と判定

- 第1段（全冊）：[gutenberg_rk の走査器](../gutenberg_rk/scanner_rs/src/main.rs) と同じ。標準表・KRYPTOS 表、92通りの位置対応、Vigenère／Beaufort／Variant Beaufort、周期12までの重ねがけ。公開24字すべてを満たす設定を記録する。偶然の一致はほぼ起きない（H126 の対照で0件）。
- K1〜K3 は文字列が短いので、任意の文字表の厳密ソルバー（symbolic_routes）でも調べる。
- 陽性対照は H126 の走査器で確認済み（20/20）。語頭の列の作り方は、取り出し後の文字列を小さな本で目視確認する。

## 計算資源

アーカイブの再取得（約11.3GB、約2時間）と、走査（語頭の列は全体の約5分の1なので、12スレッドで約2時間）。

## 予測

一致した設定があれば、残り73字の平文が一意に決まる。その場合は英文らしさと、鍵にした本・位置の妥当性で評価する。
