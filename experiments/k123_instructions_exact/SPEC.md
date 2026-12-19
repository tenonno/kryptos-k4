# K1〜K3 の平文に残された指示を手順として読む

## 根拠

作者は「I have left instructions in the earlier text that refer to later text」と述べた（WIRED 2005年、一次）。K1〜K3 の平文から指示として読める語句を拾い、手順として読める形を事前に有限個に絞って、既存の除外と照合した（[k123_instructions.md](../../notes/k123_instructions.md)）。既存の除外に含まれない次の3つを調べる。

## 対象

転置の集合 T：転置なし、92通りの位置対応（[maps_92_full.tsv](../gutenberg_rk/maps_92_full.tsv)）、K3 型の二重回転（H43 の写像4,180通り）、鍵語による列転置（19語、順・逆）。鍵の番号は、平文の位置か暗号文の位置のどちらでも試す。

- **R1（LAYER TWO を、K1 と K2 の方式を2層に重ねると読む）**：暗号文字 ≡ ±平文字 ± PALIMPSEST[·] ± ABSCISSA[·]（mod 26）。符号は8通りすべて。文字表は KRYPTOS 表（K1・K2 と同じ）と標準表。鍵の位相は10×8通りすべて。各層の鍵の番号は、平文の位置か暗号文の位置か（転置を2層の間に挟む形を含む）。
- **R2（指示の語を鍵と文字表にする）**：鍵語19語（WEBSTER、WILLIAMWEBSTER、WW、YESWONDERFULTHINGS、WONDERFULTHINGS、EQUAL、LAYERTWO、IQLUSION、UNDERGRUUND、DESPARATLY、CANDLE、BREACH、UPPERLEFTHANDCORNER、LANGLEY、INVISIBLE、MAGNETICFIELD、KRYPTOS、PALIMPSEST、ABSCISSA）を周期鍵にする。位相はすべて試す。文字表は標準表、KRYPTOS 表、19語それぞれの混合文字表（Quagmire III）。演算は Vigenère／Beaufort／Variant Beaufort。
- **R3（K3 の「左上の角に小さな穴を開け、少し広げる」を転置と読む）**：格子の左上から斜めに読む転置（幅または高さ2〜48、行ごと・列ごとの書き込み、斜めの向き4通り、順・逆の計752通り）と鍵語の列転置（38通り）に、周期1〜12の任意の鍵を組み合わせる。文字表は標準表・KRYPTOS 表、演算は3通り。

## 判定

R1・R2 は鍵が決まっているので、公開24字すべての一致を求める。R3 は、公開24字から求めた鍵の値が同じ剰余類の中でそろうかを調べる。どれも厳密な判定で、焼きなましは使わない。

## 対照

陽性対照：各形から無作為に5設定を選び、公開24字を運ぶ暗号文字を作って（他の73字は無作為）、同じ手順で回収できるかを確かめる。陰性対照：K4 を並べ替えた3通りに同じ手順を適用する。

## 予測

一致した設定があれば、R1・R2 では97字すべて、R3 では鍵が決まった位置の文字が読める。

## 計算資源

1スレッドで1分程度。対照も含めて10分程度。
