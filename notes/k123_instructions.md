# K1〜K3 の平文に残された指示の一覧（2026年12月10日）

作者は「I have left instructions in the earlier text that refer to later text」と述べた（WIRED 2005年1月、一次、[verified_clues.md](verified_clues.md)）。この発言は K2 末尾の訂正（2006年）より前だが、作者は当時から本来の平文（X LAYER TWO）を知っていた。ここでは K1〜K3 の平文から指示として読める語句を拾い、手順として読める形を事前に有限個に絞って、既存の除外と照合する。残った形は [k123_instructions_exact](../experiments/k123_instructions_exact/SPEC.md) で調べる。

平文の区切りは Wilson の転写（[k123_words.json](../experiments/initials_rk/k123_words.json)）。

## 語句と読み方

| 語句（場所） | 手順としての読み方 | 既存の除外 | 扱い |
|---|---|---|---|
| X LAYER TWO（K2 末尾） | a. 2段の暗号化 | 一般形は2段の組み合わせ多数（H03・H21・H23・H26・H92 など） | 具体形だけを残す |
| 同 | b. K1 と K2 の方式（KRYPTOS 表の Quagmire III、鍵 PALIMPSEST・ABSCISSA）を2層に重ねる。鍵は周期40 | 単独の鍵語は H43（K3 型回転）・H01（周期26以下）。**周期40の合成鍵はない**（H01 は周期26以下、H101 は互いに素な周期の組で、10と8は互いに素でない） | **R1 で検証** |
| 同 | c. 表の2段目（ある行）を文字表に使う | 任意の文字表の周期換字は周期26以下で除外（H01） | 済み |
| 同 | d. 彫刻のもう1層（表の面、K2 の暗号文）を鍵にする | H108（両パネル・K1〜K3）・H110（表の重ね合わせ） | 済み |
| 同 | e. 鍵語 LAYERTWO | H43（K3 型回転）、H01（周期換字） | 転置との組み合わせを R2 に含める |
| ONLY WW（K2） | William Webster の名を鍵・文字表に使う | 周期換字は H01 で除外。固有名は辞書（H105）に含まれない可能性がある | **R2 で検証** |
| 座標 38 57 6.5 N 77 8 44 W（K2） | 数字の鍵・列順・格子の寸法 | H05（座標数値鍵・数値列転置）、H43（方位角） | 済み |
| THEY USED THE EARTHS MAGNETIC FIELD（K2） | 方位・磁気偏角 | H43 Part B（方位角・1990年の偏角・32方位） | 済み |
| CAN YOU SEE ANYTHING Q（K3 末尾） | カーターの答え「Yes, wonderful things」を鍵にする | 周期18以下の周期換字は H01 で除外。転置との組み合わせは未確認 | **R2 で検証** |
| I MADE A TINY BREACH IN THE UPPER LEFT HAND CORNER AND THEN WIDENING THE HOLE A LITTLE（K3） | 格子の左上から始め、斜めに広げながら読む転置 | ルート転置は特定の寸法だけ（H03 の 98・99・100 字）。斜め読みの全寸法はない | **R3 で検証** |
| 誤綴りの文字 Q・U・A と余分な L（K1〜K3、表） | 鍵語 EQUAL など | 作者は認めていない（[marker_inventory.md](marker_inventory.md)） | R2 に鍵語として含める |
| 誤綴りの語 IQLUSION・UNDERGRUUND・DESPARATLY | 鍵語 | H43（K3 型回転）、H01 | 転置との組み合わせを R2 に含める |
| ID BY ROWS（訂正前の K2 末尾） | 行で読む | 作者の制作上の事故による読み。2006年に作者が否定 | 対象外 |
| K1 全文（BETWEEN SUBTLE SHADING …） | 手順として読める語がない | — | 対象外 |
| THE INFORMATION WAS GATHERED AND TRANSMITTED UNDERGROUND TO AN UNKNOWN LOCATION ほか K2 の物語部分 | 手順として読める語がない | — | 対象外 |

## 残す形

- **R1**：K1・K2 の鍵を重ねる。鍵の位相（10×8通り）と各層の向き（足すか引くか）をすべて試す。転置なし、92通りの位置対応、K3 型の二重回転（H43 の写像）、語句由来の鍵語による列転置と組み合わせる。
- **R2**：語句由来の鍵語（下の一覧）を、周期鍵と文字表（Quagmire III）として使う。R1 と同じ転置と組み合わせる。列転置は鍵語の長さが15以上のものも含む（幅14以下の全列順は H88・H102 で除外済み）。
- **R3**：左上から斜めに読む転置（格子の幅2〜48、行ごと・列ごとの書き込み、斜めの向き4通り、順・逆）× 標準表・KRYPTOS 表 × Vigenère／Beaufort／Variant Beaufort × 周期1〜12の任意の鍵。

鍵語：WEBSTER、WILLIAMWEBSTER、WW、YESWONDERFULTHINGS、WONDERFULTHINGS、EQUAL、LAYERTWO、IQLUSION、UNDERGRUUND、DESPARATLY、CANDLE、BREACH、UPPERLEFTHANDCORNER、LANGLEY、INVISIBLE、MAGNETICFIELD、KRYPTOS、PALIMPSEST、ABSCISSA。
