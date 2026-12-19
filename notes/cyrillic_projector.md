# Cyrillic Projector から見た Sanborn の鍵の隠し方（2026年12月8日）

Sanborn の別作品 Cyrillic Projector（1990年代初め制作、1997年にノースカロライナ大学シャーロット校へ設置）は2003年に解読された。同じ作者が鍵をどう隠したかの実例として調べた。

## 確認した事実

- **方式**：K1・K2 と同じ型の Vigenère（Quagmire III 型）。キリル字母は Ё を除く32字。文字表の鍵語は ТЕНЬ（ロシア語で「影」）、各文字のずらし量を決める鍵語は ЙБАСГТ。暗号文は2つの文書に分かれる。 [Wilson の解説](https://scirealm.org/CyrillicProjector.html)
- **鍵語の隠し方**：暗号文の中に、ラテン文字の「MEDUSA」が埋め込まれている。キリル文字の МЕДУЗА の各文字について、標準の字母順での位置を求め、鍵付き字母の同じ位置の文字に置き換えると ЙБАСГТ になる。この対応は手元で再計算して確かめた。 [Wilson](https://scirealm.org/CyrillicProjector.html) · [Dunin の転写](https://www.elonka.com/kryptos/cyrillic.html)
- **鍵付き字母の異常**：表は「ТЕНЬАБВГДЖЗИЙКЛМОПРСУФХШЦЧ…」で、鍵語を先頭に置いて残りを順に並べる標準の作り方から外れ、Ш だけが Х の後ろへ移されている。Wilson の転写と Dunin の転写の両方で同じ。
- **誤綴り**：解読されたロシア語の平文には綴りの誤りがあった（Kryptos Group の2003年の発表）。意図的かどうかは不明。 [発表](https://www.elonka.com/kryptos/CyrillicProjectorAnnouncement.html)
- **解読の経緯**：2003年6月に3人が独立に写真から転写し、7月に Frank Corr、9月に Mike Bales が独立に同じ方式を見つけた。暗号解析で解かれた。
- **Kryptos との関係**：作者は2005年に「The Cyrillic Projector has some of the same code that's on the CIA piece, but it does have some alterations」という質問に、作品の共通の目印として暗号を残したと答えた（[WIRED 2005](https://www.wired.com/2005/01/questions-for-kryptos-creator/)）。

## K4 への示唆

1. **作者の手口**：主題の語で文字表を作り（ТЕНЬ、KRYPTOS）、本文中に見た目の違う手がかり語を埋め込み、それを表で変換して鍵にする。Kryptos で見た目の違う文字は、K3 冒頭の浮いた Y・A・R と表の余分な L。作者は2003年に YAR を「important」と述べた。同じ変換を当てはめると、YAR は標準→KRYPTOS で XKL、逆で CHB になる（L を加えると XKLE、CHBR）。
2. **ただし、この手口だけでは K4 にならない。** Cyrillic Projector の本体は周期的な Quagmire 型で、K4 では鍵語が何であっても成り立たない（H01）。手がかり語を種にする自己鍵や漸進鍵も、任意の文字表と任意の種で除外済み（quagmire_autokey_exact、wave C ほか）。手がかり語を暗号文に挿入する形（MEDUSA のような）も、周期12以下では公開語1つの中で既に矛盾する（H25）。
3. **Scheidt の説明と整合する。** K1・K2 と Cyrillic Projector は同じ型で、K4 は「別の工程」（マスキング）だと Scheidt は述べた。Cyrillic Projector は K4 のマスキングの実例ではなく、K1・K2 型の実例と見るのが自然。
4. **残る含意**：鍵の材料が作品上の見た目の違う文字に置かれ、表を通して変換される、という作者の手口が実例で確認できた。K4 のマスキング工程がこれと同じ鍵の受け渡しを使っているなら、YAR・余分な L は鍵の材料の最有力候補になる。ただし、それを使う「別の工程」が分からない限り、検証の形にならない。
