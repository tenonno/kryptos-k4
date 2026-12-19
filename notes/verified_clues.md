# Kryptos K4 検証用の前提と出典

作者が公表した24文字と、彫刻・暗号文から追試できる事実を基準にする。以下の表の位置は両端を含む。Python のスライスだけは末尾を含まない。後日の作者説明は末尾に別掲した。

## 公式クリブと刻字

### 1. K4暗号文と文字数
- **文字数**: **97文字**（すべて大文字アルファベット A–Z）
- **暗号文**:
  ```text
  OBKRUOXOGHULBSOLIFBBWFLRVQQPRNGKSSOTWTQSJQSSEKZZWA
  TJKLUDIAWINFBNYPVTTMZFPKWGDKZXTJCDIGKUHUAUEKCAR
  ```
- **K3との境界にある `?`**: 彫刻上では K4 の直前に疑問符 `?` が存在するが、Jim Sanborn が公表した全4件の公式クリブ位置は、すべて `?` を除いた **97文字（`O` を1文字目とする 1-indexed）** を基準として厳密に整合する。

### 2. Jim Sanborn による公式クリブ一覧（計24文字／全97文字の約24.7%）

| 公開時期 | 出典 | 1-indexed 位置 | 0-indexed 範囲 (`k4/data.py`) | 暗号文スライス | 確定平文 | 文字数 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 2020年4月に私信、8月に公開承認 | Sanborn のメール（Dunin の公開時期記録） | 22–25 | `21:25` | `FLRV` | `EAST` | 4 |
| 2020年1月 | *The New York Times* | 26–34 | `25:34` | `QQPRNGKSS` | `NORTHEAST` | 9 |
| 2010年11月 | *The New York Times* | 64–69 | `63:69` | `NYPVTT` | `BERLIN` | 6 |
| 2014年11月 | *The New York Times* | 70–74 | `69:74` | `MZFPK` | `CLOCK` | 5 |

- **連結ブロック**:
  - `21:34` (0-indexed): `FLRVQQPRNGKSS` $\rightarrow$ **`EASTNORTHEAST`**（13文字）
  - `63:74` (0-indexed): `NYPVTTMZFPK` $\rightarrow$ **`BERLINCLOCK`**（11文字）

**各ヒントの原文での言い回し（2026年12月確認）**。どのヒントについても、暗号文の i 字目が平文の i 字目に1字ずつ復号されると Sanborn 本人が述べた資料は見つからなかった。位置の対応を述べた文は記者の地の文。したがって、作者の言葉を根拠に「全体の処理が位置を保つ（転置を含まない）」と結論することはできない。

- 2010年（NYT、John Schwartz）：記者の地の文で「The characters that are the 64th through 69th in the final series on the sculpture read NYPVTT. When deciphered, they read BERLIN.」 [NYT 記事の転載](https://www.nbcnews.com/id/wbna40294019)
- 2014年（WIRED、Kim Zetter）：記者の地の文で「the new clue clock is deciphered from the next five letters that follow it」。暗号文の文字は挙げていない。 [Slate への転載](https://www.slate.com/articles/technology/technology/2014/11/new_kryptos_clue_hint_for_solving_the_cia_s_mysterious_sculpture_puzzle.html)
- 2020年1月（NYT）：「the word NORTHEAST, at positions 26 through 34」。暗号文の文字にも復号という動詞にも触れていない。 [Schmeh による引用](https://scienceblogs.de/klausis-krypto-kolumne/2020/01/30/jim-sanborn-publishes-new-kryptos-clue/)
- 2020年4月〜8月（EAST）：Sanborn が K4 の文字配置を示す画像を数人に送り、その中に新しい4字があった。Schwartz のツイートは Sanborn の言葉として「I released this layout to several people as early as April」と伝える。22〜25字目という位置は、この配置画像に由来する又聞きの情報。Dunin のページは位置を書かず、EASTNORTHEAST を連続して配置した図に「Assuming that all clues are correct」と前置きしている。 [Schmeh の記事](https://scienceblogs.de/klausis-krypto-kolumne/2020/08/24/jim-sanborn-publishes-another-new-kryptos-clue/) · [Intel Today の経緯記事](https://inteltoday.org/2020/09/28/the-kryptos-sculpture-jim-sanborn-this-is-the-third-and-to-be-sure-final-clue-update-and-now-a-4th-clue/) · [Dunin](https://www.elonka.com/kryptos/)

97文字という長さは CIA の作品解説にも明記されている。クリブを刻字に重ねた配置と公開順は Dunin の記録にある。EAST は、NORTHEAST より後に公表された。 [CIA・作品解説](https://www.cia.gov/legacy/headquarters/kryptos-sculpture/) · [Dunin・公開時期と刻字上の位置](https://www.elonka.com/kryptos/) · [NYT・2014年の取材](https://www.nytimes.com/2014/11/21/us/another-kryptos-clue-is-offered-in-a-24-year-old-mystery-at-the-cia.html) · [NYT・2020年1月の発表](https://www.nytimes.com/interactive/2020/01/29/climate/kryptos-sculpture-final-clue.html)

## 暗号文から再計算できること

- 26文字種すべてを使い、一致指数は 0.03608247。計算式は各文字の出現数を n として Σ n(n−1) / (97 × 96)。
- 公表24文字のうち同位置で一致するのは **33字目の S と74字目の K の2箇所**。したがって、自分自身に写せない単層の換字をこの位置関係で適用することは不可能。転置を組み合わせれば対応位置が変わる。 [暗号文・公表文字の定義](../k4/data.py)
- Quagmire III の同一文字表を循環シフトすると、同じ鍵位相の組はすべて不動点になるか、一つも不動点にならない。全クリブを位相別に調べると周期1〜26で通過するものはない。この範囲は不動点の個数だけからは導けない。 [H01 の検査](../experiments/h01_periodic_poly.py)
- ラグ7で同じ文字が9組。一致数の最大をラグ1〜48の中から選ぶ操作まで再現すると、文字度数固定の10万回のシャッフルで9組以上が9,041回。ラグ7を先に指定した場合は477回。 [再現コード](../experiments/review_wave6.py) · [独立レビュー](independent_review_wave7.md)

## 作者と設計協力者の証言

2026年12月8日に各出典の本文を取得して照合した。引用は原文どおり。「確認」の列は、一次＝本人が直接答えたインタビューや本人の書簡、二次＝第三者の記録や記者の要約、未確認＝本文を取得できなかったもの。

| 資料 | 確認 | 原文で確認できたこと | 検証上の扱い |
|---|---|---|---|
| 1999年6月、Deseret News（NYT配信） | 二次 | K1〜K3 を手で解いた CIA の David Stein が「Kryptos was meant to be solved with pencil and paper」と述べた。Webster はコンピュータの使用を擁護。記者の地の文で、Sanborn は彫刻に「a riddle within a riddle」があり、4つの暗号文がすべて解けて初めて解けると述べた。 [記事](https://www.deseret.com/1999/6/17/19451083/cia-s-artistic-enigma-yields-all-but-the-final-clue/) | 「紙と鉛筆」は Stein の発言で、設計者の発言ではない。 |
| 2003年、Dunin の訪問記録（Sanborn） | 二次 | 位置のずれた文字について「They're important」。誤綴りは意図的だが、何の文字かより「it's more the orientation of those letters that's useful there」、後に「positioning」が重要と繰り返した。暗号化は Scheidt ではなく Sanborn 自身が行った。「recovering the original matrix and running it through all the possible "shifts"」を誰も試していないことに驚いた。表の余分な L の話には反応したが答えなかった。 [scirealm の転載](https://scirealm.org/KryptosHints.html) | Dunin の聞き書きで逐語性は保証されない。誤綴りと位置のずれた文字の「位置」が重要という具体的な発言は、他の資料にない。 |
| 2003年、Dunin の訪問記録（Scheidt、Warzin の補足付き） | 二次 | 鍵を回収する必要があり、鍵は彫刻に隠されている。第4部は紙と鉛筆で素直に解けるように設計し、英語を「disguise」した。「In analog systems (as used in Kryptos) the 'key' is the algorithm.」「How do you deliver a message in such a way that it conveys not only the encrypted data, but also the key?」行き止まりを仕込んだことを示唆した。 [scirealm の転載](https://scirealm.org/KryptosHints.html) | 聞き書き。2004年頃の講演での「I used a bit of stego when designing the fourth part」は、転載元自身が「unreliable source」と注記している。 |
| 2005年1月、WIRED の Sanborn Q&A | 一次 | 「Kryptos の文を読むだけで解けるか」に「Well, yeah」。ただし質問は彫刻全体についてで、解いた後に CIA の敷地で場所を探す必要もあると述べた。技法は「five or six」。Scheidt の方式を改変し、自作の方式も使った。「I did use some matrix codes Ed gave me, and I have also designed visual systems for encoding」。「most of my things are rife with mistakes on purpose」。「I have left instructions in the earlier text that refer to later text」。 [Q&A](https://www.wired.com/2005/01/questions-for-kryptos-creator/) | 意図的な誤りが「多い」という発言は、1字の誤りまでしか許していない H102・H103 の範囲外を示唆する。前の部分に後の部分への指示があるという発言も、K4 の手順に直接関わる。 |
| 2005年1月、WIRED の Scheidt Q&A | 一次 | 「There are four different processes. Two of them are similar and the other two are different things.」「the last process, I masked the English language」「you need to solve the technique first and then go for the puzzle」「The masking technique may not be known.」Sanborn が手を加えた可能性は「It's possible I guess」。残りの文字数を「I think there are 98 characters left」と述べた。解いた文の内容がさらに符号（例：「cake」が時刻を意味する）を含みうるとも述べた。 [Q&A](https://www.wired.com/2005/01/inside-info-on-kryptos-codes/) | 「98」は記憶違いか、疑問符を含めた数かは不明。 |
| 2014年11月、WIRED（CLOCK 公表時） | 二次 | 記者の地の文で、Sanborn はベルリンの時計の中でも集合論時計（Mengenlehreuhr）に最も惹かれていると述べた。本人の言葉として「Most people have no idea who Dieter is」。 [記事](https://www.wired.com/2014/11/second-kryptos-clue/) | 2025年の書簡は K4 の Berlin Clock を世界時計と明言しており、こちらが優先する。 |
| 2014年11月、NYT | 未確認 | 「You'd better delve into that particular clock」とされる発言は、NYT が取得を拒否したため本文で確認できていない。 [記事](https://www.nytimes.com/2014/11/21/us/another-kryptos-clue-is-offered-in-a-24-year-old-mystery-at-the-cia.html) | 引用として使わない。 |
| 2025年8月、Sanborn の公開書簡 | 一次 | 「If they don't, then (CLUE) what's the point? Power resides with a secret, not without it.」 [書簡](https://www.elonka.com/kryptos/OpenLetterAug2025.html) | 方位・座標などの読解は仮説。 |
| 2025年10〜11月、RR Auction の出品説明（Lot #2001、11月20日落札） | 二次 | K4 は「the original coding system for K4」、K1〜K3 は「the original coding charts used to create K1, K2, and K3」と別の語で記載。形態の記載なし。競売会社は現物を確認していない。 [出品ページ](https://www.rrauction.com/jim-sanborn-kryptos-k4-solution-auction/) · [落札の告知](https://content.rrauction.com/jim-sanborns-complete-kryptos-archive-sells-for-962500-at-auction/) · [説明記事](https://content.rrauction.com/kryptos-k4-discovered-not-solved-heres-what-actually-happened/) | 語の違いから方式の形態を推測しない。 |
| 2025年11月12日、Sanborn の公開書簡 | 一次 | 下の「後日の作者説明」に原文を記録した。 | — |
| 2025年11月12日、Scientific American | 二次 | 会見での本人の言葉として「Who says it is even a math solution?」「I was fortunate not to understand mathematics, probably in my ability to make the code.」 [記事](https://www.scientificamerican.com/article/cia-kryptos-puzzle-creator-releases-final-clues/) | 記事の K5 の要約（「same coded words」）は書簡の原文と異なる。書簡を優先する。 |

## K4 平文の公開状況（2026年12月8日確認）

公開されていない。

- Jarett Kobek と Richard Byrne が2025年9月、スミソニアン・アメリカ美術アーカイブの Sanborn 文書を撮影した画像から、切り貼りされた紙片の平文を組み立てた。Kobek は「Rich and I recovered the plaintext. There's no way on earth that this is a cryptographic solve」と述べている。 [Zona Motel のインタビュー](https://zonamotel.substack.com/p/interview-kryptos-k4-uncovered-jarett)
- Sanborn は正しいと確認した。2人は秘密保持契約への署名を断り、競売会社の弁護士から公開すれば著作権侵害などで訴えると警告されたと主張している。Sanborn の依頼で、スミソニアンは該当ファイルを2075年まで封印した。 [Wikipedia の該当節](https://en.wikipedia.org/wiki/Kryptos)
- 2025年11月の書簡で、Sanborn は「several people have seen the K4 plain text over the years but have chosen to not release it」と書いた。
- solvekryptos.com が掲げる97字の全文は、公開語24字以外を推測で埋めた「再構成」。サイト自身が、本物の平文は非公開で、方式はその推測から逆算したため97字が合うのは当然だと認めている。証拠として使わない。 [solvekryptos.com](https://solvekryptos.com/)

## 彫刻の観察と公式訂正

- **改行**　25行目の疑問符の直後に OBKR があり、その下は31字ずつの3行。対応する公表平文は27行末の BER と28行頭の LINCLOCK に分かれる。 [刻字への重ね合わせ](https://www.elonka.com/kryptos/) · [作業用の行データ](../k4/sculpture_layout.py)
- **Y・A・R と余分な L**　Dunin は2002年10月の拓本調査で、K3 冒頭の Y・A・R が浮いていることを記録した（年表の2002年10月24日の項）。Dunin の Antipodes の頁は、表の一行の末尾に余分な L があり、それは位置のずれた文字と「the same line」だと記す。Sanborn は2003年に位置のずれた文字を「important」と述べた（上表の二次記録）。具体的な使い方は未特定。 [Dunin の調査年表](https://www.elonka.com/kryptos/KryptosTimeline.html) · [Antipodes との違い](https://www.elonka.com/kryptos/sanborn/antipodes.html)
- **方位図・天然磁石・モールス符号**　CIA の解説は、銅板に1,735字が切り抜かれていること、素材に天然磁石を使ったことを記す。彫刻の方位図と EASTNORTHEAST の関係、真北・磁北の選択には別の根拠が要る。 [CIA の現地写真と解説](https://www.cia.gov/legacy/headquarters/kryptos-sculpture/)
- **姉妹作品 Antipodes**　Dunin の記録では、英字面は K3 → K4 → 空白 → K1 → K2 → K3 → K4 →（空白なし）K1 → K2 の途中まで。K2 の WW に対応する位置に、Kryptos にない2つの点がある。K4 の暗号文が2回現れる。復号の鍵や解答を刻んだという根拠にはならない。 [Dunin の比較記録・Differences between Antipodes and Kryptos](https://www.elonka.com/kryptos/sanborn/antipodes.html)
- **K2 の末尾**　2006年4月19日、Sanborn が「No, that last part is wrong」と伝え、彫刻上で1文字が欠けていると示した。研究者は暗号文の末尾から9番目に S を補い、平文末尾を X LAYER TWO と復元し、Sanborn が確認した。作者自身の制作で暗号文の文字が欠けた実例。以前の ID BY ROWS を K4 の行読み指示として扱う根拠は失われた。K1〜K3 に標準と異なる綴りはあるが、各箇所の意図は個別に確かめる必要がある。 [当事者による訂正記録](https://www.elonka.com/kryptos/CorrectedK2Announcement.html)

<details>
<summary>後日の作者説明（2025年11月12日の公開書簡）</summary>

原本は DocumentCloud 26229389（自動取得は拒否される）。ユーザーがダウンロードした `adobe-scan-nov-12-2025.pdf`（SHA-256 `76a5358f793fbcc4532a5f6ce72145b401a4d43cadf7aacd82e94e08fe798113`、2ページ）を読んだ。書簡は平文を含まない。引用は原文どおり（スキャンの誤字はそのまま）。

- 「K4 has not been solved or decrypted. The scrambled plain text was found, but without the coding method or key, this is a very important distinction. The method of decryption also known as the Key is in this auction and is still very much a secret.」作者は方式と鍵を同じものとして扱っている。Scheidt の「the 'key' is the algorithm」（2003年）と一致する。
- 手がかり1：「Two events had a significant role to play while I was writing the plain text of Kryptos in 1988. The first was my second trip to Egypt in late 1986, and the second was the fall of the Berlin Wall.」平文を書く際の出来事として挙げている。壁の崩壊は1989年11月で、1988年の執筆と時期が合わない点は原文のまま。
- 手がかり2：「The Berlin Clock in K4 is the World Clock in Berlin that was the gathering place for the crowds that brought down the Berlin wall.」平文中の語の指す対象の説明で、方式との関係は述べていない。
- 手がかり3：「The codes of Kryptos from the morse code at the beginning through K5 are about delivering a message.」Scheidt の2003年の発言（暗号データと鍵を同時に届ける方法）と同じ表現。
- 文字数の調整：「I had to be sure that the words and the coded letters would fit on the curved copper panel, justified margin to margin top to bottom, so I made multiple versions of the text, with different lengths and coding.」
- 解読の見込み：「I thought K4 would fall with new Technology in ten years.」
- K5：「K5 is 97 characters long, has a similar coding system to K4, has the words BERLINCLOCK in the same position as in K4」。同じ位置にあるのは平文の語で、暗号文が同じとは書いていない。Scientific American の要約にある「same coded words」は原文にない。

施設としての世界時計：ベルリン市の解説によれば、Erich John の設計で1969年9月30日に公開された24角の回転円筒。統一後の修復で、誤った時間帯に置かれていた都市を直し、都市を追加した。 [市の施設解説](https://www.berlin.de/sehenswuerdigkeiten/3561749-3558930-weltzeituhr.html) · [会見映像](https://www.youtube.com/watch?v=QTGcaCPIYl4)

</details>
