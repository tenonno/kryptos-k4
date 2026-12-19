# H231　35字目を語頭にすると、44 T が全12条件の首位に残る

独立に新しく読めた平文は **0字**。9列・全行の偶奇・二字組換字を仮定し、[公開平文](../../k4/data.py)の31〜34字目を切らず、34と35の間に空白を置いた。実物の首位で **44 T は12/12条件、39 P は8/12条件**。先頭開始の6条件では43〜44 ST が初めから決まる。**2字目開始に限ると、44 T は6/6条件、39 P は2/6条件**。首位が全条件で一致するという基準を満たしたのは44 T だけである。[事前仕様](SPEC.md)・[実物の集計](summary.json)

## 35〜46の首位と上位10件の内訳

英語の学習資料は[H229の元の6冊](../anchors_constrained_readings/REPORT.md)と、[H230の著者の異なる2群](../anchors_new_books/REPORT.md)各24冊を再利用した。送りは小（±1・±3）と全奇数。35字目からの12字は語間の重みを合計して順位を付けた。公開24字は暗号表の条件に使い、得点には含めていない。表の P は39 P、T は44 T、同時は両方がある件数。自由空白は前回の首位を示す。

| 資料 | 二字組 | 送り | 35を語頭にした首位 | 自由空白の首位 | P | T | 同時 |
|---|---|---|---|---|---:|---:|---:|
| 元の6冊 | 先頭 | 小 | YOURPLANSTEN | YOURPLANSTEN | 10 | 10 | 10 |
| 元の6冊 | 先頭 | 全奇数 | SOMEPLANSTHA | SOMEPLANSTHA | 10 | 10 | 10 |
| 元の6冊 | 2字目 | 小 | YOURPLANETRA | YOURPLANETRA | 9 | 6 | 5 |
| 元の6冊 | 2字目 | 全奇数 | MOREPLANETRA | MOREPLANETRA | 7 | 7 | 6 |
| test_pt | 先頭 | 小 | BOYSPLANSTEN | WOODPLANSTEN | 10 | 10 | 10 |
| test_pt | 先頭 | 全奇数 | SOMEPLANSTHA | WOODPLANSTHA | 10 | 10 | 10 |
| test_pt | 2字目 | 小 | WOEFULANDTHA | WOEFULANDTHA | 0 | 5 | 0 |
| test_pt | 2字目 | 全奇数 | WOEFULANDTHA | WOGIRLANDTHA | 0 | 6 | 0 |
| test_key | 先頭 | 小 | BOYSPLANSTEN | OOEXPLANSTEN | 10 | 10 | 10 |
| test_key | 先頭 | 全奇数 | SOMEPLANSTHA | HOSEPLANSTHA | 10 | 10 | 10 |
| test_key | 2字目 | 小 | DOSOULANDTHA | HOUGHLANDWIT | 7 | 6 | 4 |
| test_key | 2字目 | 全奇数 | DOSOULANDTHA | HOSEPLANETSA | 6 | 7 | 5 |
| **計** | **2字目のみ** | **60件** | | | **29** | **37** | **20** |
| **計** | **全条件** | **120件** | | | **89** | **97** | **80** |

前回と首位の綴りが同じなのは **5/12条件**。元の6冊では全4条件が同じで、新しい2群では test_pt の2字目開始・小送りだけが同じだった。2字目開始で最も重い空白の配置は、元の6冊では YOUR PLANE TRA と MORE PLANE TRA、test_pt では両送りとも WOEFUL AND THA、test_key ではともに DO SOUL AND THA。末尾は語の途中でもよい。

自由空白から35を語頭に変えると、2字目開始の首位で44 T は5/6から6/6へ増え、39 P は3/6から2/6へ減った。同じ6条件の上位60件では、44 T は **37件のまま**、39 P は24件から29件、同時は16件から20件になった。44 T の首位の一致は、語の切れ目をどう仮定するかに依存する。学習資料、刻字、位置を繰り返し使っており、60件や120件を独立な標本として扱えない。

## 対照と検算

各資料に同じ実物、秘密鍵を伏せた9列の合成4本、実物と合成からの度数保存シャッフル7本を使った。各送りで上位10件が成立するのは先頭開始で7/12本、2字目開始で11/12本。合成は二字組での成立を保証していない。実物由来の陰性3本のうち2本では先頭開始が不成立で、残る1本では元の6冊で4条件とも SOMEPLANETRA が首位となった。39 P と44 T が同時に首位に現れること自体は陰性でも起きる。

全144条件を判定し、未判定は0件。初回に陰性1条件で上限に達したため、10字段階の上限を全条件で8,192件から16,384件へ引き上げた。実際の最大は10字で8,460件、12字の追加判定で1,315件。前回と同じ綴りの暗号表による可否は全て一致した。

| 資料 | 成立例の97字再暗号化 | 除外の照合 | 結果と検算 |
|---|---:|---:|---|
| 元の6冊 | 3,815 | 12,663 | [順位](original/results.json)・[検算](original/verification.json)・[鍵](original/witnesses.json.gz) |
| test_pt | 3,923 | 5,350 | [順位](test_pt/results.json)・[検算](test_pt/verification.json)・[鍵](test_pt/witnesses.json.gz) |
| test_key | 3,397 | 4,441 | [順位](test_key/results.json)・[検算](test_key/verification.json)・[鍵](test_key/witnesses.json.gz) |
| **計** | **11,135** | **22,454** | |

[独立検算](verify.py)では、前半の公開13文字を順に処理した履歴が、末尾4文字と空白だけから得た初期履歴と一致することを確認した。上位延べ1,080件を空白4,096配置と暗号表の補完数から再計算し、最大相対誤差は1.7×10⁻¹⁵未満だった。

## 再現

[本文の復元](../anchors_replication/restore.py)後、リポジトリ直下で次を実行する。Python・NumPy・OR-Tools、1スレッド。[実行スクリプト](run.py)はH229と同じ試料と乱数種を使う。

~~~powershell
python -B -X utf8 -m experiments.anchors_closed_word.run
python -B -X utf8 -m experiments.anchors_closed_word.verify
~~~
