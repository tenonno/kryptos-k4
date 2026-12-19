# H230　39 P と44 T は学習資料を入れ替えると全条件では共通しない

独立に確定した未知文字は **0字**。9列・偶奇と二字組の両方を仮定し、[H229](../anchors_constrained_readings/REPORT.md)の英語の資料を著者の異なる2群に替えた。**2字目開始では新しい4条件の首位に39 P が残ったのは1条件、44 T は3条件**。先頭開始では全ての上位10件が39 P だったが、そこでは43〜44 ST が初めから固定される。どちらの文字も事前に定めた全条件共通の基準に届かなかった。[仕様](SPEC.md)・[集計](summary.json)

## 35〜46の各首位と、上位10件の内訳

先頭開始の2つの行では44 T は予測の成功に数えない。P は39、T は44の位置での件数。各行の「同時」は両方を含む12文字の件数。

| 資料群 | 二字組 | 送り | 35〜46の1位 | P | T | 同時 |
|---|---|---|---|---:|---:|---:|
| test_pt | 先頭 | 小 | WOODPLANSTEN | 10 | 10 | 10 |
| test_pt | 先頭 | 全奇数 | WOODPLANSTHA | 10 | 10 | 10 |
| test_pt | 2字目 | 小 | WOEFULANDTHA | 3 | 5 | 1 |
| test_pt | 2字目 | 全奇数 | WOGIRLANDTHA | 0 | 7 | 0 |
| test_key | 先頭 | 小 | OOEXPLANSTEN | 10 | 10 | 10 |
| test_key | 先頭 | 全奇数 | HOSEPLANSTHA | 10 | 10 | 10 |
| test_key | 2字目 | 小 | HOUGHLANDWIT | 0 | 3 | 0 |
| test_key | 2字目 | 全奇数 | HOSEPLANETSA | 7 | 7 | 4 |

test_pt の先頭・全奇数では、1位と2位の差が約0.29%しかない。全条件を通した綴りの安定性は低い。2字目開始の4条件での1位は、空白の重みを後から見ると、WOEFUL AND THA、WO GIRL AND THA、HOUGH LAND WIT、HOSE PLANETS A がそれぞれ最大。後ろ3例では35字目の直前に空白が入らない。[公開語](../../k4/data.py)の中の空白も自由にしたためで、自然な文になっているという判定ではない。

[H229](../anchors_constrained_readings/REPORT.md)の元の6冊も含めると、先頭開始の6条件では上位60件全てに39 P が現れる。2字目開始の6条件では24/60件、44 T は37/60件、P と T が同時なのは16/60件。2字目開始でも首位だけなら44 T は5/6件だが、同じ場所と英語の学習手順を繰り返し使った結果である。60件は独立の標本ではない。

## 資料と検算

[H219の48冊](../anchors_replication/REPORT.md)をそれぞれ24冊の群に分け、英字化して各冊先頭10万字までの完全な語だけを残した。H219で36 O と40〜42 LAN に合った1,142窓にかかる語は取り除き、離れた語はつながない。[test_pt](test_pt/source.json)で2,386,556字・563,255語、[test_key](test_key/source.json)で2,375,940字・548,962語。元の6冊と重なる著者はない。2群の資料は既に別の検査で使ったので、新しいK4の正解を確認したことにはならない。

[第1群の順位](test_pt/results.json)・[第2群の順位](test_key/results.json)は同じ実物・合成・陰性12試料と同じ条件で計算した。全96条件が上限内。前回の綴りの暗号表による可否は全文一致。[第1群の検算](test_pt/verification.json)は成立3,936例・除外5,521件、[第2群の検算](test_key/verification.json)は成立3,454例・除外4,530件。計7,390例を97文字全て再暗号化。上位720例を空白4,096通りで再計算し、最大相対誤差は2.2×10⁻¹⁵未満。[第1群の鍵](test_pt/witnesses.json.gz)・[第2群の鍵](test_key/witnesses.json.gz)の記録方法は[H229](../anchors_constrained_readings/REPORT.md)と同じ。

[本文の復元](../anchors_replication/restore.py)後、リポジトリ直下で `python -B -X utf8 -m experiments.anchors_new_books.run` と `python -B -X utf8 -m experiments.anchors_new_books.verify` を実行する。
