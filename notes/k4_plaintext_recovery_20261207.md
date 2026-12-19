# K4 平文復元の判定（2026年12月7日）

公開24文字を除く73文字のうち、今回独立に確定できた文字は0。公開語を合わせて97文字を再暗号化できる候補は複数あり、未知部分には異なる文字を出す。以下の位置は1始まり。

| 復元の試み | K4で得られた結果 | 確認できた範囲 |
|---|---|---|
| 10進・8進5桁のGromark | 8進の4初期鍵だけに限定すると39文字目はN、44文字目はT、53文字目はK。10進を含む43候補に共通する未知文字は0 | 文字表をどのように補っても成り立つ条件付き予測。英文の文字頻度から8進を選ぶ根拠は得られなかった。[全解の検算](../experiments/gromark_forced_plaintext/REPORT.md)・[英文による判定](../experiments/gromark_forced_plaintext/evidence/REPORT.md) |
| Gromarkの全文復元 | 当初の43初期鍵と追加79初期鍵のいずれでも、未知領域を再現性よく読める鍵は得られなかった | 初期鍵を伏せた新規合成例は2件。それぞれ35候補、435候補から正解を1位に選び、未知73文字中73文字と67文字を復元。実K4の一般的な解読成功率はこの標本からは推定できない。[復元結果](../experiments/gromark_alternate_recovery/REPORT.md) |
| 読み順を変え、別の英文を鍵に使う | K3から派生する4通りの読み順を含む32設定で、K4の保留語の得点はシャッフル対照の範囲内 | 公開語と計算量をそろえた再試験では、合成12件中10件で正しい設定を選択。これは全文復元件数とは異なる。[比較試験](../experiments/running_key_followup/comparability_audit/REPORT.md) |
| 異なる方式間での平文の照合 | 21候補のうち、異なる仕組みの候補同士を比べた73組で未知部分の同位置に3文字以上続く一致は0 | 候補の組には同じ候補を再使用している。Gromark同士の50〜52文字目のETHは独立の裏付けがない。[訂正後の照合記録](../experiments/k4_recovery_crosscheck/REPORT.md) |

特定の方式に対する数学的な除外も得られた。Periodic Gromarkと31通りの固定転置、指定された同順位列転置と自動鍵について、鍵や列の順番を自由にできる範囲は各報告に記録した。[Periodic Gromarkと転置](../experiments/periodic_gromark_routes/REPORT.md)・[同順位列転置と自動鍵](../experiments/myszkowski_autokey/PT_AUTOKEY_REPORT.md)

AMSCO転置と周期換字の集計では、重複を除く5,952設定中5,373設定で厳密に解なし。579設定は計算上限に達して未判定。公開24文字に合う鍵を確認できた設定は0だった。[最終集計](../experiments/amsco_exact_recovery/frontier_final/readonly_union_summary.json)

2回のEASTから9列の一定増分を求める規則は、モデルの当てはめから外した既知の4文字LINCを再現できなかった。EASTは、手順を具体的に棄却するために使えた。[計算と予測](../experiments/east_repeat/REPORT.md)
